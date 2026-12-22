#!/usr/bin/env python3
"""
Vision Runtime V2 - Phase 3 XYZ camera node.

Inputs:
  /vision_v2/phoi/detections              std_msgs/String JSON
  /camera/camera/color/camera_info         sensor_msgs/CameraInfo

Output:
  /vision_v2/phoi/vision_result            std_msgs/String JSON
  /vision_v2/xyz_status                     std_msgs/String JSON

This node does NOT open the RealSense device. It only consumes ROS topics.
It preserves the V2 detection payload and adds:
  xyz_valid
  position_camera_m = [X, Y, Z]
  camera_frame
  xyz_source
"""

import json
import math
import threading
import time
from typing import Any, Dict, Optional, Sequence, Tuple

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import String


def _finite(v: Any) -> bool:
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _valid_uv(value: Any) -> Optional[Tuple[float, float]]:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    if not _finite(value[0]) or not _finite(value[1]):
        return None
    return float(value[0]), float(value[1])


def pinhole_deproject(
    u: float,
    v: float,
    z_m: float,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
) -> Tuple[float, float, float]:
    """Fallback deprojection for zero/ignored distortion."""
    if not all(_finite(x) for x in (u, v, z_m, fx, fy, cx, cy)):
        raise ValueError("non-finite deprojection input")
    if z_m <= 0.0:
        raise ValueError("z_m must be > 0")
    if abs(fx) < 1e-12 or abs(fy) < 1e-12:
        raise ValueError("invalid focal length")
    x = (u - cx) * z_m / fx
    y = (v - cy) * z_m / fy
    return float(x), float(y), float(z_m)


def rs2_deproject_from_camera_info(
    *,
    u: float,
    v: float,
    z_m: float,
    width: int,
    height: int,
    k: Sequence[float],
    d: Sequence[float],
    distortion_model: str,
) -> Tuple[float, float, float]:
    """
    Use librealsense deprojection without opening a camera.

    Falls back to pinhole math if pyrealsense2 is unavailable or the
    CameraInfo distortion model is unsupported.
    """
    if len(k) < 9:
        raise ValueError("CameraInfo.k must contain 9 values")

    fx = float(k[0])
    fy = float(k[4])
    cx = float(k[2])
    cy = float(k[5])

    try:
        import pyrealsense2 as rs

        intr = rs.intrinsics()
        intr.width = int(width)
        intr.height = int(height)
        intr.ppx = cx
        intr.ppy = cy
        intr.fx = fx
        intr.fy = fy

        model = (distortion_model or "").strip().lower()
        if model in ("", "none"):
            intr.model = rs.distortion.none
        elif model in ("plumb_bob", "brown_conrady"):
            intr.model = rs.distortion.brown_conrady
        elif model in ("inverse_brown_conrady",):
            intr.model = rs.distortion.inverse_brown_conrady
        elif model in ("equidistant", "kannala_brandt4"):
            intr.model = rs.distortion.kannala_brandt4
        else:
            return pinhole_deproject(u, v, z_m, fx, fy, cx, cy)

        coeffs = [0.0] * 5
        for i, value in enumerate(list(d)[:5]):
            coeffs[i] = float(value)
        intr.coeffs = coeffs

        point = rs.rs2_deproject_pixel_to_point(
            intr, [float(u), float(v)], float(z_m)
        )
        if len(point) != 3 or not all(_finite(x) for x in point):
            raise ValueError("rs2 deprojection returned invalid point")
        return float(point[0]), float(point[1]), float(point[2])
    except ImportError:
        return pinhole_deproject(u, v, z_m, fx, fy, cx, cy)


class VisionXYZV2(Node):
    def __init__(self) -> None:
        super().__init__("vision_xyz_v2")

        self.declare_parameter(
            "detections_topic", "/vision_v2/phoi/detections"
        )
        self.declare_parameter(
            "camera_info_topic", "/camera/camera/color/camera_info"
        )
        self.declare_parameter(
            "vision_result_topic", "/vision_v2/phoi/vision_result"
        )
        self.declare_parameter(
            "status_topic", "/vision_v2/xyz_status"
        )
        self.declare_parameter(
            "fallback_camera_frame", "camera_color_optical_frame"
        )

        detections_topic = str(
            self.get_parameter("detections_topic").value
        )
        camera_info_topic = str(
            self.get_parameter("camera_info_topic").value
        )
        vision_result_topic = str(
            self.get_parameter("vision_result_topic").value
        )
        status_topic = str(
            self.get_parameter("status_topic").value
        )
        self.fallback_camera_frame = str(
            self.get_parameter("fallback_camera_frame").value
        )

        self.lock = threading.Lock()
        self.camera_info: Optional[Dict[str, Any]] = None
        self.last_detection_mono: Optional[float] = None
        self.last_publish_mono: Optional[float] = None
        self.publish_fps_ema: Optional[float] = None
        self.xyz_ok_count = 0
        self.xyz_invalid_count = 0

        self.pub_result = self.create_publisher(
            String, vision_result_topic, 10
        )
        self.pub_status = self.create_publisher(
            String, status_topic, 10
        )

        self.create_subscription(
            CameraInfo, camera_info_topic, self.camera_info_callback, 10
        )
        self.create_subscription(
            String, detections_topic, self.detection_callback, 10
        )

        self.status_timer = self.create_timer(0.5, self.publish_status)

        self.get_logger().info(
            "vision_xyz_v2 ready: "
            f"detections={detections_topic} "
            f"camera_info={camera_info_topic} "
            f"result={vision_result_topic}"
        )

    def camera_info_callback(self, msg: CameraInfo) -> None:
        k = [float(x) for x in msg.k]
        d = [float(x) for x in msg.d]
        frame_id = (
            msg.header.frame_id.strip()
            if msg.header.frame_id
            else self.fallback_camera_frame
        )

        info = {
            "width": int(msg.width),
            "height": int(msg.height),
            "k": k,
            "d": d,
            "distortion_model": str(msg.distortion_model),
            "frame_id": frame_id,
            "fx": k[0] if len(k) >= 9 else None,
            "fy": k[4] if len(k) >= 9 else None,
            "cx": k[2] if len(k) >= 9 else None,
            "cy": k[5] if len(k) >= 9 else None,
        }
        with self.lock:
            self.camera_info = info

    def detection_callback(self, msg: String) -> None:
        now = time.monotonic()
        self.last_detection_mono = now

        try:
            payload = json.loads(msg.data)
        except Exception as exc:
            self.get_logger().warning(
                f"Invalid detection JSON: {exc}"
            )
            return

        if not isinstance(payload, dict):
            return

        with self.lock:
            info = None if self.camera_info is None else dict(self.camera_info)

        out = dict(payload)
        out["xyz_valid"] = False
        out["position_camera_m"] = None
        out["camera_frame"] = (
            info["frame_id"] if info else self.fallback_camera_frame
        )
        out["xyz_source"] = (
            "locked_center+z_final+color_intrinsics"
        )

        reason = None

        target_present = bool(payload.get("target_present", False))
        uv = _valid_uv(payload.get("locked_center"))
        z_final = payload.get("z_final")
        depth_valid = payload.get("depth_valid")
        depth_state = str(payload.get("depth_state", "")).upper()

        # A rejected *current* depth sample must not invalidate an already
        # accepted/held FINAL_Z. V2 temporal states such as HOLD_OUTLIER mean
        # "keep using the last stable FINAL_Z", not "XYZ is unusable".
        usable_held_states = {"LOCKED", "VALID", "HOLD", "HOLD_OUTLIER"}
        blocking_depth_states = {
            "INVALID", "WARMING", "WAITING", "STALE",
            "SEARCHING", "LOST", "NO_TARGET"
        }
        z_is_finite = _finite(z_final) and float(z_final) > 0.0
        held_final_z_usable = z_is_finite and depth_state in usable_held_states

        if not target_present:
            reason = "NO_TARGET"
        elif uv is None:
            reason = "NO_LOCKED_CENTER"
        elif not z_is_finite:
            reason = "NO_FINAL_Z"
        elif depth_state in blocking_depth_states:
            reason = f"DEPTH_{depth_state}"
        elif depth_valid is False and not held_final_z_usable:
            reason = "DEPTH_INVALID"
        elif info is None:
            reason = "NO_COLOR_INTRINSICS"
        else:
            u, v = uv
            z_m = float(z_final)

            if not (
                0.0 <= u < float(info["width"])
                and 0.0 <= v < float(info["height"])
            ):
                reason = "LOCKED_CENTER_OUTSIDE_COLOR_FRAME"
            else:
                try:
                    x_m, y_m, z_out_m = rs2_deproject_from_camera_info(
                        u=u,
                        v=v,
                        z_m=z_m,
                        width=info["width"],
                        height=info["height"],
                        k=info["k"],
                        d=info["d"],
                        distortion_model=info["distortion_model"],
                    )
                    out["xyz_valid"] = True
                    out["position_camera_m"] = [
                        x_m, y_m, z_out_m
                    ]
                    out["camera_frame"] = (
                        info["frame_id"]
                        or self.fallback_camera_frame
                    )
                    out["xyz_pixel"] = [u, v]
                    out["xyz_z_m"] = z_m
                    reason = None
                    self.xyz_ok_count += 1
                except Exception as exc:
                    reason = f"DEPROJECT_ERROR:{type(exc).__name__}"
                    self.get_logger().warning(
                        f"XYZ deprojection failed: {exc}"
                    )

        if not out["xyz_valid"]:
            self.xyz_invalid_count += 1
        out["xyz_reason"] = reason

        message = String()
        message.data = json.dumps(
            out, separators=(",", ":"), ensure_ascii=False
        )
        self.pub_result.publish(message)

        if self.last_publish_mono is not None:
            dt = now - self.last_publish_mono
            if dt > 1e-6:
                instant = 1.0 / dt
                if self.publish_fps_ema is None:
                    self.publish_fps_ema = instant
                else:
                    self.publish_fps_ema = (
                        0.9 * self.publish_fps_ema + 0.1 * instant
                    )
        self.last_publish_mono = now

    def publish_status(self) -> None:
        now = time.monotonic()
        with self.lock:
            info = None if self.camera_info is None else dict(self.camera_info)

        status = {
            "source": "VISION_XYZ_V2",
            "camera_info_ready": info is not None,
            "camera_frame": (
                info["frame_id"] if info else self.fallback_camera_frame
            ),
            "color_width": None if info is None else info["width"],
            "color_height": None if info is None else info["height"],
            "fx": None if info is None else info["fx"],
            "fy": None if info is None else info["fy"],
            "cx": None if info is None else info["cx"],
            "cy": None if info is None else info["cy"],
            "distortion_model": (
                None if info is None else info["distortion_model"]
            ),
            "detection_age_ms": (
                None
                if self.last_detection_mono is None
                else (now - self.last_detection_mono) * 1000.0
            ),
            "publish_fps": self.publish_fps_ema,
            "xyz_ok_count": self.xyz_ok_count,
            "xyz_invalid_count": self.xyz_invalid_count,
        }
        msg = String()
        msg.data = json.dumps(
            status, separators=(",", ":"), ensure_ascii=False
        )
        self.pub_status.publish(msg)


def main() -> None:
    rclpy.init()
    node = VisionXYZV2()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
