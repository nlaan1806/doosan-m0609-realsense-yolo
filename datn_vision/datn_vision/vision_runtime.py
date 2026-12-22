#!/usr/bin/env python3
"""DATN Vision Runtime V2 — migrated Phase 1 + Phase 2 orchestration.

RGB -> YOLO segmentation -> Target Locker
Depth + locked_center -> Robust Z -> FINAL_Z

Phase 3 XYZ is a separate node in xyz_camera.py, exactly as validated.
"""
from __future__ import annotations
import json
import math
import os
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String

from .image_codec import ros_image_to_bgr, ros_depth_image_to_meters
from .models import DetectionV2, RobustZSnapshot, RateMeter, now_s
from .target_locker import TargetLockerV2
from .robust_z import RobustZRuntimeV2
from .yolo_segmenter import YoloSegmenterV2

WORKSPACE_ROOT = Path(os.environ.get("DATN_V2_WS", str(Path.home() / "datn_v2_ws"))).expanduser()
DEFAULT_MODEL = WORKSPACE_ROOT / "models" / "phoi_d435_seg_best.pt"

class VisionRuntimeV2(Node):
    def __init__(self) -> None:
        super().__init__("vision_runtime_v2")
        self.declare_parameter("model_path", str(DEFAULT_MODEL))
        self.declare_parameter("confidence", 0.50)
        self.declare_parameter("imgsz", 512)
        self.declare_parameter("yolo_period_s", 0.10)
        self.declare_parameter("robust_z_period_s", 0.005)
        self.declare_parameter("depth_stale_timeout_s", 0.80)
        self.declare_parameter("max_match_distance_px", 40.0)
        self.declare_parameter("smoothing_alpha", 0.20)
        self.declare_parameter("miss_tolerance_frames", 5)

        self.model_path = os.path.expanduser(str(self.get_parameter("model_path").value))
        self.confidence = float(self.get_parameter("confidence").value)
        self.imgsz = int(self.get_parameter("imgsz").value)
        self.yolo_period_s = max(0.01, float(self.get_parameter("yolo_period_s").value))
        self.robust_z_period_s = max(0.001, float(self.get_parameter("robust_z_period_s").value))
        self.depth_stale_timeout_s = max(0.05, float(self.get_parameter("depth_stale_timeout_s").value))

        self.segmenter = YoloSegmenterV2(self.model_path, self.confidence, self.imgsz)
        self.lock = threading.Lock()
        self.robust_lock = threading.Lock()
        self.running = True
        self.latest_rgb: np.ndarray | None = None
        self.latest_rgb_stamp_s = 0.0
        self.latest_rgb_received_s = 0.0
        self.latest_depth_m: np.ndarray | None = None
        self.latest_depth_stamp_s = 0.0
        self.latest_depth_received_s = 0.0
        self.rgb_seq = 0
        self.depth_seq = 0
        self.last_processed_rgb_seq = 0
        self.last_yolo_inference_ms: float | None = None
        self.last_error = ""
        self.last_depth_error = ""
        self.locker = TargetLockerV2(
            max_match_distance_px=float(self.get_parameter("max_match_distance_px").value),
            smoothing_alpha=float(self.get_parameter("smoothing_alpha").value),
            miss_tolerance_frames=int(self.get_parameter("miss_tolerance_frames").value),
        )
        self.rgb_rate = RateMeter()
        self.depth_rate = RateMeter()
        self.yolo_rate = RateMeter()
        self.publish_rate = RateMeter()
        self.robust_z = RobustZRuntimeV2()

        self.detections_pub = self.create_publisher(String, "/vision_v2/phoi/detections", 10)
        self.status_pub = self.create_publisher(String, "/vision_v2/status", 10)
        self.create_subscription(Image, "/camera/camera/color/image_raw", self.rgb_callback, qos_profile_sensor_data)
        self.create_subscription(Image, "/camera/camera/aligned_depth_to_color/image_raw", self.depth_callback, qos_profile_sensor_data)
        self.worker = threading.Thread(target=self.yolo_loop, name="yolo_worker", daemon=True)
        self.worker.start()
        self.robust_worker = threading.Thread(target=self.robust_z_loop, name="robust_z_worker", daemon=True)
        self.robust_worker.start()
        self.status_timer = self.create_timer(0.25, self.publish_status)
        self.get_logger().info(
            f"vision_runtime_v2 ready: model={self.model_path} conf={self.confidence:.2f}"
        )

    @staticmethod
    def stamp_to_float(stamp) -> float:
        return float(stamp.sec) + float(stamp.nanosec) * 1e-9

    def destroy_node(self) -> None:
        self.running = False
        super().destroy_node()

    def rgb_callback(self, msg: Image) -> None:
        try:
            frame = ros_image_to_bgr(msg)
        except Exception as exc:
            self.last_error = f"RGB conversion failed: {exc}"
            self.get_logger().warning(self.last_error, throttle_duration_sec=2.0)
            return
        received = now_s()
        with self.lock:
            self.latest_rgb = frame.copy()
            self.latest_rgb_stamp_s = self.stamp_to_float(msg.header.stamp)
            self.latest_rgb_received_s = received
            self.rgb_seq += 1
            self.rgb_rate.tick(received)

    def depth_callback(self, msg: Image) -> None:
        try:
            depth_m = ros_depth_image_to_meters(msg)
        except Exception as exc:
            self.last_depth_error = f"Depth conversion failed: {exc}"
            self.get_logger().warning(self.last_depth_error, throttle_duration_sec=2.0)
            return
        received = now_s()
        with self.lock:
            self.latest_depth_m = depth_m
            self.latest_depth_stamp_s = self.stamp_to_float(msg.header.stamp)
            self.latest_depth_received_s = received
            self.depth_seq += 1
            self.depth_rate.tick(received)
            self.last_depth_error = ""

    def publish_json(self, publisher, payload: dict[str, Any]) -> None:
        msg = String()
        msg.data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        publisher.publish(msg)

    def detection_payload(self, *, state: str, target_present: bool, rgb_seq: int,
                          rgb_stamp_s: float, detection: DetectionV2 | None) -> dict[str, Any]:
        yolo_fps = self.yolo_rate.fps()
        publish_fps = self.publish_rate.tick()
        with self.robust_lock:
            robust_snapshot = self.robust_z.snapshot
            robust_payload = robust_snapshot.to_dict() if robust_snapshot is not None else None
        payload: dict[str, Any] = {
            "source": "VISION_RUNTIME_V2",
            "state": state,
            "target_present": bool(target_present),
            "rgb_seq": int(rgb_seq),
            "rgb_stamp_s": float(rgb_stamp_s),
            "last_processed_rgb_seq": int(self.last_processed_rgb_seq),
            "yolo_inference_ms": self.last_yolo_inference_ms,
            "yolo_fps": yolo_fps,
            "publish_fps": publish_fps,
            "miss_count": int(self.locker.miss_count),
            "locked_center": list(self.locker.locked_center) if self.locker.locked_center is not None else None,
        }
        if robust_payload is not None:
            payload.update({
                "depth_state": robust_payload["depth_state"],
                "z_final": robust_payload["z_final"],
                "z_robust": robust_payload["z_robust"],
                "depth_valid": robust_payload["depth_valid"],
                "depth_seq": robust_payload["depth_seq"],
                "last_processed_depth_seq": robust_payload["last_processed_depth_seq"],
                "rejection_reason": robust_payload["rejection_reason"],
            })
        else:
            payload.update({"depth_state": "DEPTH_WAIT", "z_final": None, "z_robust": None, "depth_valid": False})
        if detection is not None:
            payload.update({
                "class_id": int(detection.class_id),
                "class_name": detection.class_name,
                "confidence": float(detection.confidence),
                "center_pixel": list(detection.center_pixel),
                "bbox_xyxy": [float(v) for v in detection.bbox_xyxy],
            })
            if detection.mask_polygon is not None:
                payload["mask_polygon"] = detection.mask_polygon
        elif self.locker.locked_center is not None:
            payload.update({
                "class_id": self.locker.locked_class_id,
                "class_name": self.locker.locked_class_name,
                "confidence": None,
                "center_pixel": None,
                "bbox_xyxy": None,
            })
        return payload

    def yolo_loop(self) -> None:
        while self.running and rclpy.ok():
            loop_started = now_s()
            with self.lock:
                frame = None if self.latest_rgb is None else self.latest_rgb.copy()
                rgb_seq = int(self.rgb_seq)
                rgb_stamp_s = float(self.latest_rgb_stamp_s)
            if frame is None or rgb_seq <= self.last_processed_rgb_seq:
                time.sleep(0.01)
                continue
            try:
                infer_started = now_s()
                results = self.segmenter.predict(frame)
                self.last_yolo_inference_ms = (now_s() - infer_started) * 1000.0
                detections = self.segmenter.detections_from_yolo(results[0], frame.shape)
                with self.lock:
                    chosen = self.locker.update(detections)
                    self.last_processed_rgb_seq = rgb_seq
                    state = self.locker.state
                    target_present = self.locker.locked_center is not None
                self.yolo_rate.tick()
                self.publish_json(
                    self.detections_pub,
                    self.detection_payload(
                        state=state, target_present=target_present,
                        rgb_seq=rgb_seq, rgb_stamp_s=rgb_stamp_s, detection=chosen,
                    ),
                )
                self.last_error = ""
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                self.get_logger().error(f"YOLO worker error: {self.last_error}")
                self.get_logger().debug(traceback.format_exc())
                self.last_processed_rgb_seq = rgb_seq
            elapsed = now_s() - loop_started
            time.sleep(max(0.001, self.yolo_period_s - elapsed))

    def robust_z_loop(self) -> None:
        stale_reset_done = False
        while self.running and rclpy.ok():
            with self.lock:
                depth_m = None if self.latest_depth_m is None else self.latest_depth_m.copy()
                depth_seq = int(self.depth_seq)
                depth_stamp_s = float(self.latest_depth_stamp_s)
                depth_received = float(self.latest_depth_received_s)
                locked_center = self.locker.locked_center
                target_identity = int(self.locker.target_generation) if self.locker.locked_center is not None and self.locker.target_generation > 0 else None
                target_state = self.locker.state

            current_time = now_s()
            if target_state == "SEARCHING" or locked_center is None:
                with self.robust_lock:
                    self.robust_z.mark_target_lost()
                time.sleep(self.robust_z_period_s)
                continue
            if depth_m is None:
                time.sleep(self.robust_z_period_s)
                continue

            depth_age = current_time - depth_received if depth_received > 0.0 else math.inf
            if depth_age > self.depth_stale_timeout_s:
                if not stale_reset_done:
                    with self.robust_lock:
                        self.robust_z.temporal.reset(reason="SOURCE_STALE_OR_OFFLINE")
                        self.robust_z.snapshot = RobustZSnapshot(
                            depth_seq=depth_seq,
                            last_processed_depth_seq=self.robust_z.last_processed_depth_seq,
                            depth_stamp_s=depth_stamp_s,
                            locked_center=list(locked_center),
                            target_identity=target_identity,
                            roi_mode="fixed_adaptive_roi",
                            roi_radius_px=None,
                            roi_bounds_xyxy=None,
                            valid_point_count=0,
                            spatial_mad_mm=None,
                            z_robust=None,
                            z_final=None,
                            depth_valid=False,
                            depth_state="SOURCE_STALE",
                            rejection_reason="SOURCE_STALE_OR_OFFLINE",
                            robust_fps=self.robust_z.rate.fps(),
                            reset_count=self.robust_z.temporal.reset_count,
                            last_reset_reason=self.robust_z.temporal.last_reset_reason,
                        )
                    stale_reset_done = True
                time.sleep(self.robust_z_period_s)
                continue
            stale_reset_done = False

            with self.robust_lock:
                self.robust_z.process(
                    depth_m=depth_m,
                    depth_seq=depth_seq,
                    depth_stamp_s=depth_stamp_s,
                    locked_center=locked_center,
                    target_identity=target_identity,
                )
            time.sleep(self.robust_z_period_s)

    def publish_status(self) -> None:
        with self.lock:
            rgb_seq = int(self.rgb_seq)
            rgb_received = float(self.latest_rgb_received_s)
            depth_seq = int(self.depth_seq)
            depth_received = float(self.latest_depth_received_s)
            locked_center = list(self.locker.locked_center) if self.locker.locked_center is not None else None
            target_state = self.locker.state
            target_present = self.locker.locked_center is not None
            miss_count = int(self.locker.miss_count)
            target_generation = int(self.locker.target_generation)
        with self.robust_lock:
            robust_snapshot = self.robust_z.snapshot
            robust_payload = robust_snapshot.to_dict() if robust_snapshot is not None else {}
            robust_last_processed_depth_seq = int(self.robust_z.last_processed_depth_seq)
            robust_reset_count = int(self.robust_z.temporal.reset_count)
            robust_last_reset_reason = self.robust_z.temporal.last_reset_reason
        age = now_s() - rgb_received if rgb_received > 0.0 else math.inf
        depth_age = now_s() - depth_received if depth_received > 0.0 else math.inf
        state = "CAMERA_STALE" if age > 1.0 else target_state
        payload = {
            "source": "VISION_RUNTIME_V2",
            "state": state,
            "rgb_callback_fps": self.rgb_rate.fps(),
            "rgb_age_s": None if math.isinf(age) else age,
            "depth_age_s": None if math.isinf(depth_age) else depth_age,
            "rgb_seq": rgb_seq,
            "depth_seq": depth_seq,
            "last_processed_rgb_seq": int(self.last_processed_rgb_seq),
            "last_processed_depth_seq": robust_payload.get("last_processed_depth_seq", robust_last_processed_depth_seq),
            "yolo_inference_ms": self.last_yolo_inference_ms,
            "yolo_fps": self.yolo_rate.fps(),
            "depth_callback_fps": self.depth_rate.fps(),
            "robust_z_fps": self.robust_z.rate.fps(),
            "publish_fps": self.publish_rate.fps(),
            "target_state": target_state,
            "target_present": target_present,
            "target_generation": target_generation,
            "miss_count": miss_count,
            "locked_center": locked_center,
            "depth_state": robust_payload.get("depth_state", "DEPTH_WAIT"),
            "z_robust": robust_payload.get("z_robust"),
            "z_final": robust_payload.get("z_final"),
            "depth_valid": robust_payload.get("depth_valid", False),
            "roi_mode": robust_payload.get("roi_mode"),
            "roi_bounds_xyxy": robust_payload.get("roi_bounds_xyxy"),
            "roi_radius_px": robust_payload.get("roi_radius_px"),
            "valid_point_count": robust_payload.get("valid_point_count", 0),
            "spatial_mad_mm": robust_payload.get("spatial_mad_mm"),
            "rejection_reason": robust_payload.get("rejection_reason"),
            "robust_reset_count": robust_payload.get("reset_count", robust_reset_count),
            "last_reset_reason": robust_payload.get("last_reset_reason", robust_last_reset_reason),
            "error": self.last_error or self.last_depth_error,
        }
        self.publish_json(self.status_pub, payload)

def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = VisionRuntimeV2()
        rclpy.spin(node)
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
