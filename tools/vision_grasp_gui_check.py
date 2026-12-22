#!/usr/bin/env python3
import json
import math
import time
from typing import Optional, Tuple

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import String


WINDOW = "DATN - YOLO + GraspNet CHECK"


def safe_float(v, default=None):
    try:
        return float(v)
    except Exception:
        return default


def fmt_vec(v, digits=3):
    if not isinstance(v, (list, tuple)) or len(v) < 3:
        return "-"
    try:
        return "[" + ", ".join(f"{float(x):.{digits}f}" for x in v[:3]) + "]"
    except Exception:
        return "-"


def get_class_name(d):
    if not isinstance(d, dict):
        return "-"
    return str(
        d.get("class_name")
        or d.get("class")
        or d.get("label")
        or "-"
    )


def get_confidence(d):
    if not isinstance(d, dict):
        return None
    for k in ("confidence", "conf", "score"):
        if k in d:
            return safe_float(d.get(k))
    return None


def get_polygon(d):
    if not isinstance(d, dict):
        return None
    poly = d.get("mask_polygon")
    if not isinstance(poly, list):
        return None

    pts = []
    for p in poly:
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            x = safe_float(p[0])
            y = safe_float(p[1])
        elif isinstance(p, dict):
            x = safe_float(p.get("x"))
            y = safe_float(p.get("y"))
        else:
            continue
        if x is not None and y is not None:
            pts.append([int(round(x)), int(round(y))])

    if len(pts) < 3:
        return None
    return np.asarray(pts, dtype=np.int32).reshape((-1, 1, 2))


def get_bbox(d):
    if not isinstance(d, dict):
        return None
    for k in ("bbox_xyxy", "bbox", "box_xyxy"):
        b = d.get(k)
        if isinstance(b, (list, tuple)) and len(b) >= 4:
            vals = [safe_float(x) for x in b[:4]]
            if all(v is not None for v in vals):
                return tuple(int(round(v)) for v in vals)
    return None


def get_locked_center(d):
    if not isinstance(d, dict):
        return None
    p = d.get("locked_center")
    if isinstance(p, (list, tuple)) and len(p) >= 2:
        x = safe_float(p[0])
        y = safe_float(p[1])
        if x is not None and y is not None:
            return int(round(x)), int(round(y))
    return None


def approach_from_rotation(R):
    try:
        a = np.asarray(
            [float(R[0][0]), float(R[1][0]), float(R[2][0])],
            dtype=np.float64,
        )
        n = np.linalg.norm(a)
        if n <= 1e-12:
            return None
        return a / n
    except Exception:
        return None


def tilt_from_axis_deg(a):
    if a is None:
        return None
    z = max(-1.0, min(1.0, abs(float(a[2]))))
    return math.degrees(math.acos(z))


class VisionGraspGui(Node):
    def __init__(self):
        super().__init__("vision_grasp_gui_check")

        self.subscribed_string = set()
        self.image_sub = None
        self.info_sub = None
        self.image_topic = None
        self.info_topic = None

        self.frame = None
        self.frame_rx = 0.0
        self.intr = None

        self.det = None
        self.det_rx = 0.0
        self.det_topic = None

        self.grasp = None
        self.grasp_rx = 0.0
        self.grasp_topic = None

        self.last_discovery = 0.0

        self.create_timer(1.0, self.discover_topics)
        self.create_timer(0.05, self.render)
        self.discover_topics()

        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1380, 720)

    def discover_topics(self):
        topics = self.get_topic_names_and_types()

        # Subscribe to every std_msgs/String topic and identify JSON by keys.
        for name, types in topics:
            if "std_msgs/msg/String" in types and name not in self.subscribed_string:
                self.create_subscription(
                    String,
                    name,
                    lambda msg, topic=name: self.on_string(msg, topic),
                    10,
                )
                self.subscribed_string.add(name)

        # Pick the most likely RealSense color image topic.
        if self.image_sub is None:
            image_names = [
                name for name, types in topics
                if "sensor_msgs/msg/Image" in types
            ]
            ranked = sorted(image_names, key=self.image_rank)
            if ranked:
                self.image_topic = ranked[0]
                self.image_sub = self.create_subscription(
                    Image,
                    self.image_topic,
                    self.on_image,
                    5,
                )
                self.get_logger().info(f"GUI image topic: {self.image_topic}")

        # Pick camera_info matching color stream.
        if self.info_sub is None:
            info_names = [
                name for name, types in topics
                if "sensor_msgs/msg/CameraInfo" in types
            ]
            ranked = sorted(info_names, key=self.info_rank)
            if ranked:
                self.info_topic = ranked[0]
                self.info_sub = self.create_subscription(
                    CameraInfo,
                    self.info_topic,
                    self.on_info,
                    5,
                )
                self.get_logger().info(f"GUI camera_info topic: {self.info_topic}")

    @staticmethod
    def image_rank(name):
        n = name.lower()
        score = 100
        if "color" in n:
            score -= 50
        if "image_raw" in n:
            score -= 30
        if "camera" in n:
            score -= 10
        if "depth" in n or "infra" in n:
            score += 100
        return score, len(name)

    @staticmethod
    def info_rank(name):
        n = name.lower()
        score = 100
        if "color" in n:
            score -= 50
        if "camera_info" in n:
            score -= 30
        if "depth" in n or "infra" in n:
            score += 100
        return score, len(name)

    def on_info(self, msg: CameraInfo):
        try:
            self.intr = {
                "fx": float(msg.k[0]),
                "fy": float(msg.k[4]),
                "cx": float(msg.k[2]),
                "cy": float(msg.k[5]),
                "width": int(msg.width),
                "height": int(msg.height),
            }
        except Exception:
            pass

    def on_image(self, msg: Image):
        try:
            h = int(msg.height)
            w = int(msg.width)
            enc = str(msg.encoding).lower()
            step = int(msg.step)
            buf = np.frombuffer(msg.data, dtype=np.uint8)

            if enc in ("bgr8", "rgb8"):
                rows = buf.reshape(h, step)
                img = rows[:, : w * 3].reshape(h, w, 3)
                if enc == "rgb8":
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            elif enc in ("bgra8", "rgba8"):
                rows = buf.reshape(h, step)
                img = rows[:, : w * 4].reshape(h, w, 4)
                if enc == "rgba8":
                    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
                else:
                    img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            elif enc in ("mono8", "8uc1"):
                rows = buf.reshape(h, step)
                mono = rows[:, :w]
                img = cv2.cvtColor(mono, cv2.COLOR_GRAY2BGR)
            else:
                return

            self.frame = img.copy()
            self.frame_rx = time.monotonic()
        except Exception:
            pass

    def on_string(self, msg: String, topic: str):
        try:
            d = json.loads(msg.data)
        except Exception:
            return
        if not isinstance(d, dict):
            return

        # Grasp worker result first so it is not mistaken for detector JSON.
        is_grasp = (
            d.get("source") == "DATN_GRASP_V2"
            or "shadow_grasp_valid" in d
            or "grasp_position_camera_m" in d
        )
        if is_grasp:
            self.grasp = d
            self.grasp_rx = time.monotonic()
            self.grasp_topic = topic
            return

        is_det = (
            "mask_polygon" in d
            or "target_present" in d
            or (
                "locked_center" in d
                and ("class_name" in d or "class_id" in d)
            )
        )
        if is_det:
            self.det = d
            self.det_rx = time.monotonic()
            self.det_topic = topic

    def project(self, p):
        if self.intr is None:
            return None
        try:
            x, y, z = [float(v) for v in p[:3]]
            if z <= 1e-5:
                return None
            u = self.intr["fx"] * x / z + self.intr["cx"]
            v = self.intr["fy"] * y / z + self.intr["cy"]
            return int(round(u)), int(round(v))
        except Exception:
            return None

    def draw_pose_arrow(self, img, grasp):
        if not isinstance(grasp, dict):
            return
        p = grasp.get("shadow_grasp_position_camera_m")
        R = grasp.get("shadow_grasp_rotation_camera")
        if not isinstance(p, list) or not isinstance(R, list):
            return

        a = approach_from_rotation(R)
        if a is None:
            return

        p3 = np.asarray(p[:3], dtype=np.float64)
        q3 = p3 + 0.07 * a

        uv0 = self.project(p3)
        uv1 = self.project(q3)
        if uv0 is None or uv1 is None:
            return

        cv2.circle(img, uv0, 7, (0, 255, 255), -1)
        cv2.arrowedLine(img, uv0, uv1, (0, 0, 255), 3, tipLength=0.25)
        cv2.putText(
            img,
            "GRASP approach",
            (uv0[0] + 10, uv0[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    def draw_detection(self, img, d):
        if not isinstance(d, dict):
            return

        poly = get_polygon(d)
        if poly is not None:
            cv2.polylines(img, [poly], True, (0, 255, 0), 2)

        bbox = get_bbox(d)
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 0), 2)

        center = get_locked_center(d)
        if center is not None:
            cv2.drawMarker(
                img,
                center,
                (255, 0, 255),
                cv2.MARKER_CROSS,
                20,
                2,
            )

        cls = get_class_name(d)
        conf = get_confidence(d)
        txt = cls if conf is None else f"{cls}  conf={conf:.3f}"
        cv2.putText(
            img,
            txt,
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    @staticmethod
    def put(panel, y, text, color=(230, 230, 230), scale=0.55, thick=1):
        cv2.putText(
            panel,
            str(text),
            (16, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            thick,
            cv2.LINE_AA,
        )
        return y + 27

    def render(self):
        now = time.monotonic()

        if self.frame is None:
            img = np.zeros((675, 900, 3), dtype=np.uint8)
            cv2.putText(
                img,
                "WAITING CAMERA IMAGE...",
                (170, 340),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 180, 255),
                2,
            )
        else:
            img = self.frame.copy()
            self.draw_detection(img, self.det)
            self.draw_pose_arrow(img, self.grasp)
            img = cv2.resize(img, (900, 675), interpolation=cv2.INTER_AREA)

        panel = np.zeros((675, 480, 3), dtype=np.uint8)
        y = 30
        y = self.put(panel, y, "DATN VISION / GRASPNET CHECK", (255, 255, 255), 0.68, 2)
        y += 6

        det_fresh = self.det is not None and (now - self.det_rx) < 1.5
        grasp_fresh = self.grasp is not None and (now - self.grasp_rx) < 2.5

        det = self.det or {}
        grasp = self.grasp or {}

        target_present = bool(det.get("target_present", det_fresh))
        det_state = str(det.get("state", "-"))
        det_ok = det_fresh and target_present and det_state in ("TRACKED", "LOCKED", "VALID")

        shadow_valid = bool(grasp.get("shadow_grasp_valid", False))
        shadow_state = str(grasp.get("shadow_grasp_state", "-"))
        grasp_ok = grasp_fresh and bool(grasp.get("ok", False)) and shadow_valid

        overall_ok = det_ok and grasp_ok

        y = self.put(
            panel,
            y,
            "OVERALL: " + ("OK" if overall_ok else "CHECK"),
            (0, 255, 0) if overall_ok else (0, 180, 255),
            0.75,
            2,
        )
        y += 8

        y = self.put(panel, y, "--- YOLO / PHOI ---", (255, 255, 0), 0.60, 2)
        y = self.put(panel, y, f"topic: {self.det_topic or '-'}", (180, 180, 180), 0.43)
        y = self.put(panel, y, f"state: {det_state}   fresh={det_fresh}")
        y = self.put(panel, y, f"class: {get_class_name(det)}")
        conf = get_confidence(det)
        y = self.put(panel, y, f"confidence: {'-' if conf is None else f'{conf:.4f}'}")
        y = self.put(panel, y, f"locked_center: {get_locked_center(det) or '-'}")
        y += 6

        y = self.put(panel, y, "--- GRASPNET / SHADOW ---", (255, 255, 0), 0.60, 2)
        y = self.put(panel, y, f"topic: {self.grasp_topic or '-'}", (180, 180, 180), 0.43)
        y = self.put(panel, y, f"result state: {grasp.get('state', '-')}")
        y = self.put(
            panel,
            y,
            f"shadow: {shadow_state} valid={shadow_valid}",
            (0, 255, 0) if grasp_ok else (0, 180, 255),
        )
        y = self.put(panel, y, f"candidate: {grasp.get('shadow_grasp_candidate_index', '-')}")
        y = self.put(panel, y, f"hits/misses: {grasp.get('shadow_grasp_hits', '-')} / {grasp.get('shadow_grasp_misses', '-')}")
        y = self.put(panel, y, f"object points: {grasp.get('object_point_count', '-')}")
        y = self.put(panel, y, f"candidates: {grasp.get('candidate_count', '-')}")
        y += 6

        pos = grasp.get("shadow_grasp_position_camera_m")
        R = grasp.get("shadow_grasp_rotation_camera")
        a = approach_from_rotation(R)
        tilt = tilt_from_axis_deg(a)

        y = self.put(panel, y, "--- POSE CAMERA ---", (255, 255, 0), 0.60, 2)
        y = self.put(panel, y, f"XYZ [m]: {fmt_vec(pos)}")
        y = self.put(panel, y, f"approach: {fmt_vec(a.tolist() if a is not None else None)}")
        y = self.put(panel, y, f"tilt camera-Z: {'-' if tilt is None else f'{tilt:.2f} deg'}")
        surface_tilt = safe_float(grasp.get("diag_surface_tilt_from_camera_z_deg"))
        y = self.put(panel, y, f"surface tilt: {'-' if surface_tilt is None else f'{surface_tilt:.2f} deg'}")
        width = safe_float(grasp.get("shadow_grasp_width_m"))
        score = safe_float(grasp.get("shadow_grasp_score"))
        y = self.put(panel, y, f"width: {'-' if width is None else f'{width*1000.0:.1f} mm'}")
        y = self.put(panel, y, f"score: {'-' if score is None else f'{score:.4f}'}")

        normal_delta = safe_float(grasp.get("shadow_normal_delta_deg"))
        plane_rms = safe_float(grasp.get("diag_surface_plane_rms_mm"))
        inlier = safe_float(grasp.get("diag_surface_plane_inlier_ratio"))

        y += 6
        y = self.put(panel, y, "--- STABILITY ---", (255, 255, 0), 0.60, 2)
        y = self.put(panel, y, f"normal delta: {'-' if normal_delta is None else f'{normal_delta:.3f} deg'}")
        y = self.put(panel, y, f"plane RMS: {'-' if plane_rms is None else f'{plane_rms:.3f} mm'}")
        y = self.put(panel, y, f"plane inlier: {'-' if inlier is None else f'{inlier:.3f}'}")
        y = self.put(panel, y, f"pose reset: {grasp.get('shadow_pose_reset', '-')}")
        y = self.put(panel, y, f"reset reason: {grasp.get('shadow_pose_reset_reason', '-')}")

        y = 655
        cv2.putText(
            panel,
            "Q / ESC = quit | GUI only, NO robot command",
            (16, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (160, 160, 160),
            1,
            cv2.LINE_AA,
        )

        canvas = np.hstack([img, panel])
        cv2.imshow(WINDOW, canvas)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            raise KeyboardInterrupt


def main():
    rclpy.init()
    node = VisionGraspGui()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
