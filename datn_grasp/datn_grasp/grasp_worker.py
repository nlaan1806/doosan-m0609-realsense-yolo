#!/usr/bin/env python3
"""DATN V2 Phase 4 async PointCloud -> remote GraspNet worker.

This node does NOT run YOLO, Robust Z, XYZ, calibration, or robot control.
It subscribes to frozen Vision V2 outputs + aligned depth and publishes the
latest raw GraspNet pose in camera_color_optical_frame.
"""
from __future__ import annotations

from collections import deque
import json
import cv2
import math
import os
import threading
import time
import traceback
from typing import Any

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import (
    QoSProfile,
    HistoryPolicy,
    ReliabilityPolicy,
    DurabilityPolicy,
)
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

from .graspnet_client import GraspNetClient
from .pointcloud_builder import ColorIntrinsics, PointCloudBuilder, depth_image_to_meters
from .matching import same_target


def _stamp_s(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9




class GraspWorkerV2(Node):
    def __init__(self) -> None:
        super().__init__("datn_grasp_worker")
        default_server = os.environ.get("GRASPNET_SERVER", "http://172.25.244.28:5005")
        self.declare_parameter("server_url", default_server)
        self.declare_parameter("detections_topic", "/vision_v2/phoi/detections")
        self.declare_parameter("depth_topic", "/camera/camera/aligned_depth_to_color/image_raw")
        self.declare_parameter("camera_info_topic", "/camera/camera/color/camera_info")
        self.declare_parameter("result_topic", "/vision_v2/phoi/grasp_result")
        self.declare_parameter("worker_period_s", 1.0)
        self.declare_parameter("top_k", 100)
        self.declare_parameter("health_timeout_s", 2.0)
        self.declare_parameter("infer_timeout_s", 15.0)
        self.declare_parameter("depth_min_m", 0.20)
        self.declare_parameter("depth_max_m", 1.50)
        self.declare_parameter("mask_erode_px", 2)
        self.declare_parameter("min_object_points", 300)
        self.declare_parameter("max_object_points", 10000)
        self.declare_parameter("max_scene_points", 80000)
        self.declare_parameter("sync_slop_s", 0.04)
        self.declare_parameter("max_detection_age_s", 0.35)
        self.declare_parameter("max_target_center_shift_px", 40.0)
        self.declare_parameter("depth_cache_size", 12)

        self.server_url = str(self.get_parameter("server_url").value).rstrip("/")
        self.worker_period_s = max(0.5, float(self.get_parameter("worker_period_s").value))
        self.top_k = max(1, min(100, int(self.get_parameter("top_k").value)))
        self.sync_slop_s = max(0.005, float(self.get_parameter("sync_slop_s").value))
        self.max_detection_age_s = max(0.10, float(self.get_parameter("max_detection_age_s").value))
        self.max_target_center_shift_px = max(1.0, float(self.get_parameter("max_target_center_shift_px").value))

        self.builder = PointCloudBuilder(
            depth_min_m=float(self.get_parameter("depth_min_m").value),
            depth_max_m=float(self.get_parameter("depth_max_m").value),
            mask_erode_px=int(self.get_parameter("mask_erode_px").value),
            min_object_points=int(self.get_parameter("min_object_points").value),
            max_object_points=int(self.get_parameter("max_object_points").value),
            max_scene_points=int(self.get_parameter("max_scene_points").value),
        )
        self.client = GraspNetClient(
            self.server_url,
            health_timeout_s=float(self.get_parameter("health_timeout_s").value),
            infer_timeout_s=float(self.get_parameter("infer_timeout_s").value),
        )

        self.lock = threading.Lock()
        self.running = True
        self.latest_detection: dict[str, Any] | None = None
        self.latest_detection_received_mono = 0.0

        # Keep a short history so Grasp can choose the newest detection that
        # has a genuinely synchronized aligned-depth frame.  Do NOT widen the
        # RGB/depth tolerance to hundreds of milliseconds.
        self.detection_cache = deque(maxlen=3)

        # Diagnostic-only temporal grasp selector.
        # Production grasp output remains candidates[0] until A/B proves this.
        self.diag_prev_grasp = None
        self.diag_prev_det = None

        # Shadow multi-frame 6D grasp-mode tracker.
        # Does NOT replace production grasp yet.
        self.shadow_tracks = []
        self.shadow_next_track_id = 1
        self.shadow_selected_track_id = None
        self.shadow_target_det = None

        # DATN_V2_TEMPORAL_SURFACE_PLANE_V1
        #
        # Keep identity of the accepted physical surface across worker
        # iterations. Raw RANSAC is intentionally left unchanged.
        self.surface_plane_prev = None
        self.surface_plane_prev_det = None

        # A distinctly different raw plane must persist for several
        # consecutive iterations before it can replace the accepted plane.
        self.surface_plane_pending = None
        self.surface_plane_pending_count = 0

        # Do not hold an old plane forever when estimation disappears.
        self.surface_plane_miss_count = 0

        self.intr: ColorIntrinsics | None = None
        self.depth_cache = deque(maxlen=max(3, int(self.get_parameter("depth_cache_size").value)))
        self.request_seq = 0
        self.last_error = ""
        self.last_state = "WAITING"
        self.last_latency_ms: float | None = None
        self.last_success_mono: float | None = None
        self.drop_count = 0
        self.success_count = 0

        detections_topic = str(self.get_parameter("detections_topic").value)
        depth_topic = str(self.get_parameter("depth_topic").value)
        camera_info_topic = str(self.get_parameter("camera_info_topic").value)
        result_topic = str(self.get_parameter("result_topic").value)
        self.pub = self.create_publisher(String, result_topic, 10)

        # Phase4 must be "latest sample wins".  With reliable/deeper queues,
        # this low-rate worker can receive old detection/depth messages after
        # CPU spikes, making their source timestamps look unsynchronised.
        latest_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        info_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.create_subscription(String, detections_topic, self.detection_callback, latest_qos)
        self.create_subscription(Image, depth_topic, self.depth_callback, latest_qos)
        self.create_subscription(CameraInfo, camera_info_topic, self.info_callback, info_qos)

        self.worker = threading.Thread(target=self.worker_loop, daemon=True, name="graspnet_worker")
        self.worker.start()
        self.status_timer = self.create_timer(1.0, self.publish_status_heartbeat)
        self.get_logger().info(
            "Phase4 grasp worker ready: "
            f"server={self.server_url} period={self.worker_period_s:.2f}s top_k={self.top_k}"
        )

    def destroy_node(self) -> None:
        self.running = False
        super().destroy_node()

    def publish(self, payload: dict[str, Any]) -> None:
        msg = String()
        msg.data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        self.pub.publish(msg)

    def detection_callback(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            if not isinstance(data, dict):
                return
        except Exception:
            return
        now = time.monotonic()
        with self.lock:
            self.latest_detection = data
            self.latest_detection_received_mono = now
            self.detection_cache.append((dict(data), now))

    def depth_callback(self, msg: Image) -> None:
        # Cache the ROS message only. Heavy NumPy decoding happens at 0.5-2 Hz
        # inside the worker, never in the sensor callback.
        with self.lock:
            self.depth_cache.append((_stamp_s(msg.header.stamp), time.monotonic(), msg))

    def info_callback(self, msg: CameraInfo) -> None:
        frame_id = str(msg.header.frame_id or "camera_color_optical_frame")
        intr = ColorIntrinsics(
            width=int(msg.width),
            height=int(msg.height),
            fx=float(msg.k[0]),
            fy=float(msg.k[4]),
            cx=float(msg.k[2]),
            cy=float(msg.k[5]),
            frame_id=frame_id,
        )
        with self.lock:
            self.intr = intr

    def _snapshot(self):
        with self.lock:
            det_items = [
                (dict(det), float(det_rx))
                for det, det_rx in self.detection_cache
            ]
            intr = self.intr
            depth_items = list(self.depth_cache)
        return det_items, intr, depth_items

    def _select_depth(self, depth_items, rgb_stamp_s: float):
        if not depth_items:
            return None, None
        best = min(depth_items, key=lambda item: abs(float(item[0]) - float(rgb_stamp_s)))
        delta = abs(float(best[0]) - float(rgb_stamp_s))
        if delta > self.sync_slop_s:
            return None, delta
        return best[2], delta

    def _same_target(self, reference: dict, candidate: dict) -> bool:
        """Reject cached detections belonging to another/shifted target."""
        if reference.get("class_id") != candidate.get("class_id"):
            return False

        ref_name = reference.get("class_name")
        cand_name = candidate.get("class_name")
        if (
            ref_name is not None
            and cand_name is not None
            and str(ref_name) != str(cand_name)
        ):
            return False

        a = reference.get("locked_center")
        b = candidate.get("locked_center")

        if (
            not isinstance(a, (list, tuple))
            or not isinstance(b, (list, tuple))
            or len(a) != 2
            or len(b) != 2
        ):
            return False

        try:
            shift = math.hypot(
                float(a[0]) - float(b[0]),
                float(a[1]) - float(b[1]),
            )
        except Exception:
            return False

        return shift <= self.max_target_center_shift_px

    @staticmethod
    def _diag_position_delta_mm(a: dict, b: dict) -> float:
        pa = a["translation_camera_m"]
        pb = b["translation_camera_m"]
        return 1000.0 * math.sqrt(
            sum(
                (float(pa[i]) - float(pb[i])) ** 2
                for i in range(3)
            )
        )

    @staticmethod
    def _diag_approach_delta_deg(a: dict, b: dict) -> float:
        Ra = a["rotation_camera"]
        Rb = b["rotation_camera"]

        # GraspNet project convention: rotation column 0 is approach axis.
        va = [float(Ra[i][0]) for i in range(3)]
        vb = [float(Rb[i][0]) for i in range(3)]

        na = math.sqrt(sum(x*x for x in va))
        nb = math.sqrt(sum(x*x for x in vb))

        if na <= 1e-12 or nb <= 1e-12:
            return 180.0

        dot = sum(
            va[i] * vb[i]
            for i in range(3)
        ) / (na * nb)

        dot = max(-1.0, min(1.0, dot))
        return math.degrees(math.acos(dot))

    @staticmethod
    def _diag_width_delta_mm(a: dict, b: dict) -> float:
        return 1000.0 * abs(
            float(a["width_m"]) - float(b["width_m"])
        )

    def _diag_select_candidate(self, candidates, det, object_centroid):
        valid = []

        cx = float(object_centroid[0])
        cy = float(object_centroid[1])
        cz = float(object_centroid[2])

        for index, candidate in enumerate(candidates):
            try:
                self.client.validate_candidate(candidate)

                score = float(candidate["score"])
                p = candidate["translation_camera_m"]
                R = candidate["rotation_camera"]

                gx = float(p[0])
                gy = float(p[1])
                gz = float(p[2])

                # Project convention: rotation column 0 = approach axis.
                ax = float(R[0][0])
                ay = float(R[1][0])
                az = float(R[2][0])

                norm = math.sqrt(ax*ax + ay*ay + az*az)
                if norm <= 1e-12:
                    continue

                abs_z = abs(az / norm)

                dx = 1000.0 * (gx - cx)
                dy = 1000.0 * (gy - cy)
                dz = 1000.0 * (gz - cz)

                xy_mm = math.hypot(dx, dy)
                xyz_mm = math.sqrt(dx*dx + dy*dy + dz*dz)

                valid.append({
                    "index": index,
                    "candidate": candidate,
                    "score": score,
                    "abs_z": abs_z,
                    "xy_mm": xy_mm,
                    "xyz_mm": xyz_mm,
                })

            except Exception:
                continue

        if not valid:
            return None

        best_score = max(x["score"] for x in valid)

        # Keep only reasonably competitive candidates.
        pool = [
            x for x in valid
            if x["score"] >= best_score - 0.10
        ]

        # Prefer top/down-like approach when available.
        preferred = [
            x for x in pool
            if x["abs_z"] >= 0.80
        ]

        if preferred:
            pool = preferred
        else:
            acceptable = [
                x for x in pool
                if x["abs_z"] >= 0.65
            ]
            if acceptable:
                pool = acceptable

        # Primary objective:
        #   grasp near object XY centre.
        # Secondary:
        #   high abs_z and reasonable score.
        for x in pool:
            x["cost"] = (
                x["xy_mm"]
                + 0.20 * x["xyz_mm"]
                + 12.0 * (1.0 - x["abs_z"])
                + 15.0 * (best_score - x["score"])
            )

        chosen = min(pool, key=lambda x: x["cost"])
        selected = chosen["candidate"]

        info = {
            "index": int(chosen["index"]),
            "score_floor": float(best_score - 0.10),
            "reset": False,
            "position_delta_mm": None,
            "approach_delta_deg": None,
            "width_delta_mm": None,
            "cost": float(chosen["cost"]),
            "center_xy_mm": float(chosen["xy_mm"]),
            "center_xyz_mm": float(chosen["xyz_mm"]),
            "approach_abs_z": float(chosen["abs_z"]),
        }

        self.diag_prev_grasp = dict(selected)
        self.diag_prev_det = dict(det)

        return selected, info

    @staticmethod
    def _estimate_surface_plane(points):
        """
        Estimate dominant TOP visible surface using deterministic RANSAC.

        Important:
        - Do not PCA-fit the whole object first.
        - Reject near-vertical side-wall hypotheses.
        - RANSAC finds one dominant surface.
        - SVD refines only its inliers.
        """
        pts = np.asarray(
            points,
            dtype=np.float64,
        )

        if (
            pts.ndim != 2
            or pts.shape[1] != 3
        ):
            return None

        pts = pts[
            np.all(
                np.isfinite(pts),
                axis=1,
            )
        ]

        n_pts = len(pts)

        if n_pts < 100:
            return None

        # D435 around current working distance.
        DIST_THRESH_M = 0.0035

        # Reject almost-vertical side surfaces.
        # Allows top surface tilt up to about 63 deg.
        MIN_ABS_NZ = 0.45

        RANSAC_ITERS = 300

        rng = np.random.default_rng(
            12345
        )

        best_mask = None
        best_count = 0
        best_rms = float("inf")

        for _ in range(RANSAC_ITERS):
            ids = rng.choice(
                n_pts,
                size=3,
                replace=False,
            )

            p0, p1, p2 = pts[ids]

            normal = np.cross(
                p1 - p0,
                p2 - p0,
            )

            nn = float(
                np.linalg.norm(normal)
            )

            if nn <= 1e-10:
                continue

            normal /= nn

            # We want the broad top face, not
            # a near-vertical side wall.
            if abs(float(normal[2])) < MIN_ABS_NZ:
                continue

            residual = np.abs(
                (pts - p0) @ normal
            )

            mask = (
                residual <= DIST_THRESH_M
            )

            count = int(
                np.count_nonzero(mask)
            )

            if count < 3:
                continue

            rms = float(
                np.sqrt(
                    np.mean(
                        residual[mask] ** 2
                    )
                )
            )

            if (
                count > best_count
                or (
                    count == best_count
                    and rms < best_rms
                )
            ):
                best_count = count
                best_rms = rms
                best_mask = mask

        min_required = max(
            100,
            int(0.25 * n_pts),
        )

        if (
            best_mask is None
            or best_count < min_required
        ):
            return None

        def fit_plane(q):
            center = np.mean(
                q,
                axis=0,
            )

            _, _, vt = np.linalg.svd(
                q - center,
                full_matrices=False,
            )

            normal = vt[-1]

            nn = float(
                np.linalg.norm(normal)
            )

            if nn <= 1e-12:
                return None, None

            return (
                center,
                normal / nn,
            )

        # Refine RANSAC plane using SVD,
        # then recompute inliers.
        inliers = best_mask.copy()

        for _ in range(2):
            center, normal = fit_plane(
                pts[inliers]
            )

            if center is None:
                return None

            if (
                abs(float(normal[2]))
                < MIN_ABS_NZ
            ):
                return None

            residual = np.abs(
                (pts - center) @ normal
            )

            new_inliers = (
                residual <= DIST_THRESH_M
            )

            if int(
                np.count_nonzero(
                    new_inliers
                )
            ) < min_required:
                return None

            inliers = new_inliers

        center, normal = fit_plane(
            pts[inliers]
        )

        if center is None:
            return None

        # camera optical frame:
        # +Z points away from camera.
        # Top-surface normal points toward camera.
        if float(normal[2]) > 0.0:
            normal = -normal

        residual = np.abs(
            (pts[inliers] - center)
            @ normal
        )

        rms_mm = float(
            np.sqrt(
                np.mean(
                    residual ** 2
                )
            )
            * 1000.0
        )

        inlier_count = int(
            np.count_nonzero(
                inliers
            )
        )

        inlier_ratio = float(
            inlier_count / n_pts
        )

        abs_z = max(
            0.0,
            min(
                1.0,
                abs(
                    float(normal[2])
                ),
            ),
        )

        tilt_deg = math.degrees(
            math.acos(abs_z)
        )

        return {
            "center": [
                float(x)
                for x in center
            ],
            "normal": [
                float(x)
                for x in normal
            ],
            "rms_mm": float(rms_mm),
            "inlier_ratio": float(
                inlier_ratio
            ),
            "tilt_from_camera_z_deg": float(
                tilt_deg
            ),
        }
    # ============================================================
    # DATN_V2_TEMPORAL_SURFACE_PLANE_V1
    # ============================================================

    def _surface_plane_reset(self):
        self.surface_plane_prev = None
        self.surface_plane_prev_det = None
        self.surface_plane_pending = None
        self.surface_plane_pending_count = 0
        self.surface_plane_miss_count = 0

    @staticmethod
    def _surface_plane_compare(a, b):
        """
        Compare two camera-frame planes.

        Returns:
          angle_deg:
            angle between camera-facing normals

          offset_mm:
            displacement of B centre along A normal.
            This is useful for rejecting another physical face.

          center_mm:
            Euclidean centre displacement.
        """
        try:
            na = np.asarray(
                a["normal"],
                dtype=np.float64,
            ).reshape(3)

            nb = np.asarray(
                b["normal"],
                dtype=np.float64,
            ).reshape(3)

            ca = np.asarray(
                a["center"],
                dtype=np.float64,
            ).reshape(3)

            cb = np.asarray(
                b["center"],
                dtype=np.float64,
            ).reshape(3)

            nna = float(np.linalg.norm(na))
            nnb = float(np.linalg.norm(nb))

            if nna <= 1e-12 or nnb <= 1e-12:
                return 180.0, float("inf"), float("inf")

            na = na / nna
            nb = nb / nnb

            # Plane-normal sign is geometrically ambiguous.
            # Raw estimator should already point toward camera, but
            # align signs again here defensively.
            if float(np.dot(na, nb)) < 0.0:
                nb = -nb

            dot = max(
                -1.0,
                min(
                    1.0,
                    float(np.dot(na, nb)),
                ),
            )

            angle_deg = math.degrees(
                math.acos(dot)
            )

            delta = cb - ca

            offset_mm = (
                abs(float(np.dot(delta, na)))
                * 1000.0
            )

            center_mm = (
                float(np.linalg.norm(delta))
                * 1000.0
            )

            return (
                float(angle_deg),
                float(offset_mm),
                float(center_mm),
            )

        except Exception:
            return 180.0, float("inf"), float("inf")

    @staticmethod
    def _surface_plane_blend(previous, current, alpha=0.25):
        """
        Small EMA only AFTER plane association says both estimates
        represent the same physical surface.
        """
        p = dict(previous)
        c = dict(current)

        n0 = np.asarray(
            p["normal"],
            dtype=np.float64,
        ).reshape(3)

        n1 = np.asarray(
            c["normal"],
            dtype=np.float64,
        ).reshape(3)

        c0 = np.asarray(
            p["center"],
            dtype=np.float64,
        ).reshape(3)

        c1 = np.asarray(
            c["center"],
            dtype=np.float64,
        ).reshape(3)

        n0 /= max(
            1e-12,
            float(np.linalg.norm(n0)),
        )

        n1 /= max(
            1e-12,
            float(np.linalg.norm(n1)),
        )

        if float(np.dot(n0, n1)) < 0.0:
            n1 = -n1

        a = float(alpha)

        n = (
            (1.0 - a) * n0
            + a * n1
        )

        n /= max(
            1e-12,
            float(np.linalg.norm(n)),
        )

        # Camera-facing convention.
        if float(n[2]) > 0.0:
            n = -n

        center = (
            (1.0 - a) * c0
            + a * c1
        )

        out = dict(c)

        out["normal"] = [
            float(x)
            for x in n
        ]

        out["center"] = [
            float(x)
            for x in center
        ]

        abs_z = max(
            0.0,
            min(
                1.0,
                abs(float(n[2])),
            ),
        )

        out["tilt_from_camera_z_deg"] = float(
            math.degrees(
                math.acos(abs_z)
            )
        )

        return out

    def _associate_surface_plane(
        self,
        raw_surface,
        det,
    ):
        """
        Temporal association / hysteresis for the visible physical plane.

        Policy:
          - same plane:
              accept + gently smooth

          - one-frame different plane:
              HOLD previous plane

          - same challenger for 3 consecutive worker iterations:
              switch to new plane

          - missing raw estimate:
              hold accepted plane for at most 2 iterations

          - changed target:
              reset immediately
        """

        # Conservative gates for D435 object cloud.
        KEEP_ANGLE_DEG = 12.0
        KEEP_OFFSET_MM = 8.0
        KEEP_CENTER_MM = 30.0

        PENDING_ANGLE_DEG = 8.0
        PENDING_OFFSET_MM = 8.0
        PENDING_CENTER_MM = 30.0

        SWITCH_CONFIRM_COUNT = 3
        MAX_MISSING_HOLD = 2

        # --------------------------------------------------------
        # Target identity
        # --------------------------------------------------------
        target_changed = False

        if self.surface_plane_prev_det is not None:
            try:
                target_changed = not same_target(
                    self.surface_plane_prev_det,
                    det,
                    self.max_target_center_shift_px,
                )
            except Exception:
                target_changed = True

        if target_changed:
            self._surface_plane_reset()

        # --------------------------------------------------------
        # Raw plane unavailable
        # --------------------------------------------------------
        if raw_surface is None:
            if self.surface_plane_prev is None:
                return None

            self.surface_plane_miss_count += 1

            if (
                self.surface_plane_miss_count
                > MAX_MISSING_HOLD
            ):
                self._surface_plane_reset()
                return None

            held = dict(
                self.surface_plane_prev
            )

            held["temporal_state"] = (
                "HOLD_MISSING"
            )

            held["temporal_miss_count"] = int(
                self.surface_plane_miss_count
            )

            held["temporal_pending_count"] = 0

            return held

        self.surface_plane_miss_count = 0

        raw = dict(raw_surface)

        # --------------------------------------------------------
        # Bootstrap
        # --------------------------------------------------------
        if self.surface_plane_prev is None:
            accepted = dict(raw)

            accepted["temporal_state"] = (
                "BOOTSTRAP"
            )

            accepted["temporal_angle_deg"] = 0.0
            accepted["temporal_offset_mm"] = 0.0
            accepted["temporal_center_mm"] = 0.0
            accepted["temporal_pending_count"] = 0

            self.surface_plane_prev = dict(
                accepted
            )

            self.surface_plane_prev_det = dict(
                det
            )

            self.surface_plane_pending = None
            self.surface_plane_pending_count = 0

            return accepted

        # --------------------------------------------------------
        # Compare raw plane with currently accepted plane
        # --------------------------------------------------------
        angle_deg, offset_mm, center_mm = (
            self._surface_plane_compare(
                self.surface_plane_prev,
                raw,
            )
        )

        same_surface = (
            angle_deg <= KEEP_ANGLE_DEG
            and offset_mm <= KEEP_OFFSET_MM
            and center_mm <= KEEP_CENTER_MM
        )

        if same_surface:
            accepted = self._surface_plane_blend(
                self.surface_plane_prev,
                raw,
                alpha=0.25,
            )

            accepted["temporal_state"] = (
                "TRACKED"
            )

            accepted["temporal_angle_deg"] = float(
                angle_deg
            )

            accepted["temporal_offset_mm"] = float(
                offset_mm
            )

            accepted["temporal_center_mm"] = float(
                center_mm
            )

            accepted["temporal_pending_count"] = 0

            self.surface_plane_prev = dict(
                accepted
            )

            self.surface_plane_prev_det = dict(
                det
            )

            self.surface_plane_pending = None
            self.surface_plane_pending_count = 0

            return accepted

        # --------------------------------------------------------
        # Different raw plane:
        # require temporal confirmation before switching.
        # --------------------------------------------------------
        pending_matches = False

        if self.surface_plane_pending is not None:
            (
                pending_angle,
                pending_offset,
                pending_center,
            ) = self._surface_plane_compare(
                self.surface_plane_pending,
                raw,
            )

            pending_matches = (
                pending_angle
                <= PENDING_ANGLE_DEG
                and pending_offset
                <= PENDING_OFFSET_MM
                and pending_center
                <= PENDING_CENTER_MM
            )

        if pending_matches:
            self.surface_plane_pending = (
                self._surface_plane_blend(
                    self.surface_plane_pending,
                    raw,
                    alpha=0.35,
                )
            )

            self.surface_plane_pending_count += 1

        else:
            self.surface_plane_pending = dict(
                raw
            )

            self.surface_plane_pending_count = 1

        # --------------------------------------------------------
        # Confirm real plane change
        # --------------------------------------------------------
        if (
            self.surface_plane_pending_count
            >= SWITCH_CONFIRM_COUNT
        ):
            accepted = dict(
                self.surface_plane_pending
            )

            accepted["temporal_state"] = (
                "SWITCH_CONFIRMED"
            )

            accepted["temporal_angle_deg"] = float(
                angle_deg
            )

            accepted["temporal_offset_mm"] = float(
                offset_mm
            )

            accepted["temporal_center_mm"] = float(
                center_mm
            )

            accepted["temporal_pending_count"] = int(
                self.surface_plane_pending_count
            )

            self.surface_plane_prev = dict(
                accepted
            )

            self.surface_plane_prev_det = dict(
                det
            )

            self.surface_plane_pending = None
            self.surface_plane_pending_count = 0

            return accepted

        # --------------------------------------------------------
        # One/two-frame challenger: keep previous physical surface.
        # --------------------------------------------------------
        held = dict(
            self.surface_plane_prev
        )

        held["temporal_state"] = (
            "HOLD_PREVIOUS"
        )

        held["temporal_angle_deg"] = float(
            angle_deg
        )

        held["temporal_offset_mm"] = float(
            offset_mm
        )

        held["temporal_center_mm"] = float(
            center_mm
        )

        held["temporal_pending_count"] = int(
            self.surface_plane_pending_count
        )

        return held


    @staticmethod
    def _mask_yaw_mod90_deg(mask_polygon):
        """Square orientation in image plane, modulo 90 degrees."""
        try:
            pts = np.asarray(
                mask_polygon,
                dtype=np.float32,
            ).reshape(-1, 2)

            if len(pts) < 3:
                return None

            (_, _), (w, h), angle = cv2.minAreaRect(
                pts
            )

            if w <= 0.0 or h <= 0.0:
                return None

            if w < h:
                angle += 90.0

            return float(angle % 90.0)

        except Exception:
            return None

    @staticmethod
    def _shadow_rot_angle_deg(A, B) -> float:
        M = [[0.0] * 3 for _ in range(3)]

        for i in range(3):
            for j in range(3):
                M[i][j] = sum(
                    float(A[k][i]) * float(B[k][j])
                    for k in range(3)
                )

        c = (
            M[0][0] + M[1][1] + M[2][2] - 1.0
        ) / 2.0

        c = max(-1.0, min(1.0, c))
        return math.degrees(math.acos(c))

    @staticmethod
    def _shadow_median(values):
        vals = sorted(float(x) for x in values)
        n = len(vals)

        if n == 0:
            return None

        m = n // 2

        if n % 2:
            return vals[m]

        return 0.5 * (vals[m - 1] + vals[m])

    def _shadow_reset(self):
        self.shadow_tracks = []
        self.shadow_selected_track_id = None
        self.shadow_target_det = None

    @staticmethod
    def _shadow_unit(v):
        a = np.asarray(v, dtype=np.float64).reshape(3)
        n = float(np.linalg.norm(a))

        if n <= 1e-12:
            return None

        return a / n

    @staticmethod
    def _shadow_vector_angle_deg(a, b):
        a = GraspWorkerV2._shadow_unit(a)
        b = GraspWorkerV2._shadow_unit(b)

        if a is None or b is None:
            return 180.0

        c = float(np.dot(a, b))
        c = max(-1.0, min(1.0, c))

        return math.degrees(math.acos(c))

    @staticmethod
    def _shadow_yaw_diff_deg(a, b):
        # Square workpiece orientation has 90-degree periodicity.
        return ((float(a) - float(b) + 45.0) % 90.0) - 45.0

    @staticmethod
    def _shadow_normal_aligned_rotation(rotation, surface_normal):
        """
        Preserve GraspNet in-plane roll as much as possible while
        forcing approach axis (column 0) onto the surface normal.
        """
        try:
            R = np.asarray(
                rotation,
                dtype=np.float64,
            ).reshape(3, 3)

            n = GraspWorkerV2._shadow_unit(
                surface_normal
            )

            raw_a = GraspWorkerV2._shadow_unit(
                R[:, 0]
            )

            if n is None or raw_a is None:
                return None

            # Preserve the original GraspNet approach hemisphere.
            if float(np.dot(raw_a, n)) < 0.0:
                n = -n

            a = n

            # Preserve candidate roll: project column 1 onto
            # tangent plane of the NEW surface normal.
            b0 = (
                R[:, 1]
                - float(np.dot(R[:, 1], a)) * a
            )

            b = GraspWorkerV2._shadow_unit(b0)

            if b is None:
                b0 = (
                    R[:, 2]
                    - float(np.dot(R[:, 2], a)) * a
                )
                b = GraspWorkerV2._shadow_unit(b0)

            if b is None:
                return None

            c = GraspWorkerV2._shadow_unit(
                np.cross(a, b)
            )

            if c is None:
                return None

            # Re-orthogonalize.
            b = GraspWorkerV2._shadow_unit(
                np.cross(c, a)
            )

            if b is None:
                return None

            out = np.column_stack(
                (a, b, c)
            )

            return [
                [float(x) for x in row]
                for row in out
            ]

        except Exception:
            return None

    # SHADOW_MATURE_REACHABILITY_V1
    def _shadow_mature_candidates_snapshot(self):
        """
        Export ALL temporally mature shadow grasp modes.

        Important:
        - Read-only snapshot of existing shadow tracks.
        - Does NOT modify association, scoring, RANSAC, gates or selected track.
        - Only tracks satisfying the same production maturity requirement
          are exposed for downstream MoveIt reachability testing.
        """
        MIN_HITS = 6
        MAX_MISSES = 2

        out = []

        for t in self.shadow_tracks:
            try:
                hits = int(t.get("hits", 0))
                misses = int(t.get("misses", 999))

                if hits < MIN_HITS or misses > MAX_MISSES:
                    continue

                ph = list(t.get("position_history") or [])
                if not ph:
                    continue

                xs = [float(p[0]) for p in ph]
                ys = [float(p[1]) for p in ph]
                zs = [float(p[2]) for p in ph]

                position = [
                    float(self._shadow_median(xs)),
                    float(self._shadow_median(ys)),
                    float(self._shadow_median(zs)),
                ]

                R = t.get("last_rotation")
                if (
                    not isinstance(R, (list, tuple))
                    or len(R) != 3
                    or any(
                        not isinstance(row, (list, tuple))
                        or len(row) != 3
                        for row in R
                    )
                ):
                    continue

                rotation = [
                    [float(v) for v in row]
                    for row in R
                ]

                widths = [
                    float(v)
                    for v in (t.get("width_history") or [])
                ]
                scores = [
                    float(v)
                    for v in (t.get("score_history") or [])
                ]
                angles = [
                    float(v)
                    for v in (t.get("surface_angle_history") or [])
                ]

                if not widths or not scores:
                    continue

                out.append({
                    "track_id": int(t["id"]),
                    "hits": hits,
                    "misses": misses,
                    "selected": (
                        self.shadow_selected_track_id is not None
                        and int(t["id"])
                        == int(self.shadow_selected_track_id)
                    ),
                    "candidate_index": int(
                        t.get("last_candidate_index", -1)
                    ),
                    "position_camera_m": position,
                    "rotation_camera": rotation,
                    "width_m": float(
                        self._shadow_median(widths)
                    ),
                    "score": float(
                        self._shadow_median(scores)
                    ),
                    "surface_angle_deg": (
                        None
                        if not angles
                        else float(self._shadow_median(angles))
                    ),
                })

            except Exception:
                continue

        # Stable/reliable modes first.
        out.sort(
            key=lambda x: (
                0 if x["selected"] else 1,
                -x["hits"],
                x["misses"],
                -x["score"],
            )
        )

        return out

    def _shadow_update(
        self,
        candidates,
        det,
        object_centroid,
        surface_normal=None,
        object_yaw_mod90_deg=None,
    ):
        POS_GATE_MM = 15.0
        ROT_GATE_DEG = 25.0
        MAX_MISSES = 2
        MIN_HITS = 6
        HISTORY = 5

        NORMAL_ALPHA = 0.20
        NORMAL_RESET_DEG = 12.0
        NORMAL_RESET_COUNT = 2

        YAW_ALPHA = 0.20
        YAW_RESET_DEG = 12.0
        YAW_RESET_COUNT = 2

        # Stabilize rotation around the grasp approach axis.
        # Surface-normal motion is still allowed normally, while
        # GraspNet in-plane candidate jitter is rate-limited.
        ROLL_ALPHA = 0.10
        ROLL_MAX_STEP_DEG = 1.20

        MAX_SURFACE_ANGLE_DEG = 35.0

        # Lazy state so we do not need to touch __init__.
        if not hasattr(self, "shadow_surface_normal_ema"):
            self.shadow_surface_normal_ema = None
            self.shadow_normal_large_count = 0
            self.shadow_yaw_ema = None
            self.shadow_yaw_large_count = 0

        pose_reset = False
        pose_reset_reason = None
        normal_delta_deg = None
        yaw_delta_deg = None

        # ----------------------------------------------------
        # Target identity change: clear everything.
        # ----------------------------------------------------
        if (
            self.shadow_target_det is not None
            and not self._same_target(
                self.shadow_target_det,
                det,
            )
        ):
            self._shadow_reset()

            self.shadow_surface_normal_ema = None
            self.shadow_normal_large_count = 0
            self.shadow_yaw_ema = None
            self.shadow_yaw_large_count = 0

            pose_reset = True
            pose_reset_reason = "TARGET_CHANGED"

        self.shadow_target_det = dict(det)

        # ----------------------------------------------------
        # Surface normal adaptive filtering.
        # ----------------------------------------------------
        raw_normal = self._shadow_unit(
            surface_normal
        )

        if raw_normal is None:
            return {
                "valid": False,
                "state": "NO_SURFACE_NORMAL",
                "track_count": len(self.shadow_tracks),
                "pose_reset": pose_reset,
                "pose_reset_reason": pose_reset_reason,
            }

        if self.shadow_surface_normal_ema is None:
            self.shadow_surface_normal_ema = raw_normal
            self.shadow_normal_large_count = 0

        else:
            # Keep same hemisphere.
            if float(
                np.dot(
                    self.shadow_surface_normal_ema,
                    raw_normal,
                )
            ) < 0.0:
                raw_normal = -raw_normal

            normal_delta_deg = (
                self._shadow_vector_angle_deg(
                    self.shadow_surface_normal_ema,
                    raw_normal,
                )
            )

            if normal_delta_deg >= NORMAL_RESET_DEG:
                self.shadow_normal_large_count += 1
            else:
                self.shadow_normal_large_count = 0

            if (
                self.shadow_normal_large_count
                >= NORMAL_RESET_COUNT
            ):
                # Real physical pose change.
                self.shadow_surface_normal_ema = raw_normal
                self.shadow_normal_large_count = 0

                # Clear grasp modes only. Same object identity remains.
                self.shadow_tracks = []
                self.shadow_selected_track_id = None

                pose_reset = True
                pose_reset_reason = "SURFACE_NORMAL_CHANGED"

                # If tilt and yaw changed together, seed yaw below
                # directly from the new pose instead of double-reset.
                self.shadow_yaw_ema = None
                self.shadow_yaw_large_count = 0

            else:
                mixed = (
                    (1.0 - NORMAL_ALPHA)
                    * self.shadow_surface_normal_ema
                    + NORMAL_ALPHA
                    * raw_normal
                )

                mixed = self._shadow_unit(mixed)

                if mixed is not None:
                    self.shadow_surface_normal_ema = mixed

        filtered_normal = np.asarray(
            self.shadow_surface_normal_ema,
            dtype=np.float64,
        )

        # ----------------------------------------------------
        # Square yaw adaptive filtering / pose-change reset.
        # Circle intentionally does not use yaw reset.
        # ----------------------------------------------------
        cls_text = str(
            det.get("class_name")
            or det.get("class")
            or det.get("label")
            or ""
        ).lower()

        is_square = (
            "vuong" in cls_text
            or "square" in cls_text
        )

        if (
            is_square
            and object_yaw_mod90_deg is not None
        ):
            yaw = float(
                object_yaw_mod90_deg
            ) % 90.0

            if self.shadow_yaw_ema is None:
                self.shadow_yaw_ema = yaw
                self.shadow_yaw_large_count = 0

            else:
                diff = self._shadow_yaw_diff_deg(
                    yaw,
                    self.shadow_yaw_ema,
                )

                yaw_delta_deg = abs(diff)

                if yaw_delta_deg >= YAW_RESET_DEG:
                    self.shadow_yaw_large_count += 1
                else:
                    self.shadow_yaw_large_count = 0

                if (
                    self.shadow_yaw_large_count
                    >= YAW_RESET_COUNT
                ):
                    self.shadow_yaw_ema = yaw
                    self.shadow_yaw_large_count = 0

                    self.shadow_tracks = []
                    self.shadow_selected_track_id = None

                    pose_reset = True
                    pose_reset_reason = "SQUARE_YAW_CHANGED"

                else:
                    self.shadow_yaw_ema = (
                        self.shadow_yaw_ema
                        + YAW_ALPHA * diff
                    ) % 90.0

        else:
            # No yaw semantics for round workpieces.
            self.shadow_yaw_ema = None
            self.shadow_yaw_large_count = 0

        cx = float(object_centroid[0])
        cy = float(object_centroid[1])
        cz = float(object_centroid[2])

        # ----------------------------------------------------
        # Candidate filtering:
        # GraspNet candidate must already be reasonably aligned
        # with the actual workpiece surface (<=35 deg).
        # Then its approach is snapped exactly to filtered normal.
        # ----------------------------------------------------
        valid = []

        for index, c in enumerate(candidates):
            try:
                self.client.validate_candidate(c)

                Rraw = c["rotation_camera"]

                raw_a = np.asarray(
                    [
                        float(Rraw[0][0]),
                        float(Rraw[1][0]),
                        float(Rraw[2][0]),
                    ],
                    dtype=np.float64,
                )

                raw_a = self._shadow_unit(raw_a)

                if raw_a is None:
                    continue

                align = abs(
                    float(
                        np.dot(
                            raw_a,
                            filtered_normal,
                        )
                    )
                )

                align = max(
                    0.0,
                    min(1.0, align),
                )

                surface_angle_deg = math.degrees(
                    math.acos(align)
                )

                if (
                    surface_angle_deg
                    > MAX_SURFACE_ANGLE_DEG
                ):
                    continue

                aligned_rotation = (
                    self._shadow_normal_aligned_rotation(
                        Rraw,
                        filtered_normal,
                    )
                )

                if aligned_rotation is None:
                    continue

                p3 = c["translation_camera_m"]

                valid.append({
                    "index": int(index),
                    "candidate": c,
                    "aligned_rotation": aligned_rotation,
                    "surface_angle_deg": float(
                        surface_angle_deg
                    ),
                    "dx_mm": 1000.0 * (
                        float(p3[0]) - cx
                    ),
                    "dy_mm": 1000.0 * (
                        float(p3[1]) - cy
                    ),
                    "dz_mm": 1000.0 * (
                        float(p3[2]) - cz
                    ),
                    "score": float(c["score"]),
                })

            except Exception:
                continue

        # Keep score floor, but score does not get sole authority.
        if valid:
            best_score = max(
                x["score"]
                for x in valid
            )

            valid = [
                x for x in valid
                if x["score"] >= best_score - 0.10
            ]

        for t in self.shadow_tracks:
            t["matched_this_frame"] = False

        pairs = []

        for ci, c in enumerate(valid):
            for ti, t in enumerate(self.shadow_tracks):
                dx = c["dx_mm"] - t["mean_dx_mm"]
                dy = c["dy_mm"] - t["mean_dy_mm"]
                dz = c["dz_mm"] - t["mean_dz_mm"]

                pos_mm = math.sqrt(
                    dx * dx
                    + dy * dy
                    + dz * dz
                )

                rot_deg = self._shadow_rot_angle_deg(
                    t.get("match_rotation", t["last_rotation"]),
                    c["aligned_rotation"],
                )

                if (
                    pos_mm <= POS_GATE_MM
                    and rot_deg <= ROT_GATE_DEG
                ):
                    pairs.append(
                        (
                            pos_mm + 0.25 * rot_deg,
                            ci,
                            ti,
                        )
                    )

        pairs.sort()

        used_candidates = set()
        used_tracks = set()

        for _, ci, ti in pairs:
            if (
                ci in used_candidates
                or ti in used_tracks
            ):
                continue

            used_candidates.add(ci)
            used_tracks.add(ti)

            c = valid[ci]
            t = self.shadow_tracks[ti]

            t["matched_this_frame"] = True
            t["misses"] = 0
            t["hits"] += 1

            # Association state follows the latest matched candidate.
            # Production output rotation remains independently smoothed
            # in t["last_rotation"] below.
            t["match_rotation"] = [
                [float(v) for v in row]
                for row in c["aligned_rotation"]
            ]

            t["offset_history"].append(
                (
                    c["dx_mm"],
                    c["dy_mm"],
                    c["dz_mm"],
                )
            )

            if len(t["offset_history"]) > HISTORY:
                t["offset_history"].pop(0)

            # Absolute grasp position history.
            # This is deliberately independent of the current
            # object centroid so centroid/depth jitter cannot move
            # an already stable grasp pose.
            p3 = c["candidate"]["translation_camera_m"]

            t["position_history"].append(
                (
                    float(p3[0]),
                    float(p3[1]),
                    float(p3[2]),
                )
            )

            if len(t["position_history"]) > HISTORY:
                t["position_history"].pop(0)

            t["width_history"].append(
                float(
                    c["candidate"]["width_m"]
                )
            )

            if len(t["width_history"]) > HISTORY:
                t["width_history"].pop(0)

            t["score_history"].append(
                float(
                    c["candidate"]["score"]
                )
            )

            if len(t["score_history"]) > HISTORY:
                t["score_history"].pop(0)

            t["surface_angle_history"].append(
                float(
                    c["surface_angle_deg"]
                )
            )

            if len(t["surface_angle_history"]) > HISTORY:
                t["surface_angle_history"].pop(0)

            # ------------------------------------------------
            # Temporal in-plane roll stabilization.
            #
            # Approach axis continues to follow filtered_normal.
            # Only rotation around that approach axis is filtered.
            # This prevents GraspNet candidate-index changes from
            # rotating the gripper ~15 deg while the object is still.
            # ------------------------------------------------
            prev_aligned = self._shadow_normal_aligned_rotation(
                t["last_rotation"],
                filtered_normal,
            )

            cand_R = np.asarray(
                c["aligned_rotation"],
                dtype=np.float64,
            ).reshape(3, 3)

            if prev_aligned is None:
                t["last_rotation"] = [
                    [float(v) for v in row]
                    for row in c["aligned_rotation"]
                ]
            else:
                prev_R = np.asarray(
                    prev_aligned,
                    dtype=np.float64,
                ).reshape(3, 3)

                a = self._shadow_unit(prev_R[:, 0])
                b_prev = self._shadow_unit(prev_R[:, 1])

                if a is None or b_prev is None:
                    t["last_rotation"] = [
                        [float(v) for v in row]
                        for row in c["aligned_rotation"]
                    ]
                else:
                    # Candidate in-plane axis projected onto the
                    # current tangent plane.
                    b_cand0 = (
                        cand_R[:, 1]
                        - float(np.dot(cand_R[:, 1], a)) * a
                    )
                    b_cand = self._shadow_unit(b_cand0)

                    if b_cand is None:
                        # Do not introduce a rotation jump if the
                        # current candidate tangent axis is degenerate.
                        t["last_rotation"] = [
                            [float(v) for v in row]
                            for row in prev_R
                        ]
                    else:
                        # Signed roll difference around approach axis.
                        sin_d = float(
                            np.dot(
                                a,
                                np.cross(b_prev, b_cand),
                            )
                        )
                        cos_d = float(
                            np.dot(b_prev, b_cand)
                        )

                        sin_d = max(-1.0, min(1.0, sin_d))
                        cos_d = max(-1.0, min(1.0, cos_d))

                        roll_delta_deg = math.degrees(
                            math.atan2(sin_d, cos_d)
                        )

                        # Low-pass + hard per-frame rate limit.
                        roll_step_deg = (
                            ROLL_ALPHA * roll_delta_deg
                        )
                        roll_step_deg = max(
                            -ROLL_MAX_STEP_DEG,
                            min(
                                ROLL_MAX_STEP_DEG,
                                roll_step_deg,
                            ),
                        )

                        theta = math.radians(
                            roll_step_deg
                        )

                        # Rodrigues rotation in tangent plane.
                        b_new = (
                            math.cos(theta) * b_prev
                            + math.sin(theta)
                            * np.cross(a, b_prev)
                        )

                        b_new = self._shadow_unit(b_new)

                        if b_new is None:
                            t["last_rotation"] = [
                                [float(v) for v in row]
                                for row in prev_R
                            ]
                        else:
                            c_new = self._shadow_unit(
                                np.cross(a, b_new)
                            )

                            if c_new is None:
                                t["last_rotation"] = [
                                    [float(v) for v in row]
                                    for row in prev_R
                                ]
                            else:
                                # Re-orthogonalize.
                                b_new = self._shadow_unit(
                                    np.cross(c_new, a)
                                )

                                stable_R = np.column_stack(
                                    (a, b_new, c_new)
                                )

                                t["last_rotation"] = [
                                    [float(v) for v in row]
                                    for row in stable_R
                                ]

            t["last_candidate_index"] = int(
                c["index"]
            )

            xs = [
                q[0]
                for q in t["offset_history"]
            ]
            ys = [
                q[1]
                for q in t["offset_history"]
            ]
            zs = [
                q[2]
                for q in t["offset_history"]
            ]

            t["mean_dx_mm"] = sum(xs) / len(xs)
            t["mean_dy_mm"] = sum(ys) / len(ys)
            t["mean_dz_mm"] = sum(zs) / len(zs)

        # Tracks not seen this frame accumulate misses.
        for ti, t in enumerate(self.shadow_tracks):
            if ti not in used_tracks:
                t["misses"] += 1

        # Spawn modes from unmatched candidates.
        for ci, c in enumerate(valid):
            if ci in used_candidates:
                continue

            self.shadow_tracks.append({
                "id": int(
                    self.shadow_next_track_id
                ),
                "hits": 1,
                "misses": 0,
                "matched_this_frame": True,
                "mean_dx_mm": float(
                    c["dx_mm"]
                ),
                "mean_dy_mm": float(
                    c["dy_mm"]
                ),
                "mean_dz_mm": float(
                    c["dz_mm"]
                ),
                "offset_history": [
                    (
                        float(c["dx_mm"]),
                        float(c["dy_mm"]),
                        float(c["dz_mm"]),
                    )
                ],
                "position_history": [
                    (
                        float(
                            c["candidate"]["translation_camera_m"][0]
                        ),
                        float(
                            c["candidate"]["translation_camera_m"][1]
                        ),
                        float(
                            c["candidate"]["translation_camera_m"][2]
                        ),
                    )
                ],
                "width_history": [
                    float(
                        c["candidate"]["width_m"]
                    )
                ],
                "score_history": [
                    float(
                        c["candidate"]["score"]
                    )
                ],
                "surface_angle_history": [
                    float(
                        c["surface_angle_deg"]
                    )
                ],
                "last_rotation": [
                    [float(v) for v in row]
                    for row in c["aligned_rotation"]
                ],
                "match_rotation": [
                    [float(v) for v in row]
                    for row in c["aligned_rotation"]
                ],
                "last_candidate_index": int(
                    c["index"]
                ),
            })

            self.shadow_next_track_id += 1

        self.shadow_tracks = [
            t for t in self.shadow_tracks
            if t["misses"] <= MAX_MISSES
        ]

        selected = None

        if self.shadow_selected_track_id is not None:
            for t in self.shadow_tracks:
                if (
                    t["id"]
                    == self.shadow_selected_track_id
                ):
                    selected = t
                    break

        # Do not jump modes while selected mode is still alive.
        if selected is None:
            mature = [
                t for t in self.shadow_tracks
                if t["hits"] >= MIN_HITS
            ]

            if mature:
                selected = max(
                    mature,
                    key=lambda t: (
                        t["hits"],
                        -t["misses"],
                    ),
                )

                self.shadow_selected_track_id = (
                    selected["id"]
                )

        common = {
            "pose_reset": bool(pose_reset),
            "pose_reset_reason": pose_reset_reason,
            "surface_normal_raw": [
                float(x)
                for x in raw_normal
            ],
            "surface_normal_filtered": [
                float(x)
                for x in filtered_normal
            ],
            "normal_delta_deg": (
                None
                if normal_delta_deg is None
                else float(normal_delta_deg)
            ),
            "yaw_filtered_deg": (
                None
                if self.shadow_yaw_ema is None
                else float(self.shadow_yaw_ema)
            ),
            "yaw_delta_deg": (
                None
                if yaw_delta_deg is None
                else float(yaw_delta_deg)
            ),
            "eligible_candidate_count": int(
                len(valid)
            ),
        }

        if selected is None:
            return {
                "valid": False,
                "state": "WARMING",
                "track_count": len(
                    self.shadow_tracks
                ),
                **common,
            }

        xs = [
            q[0]
            for q in selected["offset_history"]
        ]
        ys = [
            q[1]
            for q in selected["offset_history"]
        ]
        zs = [
            q[2]
            for q in selected["offset_history"]
        ]

        dx_mm = self._shadow_median(xs)
        dy_mm = self._shadow_median(ys)
        dz_mm = self._shadow_median(zs)

        width_m = self._shadow_median(
            selected["width_history"]
        )

        score = self._shadow_median(
            selected["score_history"]
        )

        surface_angle = self._shadow_median(
            selected["surface_angle_history"]
        )

        position_history = selected["position_history"]

        px = self._shadow_median(
            [q[0] for q in position_history]
        )
        py = self._shadow_median(
            [q[1] for q in position_history]
        )
        pz = self._shadow_median(
            [q[2] for q in position_history]
        )

        # Production shadow XYZ comes from the temporal history
        # of absolute GraspNet positions, NOT from the current
        # object centroid.  In HOLD this history is unchanged,
        # therefore the held grasp position is exactly frozen.
        position = [
            float(px),
            float(py),
            float(pz),
        ]

        # Important for HOLD:
        # align last stable roll to CURRENT filtered surface normal.
        final_rotation = (
            self._shadow_normal_aligned_rotation(
                selected["last_rotation"],
                filtered_normal,
            )
        )

        if final_rotation is None:
            return {
                "valid": False,
                "state": "BAD_FINAL_ROTATION",
                "track_count": len(
                    self.shadow_tracks
                ),
                **common,
            }

        state = (
            "TRACKED"
            if selected["matched_this_frame"]
            else "HOLD"
        )

        return {
            "valid": True,
            "state": state,
            "track_id": int(selected["id"]),
            "hits": int(selected["hits"]),
            "misses": int(selected["misses"]),
            "track_count": int(
                len(self.shadow_tracks)
            ),
            "candidate_index": int(
                selected["last_candidate_index"]
            ),
            "position_camera_m": [
                float(x)
                for x in position
            ],
            "rotation_camera": final_rotation,
            "width_m": float(width_m),
            "score": float(score),
            "surface_angle_before_snap_deg": float(
                surface_angle
            ),
            "surface_angle_after_snap_deg": 0.0,
            **common,
        }


    def _current_detection(self):
        with self.lock:
            return None if self.latest_detection is None else dict(self.latest_detection)

    def _publish_failure(self, state: str, reason: str, det=None, extra=None) -> None:
        self.last_state = state
        self.last_error = reason
        payload = {
            "source": "DATN_GRASP_V2",
            "ok": False,
            "state": state,
            "reason": reason,
            "camera_frame": "camera_color_optical_frame",
            "server_url": self.server_url,
        }
        if isinstance(det, dict):
            payload.update({
                "source_rgb_seq": det.get("rgb_seq"),
                "source_rgb_stamp_s": det.get("rgb_stamp_s"),
                "class_id": det.get("class_id"),
                "class_name": det.get("class_name"),
                "locked_center": det.get("locked_center"),
            })
        if extra:
            payload.update(extra)
        self.publish(payload)

    def process_once(self) -> None:
        det_items, intr, depth_items = self._snapshot()
        now = time.monotonic()

        if not det_items or intr is None:
            self.last_state = "WAITING_INPUT"
            return

        latest_det, latest_det_rx = det_items[-1]

        # Safety rule: fallback is allowed only while the CURRENT target is
        # still freshly tracked.  Never resurrect an old target after loss.
        if now - latest_det_rx > self.max_detection_age_s:
            self.last_state = "STALE_DETECTION"
            return

        if (
            latest_det.get("state") != "TRACKED"
            or not latest_det.get("target_present")
        ):
            self.last_state = "NO_TRACKED_TARGET"
            return

        latest_polygon = latest_det.get("mask_polygon")
        if (
            not isinstance(latest_polygon, list)
            or len(latest_polygon) < 3
        ):
            self._publish_failure(
                "NO_MASK",
                "tracked detection has no segmentation polygon",
                latest_det,
            )
            return

        if latest_det.get("rgb_stamp_s") is None:
            self._publish_failure(
                "NO_RGB_STAMP",
                "detection has no rgb_stamp_s",
                latest_det,
            )
            return

        det = None
        det_rx = None
        depth_msg = None
        sync_delta = None
        nearest_failed_delta = None

        # Newest -> oldest.  Maximum history is deliberately only 3
        # detections and every candidate must still satisfy max_detection_age.
        for index in range(len(det_items) - 1, -1, -1):
            candidate, candidate_rx = det_items[index]

            if now - candidate_rx > self.max_detection_age_s:
                continue

            if (
                candidate.get("state") != "TRACKED"
                or not candidate.get("target_present")
            ):
                continue

            if (
                index != len(det_items) - 1
                and not self._same_target(latest_det, candidate)
            ):
                continue

            polygon_candidate = candidate.get("mask_polygon")
            if (
                not isinstance(polygon_candidate, list)
                or len(polygon_candidate) < 3
            ):
                continue

            candidate_stamp = candidate.get("rgb_stamp_s")
            if candidate_stamp is None:
                continue

            candidate_depth, candidate_delta = self._select_depth(
                depth_items,
                float(candidate_stamp),
            )

            if candidate_delta is not None:
                if (
                    nearest_failed_delta is None
                    or candidate_delta < nearest_failed_delta
                ):
                    nearest_failed_delta = candidate_delta

            if candidate_depth is None:
                continue

            det = candidate
            det_rx = candidate_rx
            depth_msg = candidate_depth
            sync_delta = candidate_delta
            break

        if det is None or depth_msg is None:
            self._publish_failure(
                "NO_SYNCED_DEPTH",
                (
                    f"no aligned depth within "
                    f"{self.sync_slop_s:.3f}s for last "
                    f"{len(det_items)} detections"
                ),
                latest_det,
                {
                    "rgb_depth_delta_ms": (
                        None
                        if nearest_failed_delta is None
                        else float(nearest_failed_delta * 1000.0)
                    ),
                    "detection_cache_checked": int(len(det_items)),
                },
            )
            return

        polygon = det["mask_polygon"]
        rgb_stamp_s = float(det["rgb_stamp_s"])

        started = time.monotonic()
        try:
            depth_m = depth_image_to_meters(depth_msg)
            sample = self.builder.build(depth_m=depth_m, mask_polygon=polygon, intr=intr)

            bbox = det.get("bbox_xyxy")
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                bbox = [0.0, 0.0, float(intr.width - 1), float(intr.height - 1)]
            conf = det.get("confidence")
            confidence = float(conf) if conf is not None and math.isfinite(float(conf)) else 0.0
            class_id = int(det.get("class_id", -1))
            class_name = str(det.get("class_name", "unknown"))

            npz = self.client.sample_to_npz_bytes(
                object_points=sample.object_points,
                scene_points=sample.scene_points,
                class_id=class_id,
                class_name=class_name,
                confidence=confidence,
                bbox_xyxy=bbox,
                object_median_z=sample.object_median_z,
                camera_frame=intr.frame_id or "camera_color_optical_frame",
                width=intr.width,
                height=intr.height,
                fx=intr.fx,
                fy=intr.fy,
                cx=intr.cx,
                cy=intr.cy,
            )

            # Keep the existing server health contract, but all network work is
            # isolated in this worker thread and cannot block YOLO/XYZ.
            self.client.health()
            request_started = time.monotonic()
            response = self.client.infer(sample_bytes=npz, top_k=self.top_k)
            self.last_latency_ms = (time.monotonic() - request_started) * 1000.0

            current = self._current_detection()
            if current is None or not same_target(det, current, self.max_target_center_shift_px):
                self.drop_count += 1
                self._publish_failure(
                    "STALE_RESPONSE",
                    "target changed while GraspNet request was in flight",
                    det,
                    {"graspnet_request_latency_ms": self.last_latency_ms},
                )
                return

            if not response.get("ok"):
                raise RuntimeError("GraspNet returned ok=false: " + json.dumps(response, ensure_ascii=False)[:1200])
            candidates = self.client.response_candidates(response)
            if not candidates:
                raise RuntimeError("GraspNet returned no grasp candidates")
            best = candidates[0]
            self.client.validate_candidate(best)

            # Diagnostic A/B only.  Does NOT replace production best.
            object_centroid = sample.object_points.mean(axis=0)

            # Diagnostic only for now. Shadow/production selection is
            # intentionally unchanged until inclined-object tests pass.
            raw_surface = self._estimate_surface_plane(
                sample.object_points
            )

            # Temporal association prevents a stationary tilted object
            # from switching between competing visible planes.
            surface = self._associate_surface_plane(
                raw_surface,
                det,
            )

            surface_normal = (
                None
                if surface is None
                else surface["normal"]
            )

            object_yaw_mod90_deg = (
                self._mask_yaw_mod90_deg(
                    polygon
                )
            )

            shadow = self._shadow_update(
                candidates,
                det,
                object_centroid,
                surface_normal=surface_normal,
                object_yaw_mod90_deg=object_yaw_mod90_deg,
            )

            diag_selected = self._diag_select_candidate(
                candidates,
                det,
                object_centroid,
            )

            # Diagnostic candidate-set geometry.
            diag_candidate_rows = []

            for idx, candidate in enumerate(candidates):
                try:
                    self.client.validate_candidate(candidate)

                    p3 = candidate["translation_camera_m"]
                    R3 = candidate["rotation_camera"]

                    dx = 1000.0 * (
                        float(p3[0]) - float(object_centroid[0])
                    )
                    dy = 1000.0 * (
                        float(p3[1]) - float(object_centroid[1])
                    )
                    dz = 1000.0 * (
                        float(p3[2]) - float(object_centroid[2])
                    )

                    xy_mm = math.hypot(dx, dy)
                    xyz_mm = math.sqrt(
                        dx*dx + dy*dy + dz*dz
                    )

                    ax = float(R3[0][0])
                    ay = float(R3[1][0])
                    az = float(R3[2][0])

                    an = math.sqrt(
                        ax*ax + ay*ay + az*az
                    )

                    abs_z = (
                        0.0
                        if an <= 1e-12
                        else abs(az/an)
                    )

                    normal_angle_deg = None
                    normal_alignment_abs = None

                    if surface_normal is not None:
                        av = np.asarray(
                            [
                                ax / an,
                                ay / an,
                                az / an,
                            ],
                            dtype=np.float64,
                        )

                        sn = np.asarray(
                            surface_normal,
                            dtype=np.float64,
                        )

                        align = abs(
                            float(np.dot(av, sn))
                        )

                        align = max(
                            0.0,
                            min(1.0, align),
                        )

                        normal_alignment_abs = align

                        normal_angle_deg = math.degrees(
                            math.acos(align)
                        )

                    diag_candidate_rows.append({
                        "index": int(idx),
                        "surface_normal_angle_deg": (
                            None
                            if normal_angle_deg is None
                            else float(normal_angle_deg)
                        ),
                        "surface_normal_alignment_abs": (
                            None
                            if normal_alignment_abs is None
                            else float(normal_alignment_abs)
                        ),
                        "dx_mm": float(dx),
                        "dy_mm": float(dy),
                        "dz_mm": float(dz),
                        "xy_mm": float(xy_mm),
                        "xyz_mm": float(xyz_mm),
                        "abs_z": float(abs_z),
                        "approach": [
                            float(ax / an) if an > 1e-12 else 0.0,
                            float(ay / an) if an > 1e-12 else 0.0,
                            float(az / an) if an > 1e-12 else 0.0,
                        ],
                        "rotation": [
                            [float(v) for v in row]
                            for row in candidate["rotation_camera"]
                        ],
                        "score": float(candidate["score"]),
                        "width_m": float(candidate["width_m"]),
                    })

                except Exception:
                    continue

            diag_best_xy = (
                min(
                    diag_candidate_rows,
                    key=lambda x: x["xy_mm"]
                )
                if diag_candidate_rows
                else None
            )

            diag_best_xy_preferred_rows = [
                x for x in diag_candidate_rows
                if x["abs_z"] >= 0.80
            ]

            diag_best_xy_preferred = (
                min(
                    diag_best_xy_preferred_rows,
                    key=lambda x: x["xy_mm"]
                )
                if diag_best_xy_preferred_rows
                else None
            )

            self.request_seq += 1
            self.success_count += 1
            self.last_success_mono = time.monotonic()
            self.last_state = "VALID"
            self.last_error = ""
            result = {
                "source": "DATN_GRASP_V2",
                "ok": True,
                "state": "VALID",
                "grasp_seq": int(self.request_seq),
                "source_rgb_seq": det.get("rgb_seq"),
                "source_rgb_stamp_s": det.get("rgb_stamp_s"),
                "source_depth_stamp_s": _stamp_s(depth_msg.header.stamp),
                "rgb_depth_delta_ms": float(sync_delta * 1000.0),
                "class_id": class_id,
                "class_name": class_name,
                "confidence": confidence,
                "locked_center": det.get("locked_center"),
                "camera_frame": intr.frame_id or "camera_color_optical_frame",
                "object_point_count": int(len(sample.object_points)),
                "scene_point_count": int(len(sample.scene_points)),
                "object_median_z": float(sample.object_median_z),
                "candidate_count": int(len(candidates)),
                "requested_top_k": int(self.top_k),
                "returned_top_k": response.get("returned_top_k", len(candidates)),
                "grasp_position_camera_m": [float(x) for x in best["translation_camera_m"]],
                "grasp_rotation_camera": [[float(x) for x in row] for row in best["rotation_camera"]],
                "grasp_width_m": float(best["width_m"]),
                "grasp_score": float(best["score"]),

                # Shadow production-mode tracker.
                # Raw production grasp above is still unchanged.
                "shadow_grasp_valid": bool(
                    shadow.get("valid", False)
                ),
                "shadow_grasp_state": shadow.get("state"),
                "shadow_grasp_track_id": shadow.get("track_id"),
                "shadow_grasp_hits": shadow.get("hits"),
                "shadow_grasp_misses": shadow.get("misses"),
                "shadow_grasp_track_count": shadow.get("track_count"),
                "shadow_grasp_candidate_index": shadow.get(
                    "candidate_index"
                ),
                "shadow_grasp_position_camera_m": shadow.get(
                    "position_camera_m"
                ),
                "shadow_grasp_rotation_camera": shadow.get(
                    "rotation_camera"
                ),
                "shadow_grasp_width_m": shadow.get("width_m"),
                "shadow_grasp_score": shadow.get("score"),
                "shadow_pose_reset": shadow.get("pose_reset"),
                "shadow_pose_reset_reason": shadow.get(
                    "pose_reset_reason"
                ),
                "shadow_surface_normal_raw": shadow.get(
                    "surface_normal_raw"
                ),
                "shadow_surface_normal_filtered": shadow.get(
                    "surface_normal_filtered"
                ),
                # SHADOW_SURFACE_CENTER_EXPORT_V1
                # Diagnostic/downstream ranking only.
                # This is the RANSAC/SVD top-surface centre, NOT object centroid.
                "shadow_surface_center_camera_m": (
                    None
                    if surface is None
                    else [
                        float(x)
                        for x in surface["center"]
                    ]
                ),
                "shadow_normal_delta_deg": shadow.get(
                    "normal_delta_deg"
                ),
                "shadow_yaw_filtered_deg": shadow.get(
                    "yaw_filtered_deg"
                ),
                "shadow_yaw_delta_deg": shadow.get(
                    "yaw_delta_deg"
                ),
                "shadow_eligible_candidate_count": shadow.get(
                    "eligible_candidate_count"
                ),
                "shadow_mature_candidates_camera": (
                    self._shadow_mature_candidates_snapshot()
                ),
                "shadow_surface_angle_before_snap_deg": shadow.get(
                    "surface_angle_before_snap_deg"
                ),
                "shadow_surface_angle_after_snap_deg": shadow.get(
                    "surface_angle_after_snap_deg"
                ),

                # Diagnostic-only temporal selector fields.
                "diag_selector_candidate_index": (
                    None if diag_selected is None
                    else int(diag_selected[1]["index"])
                ),
                "diag_selector_score_floor": (
                    None if diag_selected is None
                    else float(diag_selected[1]["score_floor"])
                ),
                "diag_selector_reset": (
                    None if diag_selected is None
                    else bool(diag_selected[1]["reset"])
                ),
                "diag_selector_position_camera_m": (
                    None if diag_selected is None
                    else [
                        float(x)
                        for x in diag_selected[0]["translation_camera_m"]
                    ]
                ),
                "diag_selector_rotation_camera": (
                    None if diag_selected is None
                    else [
                        [float(x) for x in row]
                        for row in diag_selected[0]["rotation_camera"]
                    ]
                ),
                "diag_selector_width_m": (
                    None if diag_selected is None
                    else float(diag_selected[0]["width_m"])
                ),
                "diag_selector_score": (
                    None if diag_selected is None
                    else float(diag_selected[0]["score"])
                ),
                "diag_selector_prev_position_delta_mm": (
                    None if diag_selected is None
                    else diag_selected[1]["position_delta_mm"]
                ),
                "diag_selector_prev_approach_delta_deg": (
                    None if diag_selected is None
                    else diag_selected[1]["approach_delta_deg"]
                ),
                "diag_selector_prev_width_delta_mm": (
                    None if diag_selected is None
                    else diag_selected[1]["width_delta_mm"]
                ),
                "diag_selector_cost": (
                    None if diag_selected is None
                    else diag_selected[1]["cost"]
                ),
                "diag_selector_center_xy_mm": (
                    None if diag_selected is None
                    else diag_selected[1].get("center_xy_mm")
                ),
                "diag_selector_center_xyz_mm": (
                    None if diag_selected is None
                    else diag_selected[1].get("center_xyz_mm")
                ),
                "diag_selector_approach_abs_z": (
                    None if diag_selected is None
                    else diag_selected[1].get("approach_abs_z")
                ),

                "diag_object_centroid_camera_m": [
                    float(x) for x in object_centroid
                ],
                "diag_surface_normal_camera": (
                    None
                    if surface is None
                    else surface["normal"]
                ),
                "diag_surface_plane_rms_mm": (
                    None
                    if surface is None
                    else surface["rms_mm"]
                ),
                "diag_surface_plane_inlier_ratio": (
                    None
                    if surface is None
                    else surface["inlier_ratio"]
                ),
                "diag_surface_tilt_from_camera_z_deg": (
                    None
                    if surface is None
                    else surface[
                        "tilt_from_camera_z_deg"
                    ]
                ),
                "diag_object_yaw_mod90_deg": (
                    object_yaw_mod90_deg
                ),
                "diag_candidate_valid_count": int(
                    len(diag_candidate_rows)
                ),
                "diag_candidate_geometry": diag_candidate_rows,
                "diag_candidate_preferred_count": int(
                    len(diag_best_xy_preferred_rows)
                ),
                "diag_best_possible_xy_mm": (
                    None
                    if diag_best_xy is None
                    else float(diag_best_xy["xy_mm"])
                ),
                "diag_best_possible_xy_index": (
                    None
                    if diag_best_xy is None
                    else int(diag_best_xy["index"])
                ),
                "diag_best_preferred_xy_mm": (
                    None
                    if diag_best_xy_preferred is None
                    else float(
                        diag_best_xy_preferred["xy_mm"]
                    )
                ),
                "diag_best_preferred_xy_index": (
                    None
                    if diag_best_xy_preferred is None
                    else int(
                        diag_best_xy_preferred["index"]
                    )
                ),

                "nearest_object_distance_m": (
                    None if best.get("nearest_object_distance_m") is None
                    else float(best["nearest_object_distance_m"])
                ),
                "graspnet_request_latency_ms": float(self.last_latency_ms),
                "phase4_total_ms": float((time.monotonic() - started) * 1000.0),
            }
            self.publish(result)
        except Exception as exc:
            self._publish_failure(
                "ERROR",
                f"{type(exc).__name__}: {exc}",
                det,
                {
                    "rgb_depth_delta_ms": None if sync_delta is None else float(sync_delta * 1000.0),
                    "graspnet_request_latency_ms": self.last_latency_ms,
                },
            )
            self.get_logger().warning(
                f"Phase4 worker: {type(exc).__name__}: {exc}",
                throttle_duration_sec=2.0,
            )
            self.get_logger().debug(traceback.format_exc())

    def worker_loop(self) -> None:
        next_run = time.monotonic()
        while self.running and rclpy.ok():
            now = time.monotonic()
            if now < next_run:
                time.sleep(min(0.05, next_run - now))
                continue
            self.process_once()
            next_run = time.monotonic() + self.worker_period_s

    def publish_status_heartbeat(self) -> None:
        # Do not spam the result topic while waiting; only failures/valid grasps
        # are published by the worker. Log health locally instead.
        if self.last_error:
            self.get_logger().debug(
                f"grasp state={self.last_state} error={self.last_error}"
            )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = GraspWorkerV2()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
