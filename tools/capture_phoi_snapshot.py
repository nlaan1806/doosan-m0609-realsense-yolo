#!/usr/bin/env python3

from __future__ import annotations

import hashlib
import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from datn_robot.camera_to_robot import CameraToRobotTransform
from datn_robot.pick_candidate import candidate_from_robot_target


TOPIC = "/vision_v2/phoi/grasp_result"

CAL = (
    Path.home()
    / "datn_v2_ws"
    / "calibration"
    / "camera_to_robot_calibration.json"
)

OUT_DIR = (
    Path.home()
    / "datn_v2_ws"
    / "test_data"
)

WAIT_FIRST_MATURE_S = 180.0

# Sau khi thấy mature đầu tiên:
# - nếu bắt được >=2 track thì chỉ gom thêm tối thiểu 10 s
# - nếu mới có 1 track thì chờ tối đa 30 s
MIN_COLLECT_S = 10.0
MAX_COLLECT_S = 30.0


def finite_vec3(v):
    try:
        if not isinstance(v, (list, tuple)) or len(v) != 3:
            return None
        q = [float(x) for x in v]
        if not all(math.isfinite(x) for x in q):
            return None
        return q
    except Exception:
        return None


def unit(v):
    q = finite_vec3(v)
    if q is None:
        return None

    n = math.sqrt(sum(x * x for x in q))
    if n <= 1e-12:
        return None

    return [x / n for x in q]


def tangent_distance(grasp, center, normal):
    p = finite_vec3(grasp)
    c = finite_vec3(center)
    n = unit(normal)

    if p is None or c is None or n is None:
        return None, None

    d = [p[i] - c[i] for i in range(3)]

    dn = sum(
        d[i] * n[i]
        for i in range(3)
    )

    tangent = [
        d[i] - dn * n[i]
        for i in range(3)
    ]

    tangent_mm = (
        math.sqrt(sum(x * x for x in tangent))
        * 1000.0
    )

    normal_mm = abs(dn) * 1000.0

    return tangent_mm, normal_mm


def pre_position(grasp, approach, distance_m):
    return [
        float(grasp[i])
        - float(distance_m) * float(approach[i])
        for i in range(3)
    ]


class Capture(Node):

    def __init__(self):
        super().__init__("datn_phoi_snapshot_capture")

        self.valid_messages = 0
        self.no_sync_messages = 0
        self.total_messages = 0

        self.first_mature_mono = None

        self.last_valid = None
        self.reference_message = None

        # track_id -> strongest mature observation
        self.pool = {}

        self.create_subscription(
            String,
            TOPIC,
            self.cb,
            10,
        )

    def cb(self, msg):
        self.total_messages += 1

        try:
            d = json.loads(msg.data)
        except Exception:
            return

        if not isinstance(d, dict):
            return

        if d.get("state") == "NO_SYNCED_DEPTH":
            self.no_sync_messages += 1
            return

        if (
            d.get("ok") is not True
            or d.get("state") != "VALID"
        ):
            return

        self.valid_messages += 1
        self.last_valid = d

        surface_center = finite_vec3(
            d.get("shadow_surface_center_camera_m")
        )

        surface_normal = unit(
            d.get("shadow_surface_normal_filtered")
        )

        modes = d.get(
            "shadow_mature_candidates_camera"
        )

        if (
            surface_center is None
            or surface_normal is None
            or not isinstance(modes, list)
            or not modes
        ):
            return

        if self.first_mature_mono is None:
            self.first_mature_mono = time.monotonic()
            self.reference_message = d

            print()
            print("[PASS] first mature scene captured")
            print(
                "[INFO] collecting alternative mature tracks..."
            )

        # Cập nhật reference bằng message có nhiều mature mode hơn.
        old_count = 0
        if isinstance(self.reference_message, dict):
            old = self.reference_message.get(
                "shadow_mature_candidates_camera"
            )
            if isinstance(old, list):
                old_count = len(old)

        if len(modes) >= old_count:
            self.reference_message = d

        for m in modes:
            if not isinstance(m, dict):
                continue

            try:
                track_id = int(m["track_id"])
                hits = int(m["hits"])
                misses = int(m["misses"])

                p = finite_vec3(
                    m.get("position_camera_m")
                )

                R = m.get("rotation_camera")

                if p is None:
                    continue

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

                tangent_mm, normal_offset_mm = (
                    tangent_distance(
                        p,
                        surface_center,
                        surface_normal,
                    )
                )

                row = {
                    "track_id": track_id,
                    "hits": hits,
                    "misses": misses,

                    "selected": bool(
                        m.get("selected", False)
                    ),

                    "candidate_index":
                        m.get("candidate_index"),

                    "position_camera_m": p,

                    "rotation_camera": [
                        [float(x) for x in r]
                        for r in R
                    ],

                    "width_m": float(
                        m.get("width_m")
                    ),

                    "score": float(
                        m.get("score")
                    ),

                    "surface_angle_deg":
                        m.get("surface_angle_deg"),

                    "surface_center_camera_m":
                        surface_center,

                    "surface_normal_camera":
                        surface_normal,

                    "center_tangent_distance_mm":
                        tangent_mm,

                    "surface_normal_offset_mm":
                        normal_offset_mm,

                    "source_rgb_seq":
                        d.get("source_rgb_seq"),

                    "source_rgb_stamp_s":
                        d.get("source_rgb_stamp_s"),
                }

                old = self.pool.get(track_id)

                # Lưu bản mạnh nhất của track:
                # hits nhiều hơn, misses ít hơn.
                if old is None:
                    self.pool[track_id] = row
                else:
                    old_key = (
                        int(old["hits"]),
                        -int(old["misses"]),
                    )

                    new_key = (
                        hits,
                        -misses,
                    )

                    if new_key >= old_key:
                        self.pool[track_id] = row

            except Exception:
                continue

    def done(self):
        if self.first_mature_mono is None:
            return False

        age = (
            time.monotonic()
            - self.first_mature_mono
        )

        if (
            len(self.pool) >= 2
            and age >= MIN_COLLECT_S
        ):
            return True

        return age >= MAX_COLLECT_S


def main():

    if not CAL.is_file():
        raise SystemExit(
            f"[FAIL] calibration missing: {CAL}"
        )

    calibration_raw = json.loads(
        CAL.read_text(encoding="utf-8")
    )

    calibration_sha256 = hashlib.sha256(
        CAL.read_bytes()
    ).hexdigest()

    tf = CameraToRobotTransform(CAL)

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    rclpy.init()

    node = Capture()

    print("=" * 70)
    print("DATN V2 - FREEZE CURRENT WORKPIECE / GRASP SCENE")
    print("READ ONLY - NO MOVEIT - NO ROBOT EXECUTION")
    print("=" * 70)
    print()
    print("Waiting for stable mature grasp data...")

    deadline = (
        time.monotonic()
        + WAIT_FIRST_MATURE_S
        + MAX_COLLECT_S
    )

    while (
        rclpy.ok()
        and time.monotonic() < deadline
    ):
        rclpy.spin_once(
            node,
            timeout_sec=0.20,
        )

        if node.done():
            break

    reference = (
        node.reference_message
        if node.reference_message is not None
        else node.last_valid
    )

    pool = list(node.pool.values())

    total_messages = node.total_messages
    valid_messages = node.valid_messages
    no_sync_messages = node.no_sync_messages

    node.destroy_node()

    if rclpy.ok():
        rclpy.shutdown()

    if reference is None:
        print("[FAIL] no VALID grasp_result captured")
        return 2

    if not pool:
        print(
            "[FAIL] no mature grasp track captured"
        )
        print(
            "[INFO] vision data existed, "
            "but no hits>=6 mature track during capture"
        )
        return 3

    surface_center_cam = finite_vec3(
        reference.get(
            "shadow_surface_center_camera_m"
        )
    )

    surface_normal_cam = unit(
        reference.get(
            "shadow_surface_normal_filtered"
        )
    )

    if (
        surface_center_cam is None
        or surface_normal_cam is None
    ):
        print(
            "[FAIL] mature data captured "
            "but surface centre/normal unavailable"
        )
        return 4

    # --------------------------------------------------------
    # Surface camera -> robot
    # --------------------------------------------------------

    surface_center_robot = [
        float(x)
        for x in tf.transform_point(
            surface_center_cam
        )
    ]

    Rcr = np.asarray(
        tf.R,
        dtype=np.float64,
    )

    surface_normal_robot_np = (
        Rcr
        @ np.asarray(
            surface_normal_cam,
            dtype=np.float64,
        )
    )

    surface_normal_robot_np /= np.linalg.norm(
        surface_normal_robot_np
    )

    surface_normal_robot = [
        float(x)
        for x in surface_normal_robot_np
    ]

    tilt = reference.get(
        "diag_surface_tilt_from_camera_z_deg"
    )

    if tilt is None:
        z = max(
            -1.0,
            min(
                1.0,
                abs(surface_normal_cam[2]),
            ),
        )
        tilt = math.degrees(
            math.acos(z)
        )

    # --------------------------------------------------------
    # Convert every mature grasp to robot/tool coordinates.
    # --------------------------------------------------------

    enriched = []

    for e in pool:

        p_robot = [
            float(x)
            for x in tf.transform_point(
                e["position_camera_m"]
            )
        ]

        R_robot_grasp = [
            [float(x) for x in row]
            for row in tf.transform_rotation(
                e["rotation_camera"]
            )
        ]

        target = {
            "source":
                "DATN_FROZEN_SCENE_CAPTURE_V1",

            "ok": True,
            "state": "VALID",

            "class_id":
                reference.get("class_id"),

            "class_name":
                reference.get("class_name"),

            "source_rgb_seq":
                e.get("source_rgb_seq"),

            "grasp_position_robot_m":
                p_robot,

            "grasp_rotation_robot":
                R_robot_grasp,

            "gripper_width_m":
                float(e["width_m"]),

            "grasp_score":
                float(e["score"]),
        }

        candidate = candidate_from_robot_target(
            target
        )

        approach_robot = [
            float(x)
            for x in candidate.approach_axis_robot
        ]

        rpy_deg = [
            float(x)
            for x in candidate.rpy_deg
        ]

        tool_rotation = [
            [float(x) for x in row]
            for row in candidate.rotation_robot_tool
        ]

        pre_examples = {}

        for mm in (100, 50, 30, 15):
            pre_examples[str(mm)] = (
                pre_position(
                    p_robot,
                    approach_robot,
                    mm / 1000.0,
                )
            )

        row = dict(e)

        row.update({
            "position_robot_m":
                p_robot,

            "rotation_robot_grasp":
                R_robot_grasp,

            "rotation_robot_tool":
                tool_rotation,

            "tool_approach_axis_robot":
                approach_robot,

            "tool_rpy_deg":
                rpy_deg,

            "pregrasp_examples_robot_m":
                pre_examples,
        })

        enriched.append(row)

    # Gần tâm trước, hits nhiều sau.
    enriched.sort(
        key=lambda e: (
            float(
                e["center_tangent_distance_mm"]
                if e["center_tangent_distance_mm"]
                is not None
                else 1e9
            ),
            -int(e["hits"]),
            -float(e["score"]),
        )
    )

    stamp = datetime.now().astimezone()

    filename = (
        "phoi_scene_snapshot_"
        + stamp.strftime("%Y%m%d-%H%M%S")
        + ".json"
    )

    output = OUT_DIR / filename
    latest = (
        OUT_DIR
        / "latest_phoi_snapshot.json"
    )

    snapshot = {
        "schema":
            "DATN_FROZEN_PHOI_SCENE_V1",

        "created_local_iso":
            stamp.isoformat(),

        "purpose":
            "Offline development without camera/GraspNet",

        "safety": {
            "contains_robot_execution_command":
                False,
            "contains_moveit_command":
                False,
            "measurement_is_frozen":
                True,
        },

        "source": {
            "topic": TOPIC,
            "total_messages":
                total_messages,
            "valid_messages":
                valid_messages,
            "no_sync_messages":
                no_sync_messages,
            "unique_mature_tracks":
                len(enriched),
        },

        "workpiece": {
            "class_id":
                reference.get("class_id"),

            "class_name":
                reference.get("class_name"),

            "confidence":
                reference.get("confidence"),

            "source_rgb_seq":
                reference.get("source_rgb_seq"),

            "source_rgb_stamp_s":
                reference.get(
                    "source_rgb_stamp_s"
                ),

            "camera_frame":
                reference.get(
                    "camera_frame",
                    "camera_color_optical_frame",
                ),

            "robot_frame":
                "robot_base",

            "locked_center_px":
                reference.get("locked_center"),

            "surface_center_camera_m":
                surface_center_cam,

            "surface_center_robot_m":
                surface_center_robot,

            "surface_normal_camera":
                surface_normal_cam,

            "surface_normal_robot":
                surface_normal_robot,

            "surface_tilt_from_camera_z_deg":
                float(tilt),

            "surface_plane_rms_mm":
                reference.get(
                    "diag_surface_plane_rms_mm"
                ),

            "surface_plane_inlier_ratio":
                reference.get(
                    "diag_surface_plane_inlier_ratio"
                ),

            "surface_yaw_filtered_deg":
                reference.get(
                    "shadow_yaw_filtered_deg"
                ),
        },

        "selected_shadow_grasp_at_capture": {
            "valid":
                reference.get(
                    "shadow_grasp_valid"
                ),

            "state":
                reference.get(
                    "shadow_grasp_state"
                ),

            "track_id":
                reference.get(
                    "shadow_grasp_track_id"
                ),

            "hits":
                reference.get(
                    "shadow_grasp_hits"
                ),

            "misses":
                reference.get(
                    "shadow_grasp_misses"
                ),

            "candidate_index":
                reference.get(
                    "shadow_grasp_candidate_index"
                ),

            "position_camera_m":
                reference.get(
                    "shadow_grasp_position_camera_m"
                ),

            "rotation_camera":
                reference.get(
                    "shadow_grasp_rotation_camera"
                ),

            "width_m":
                reference.get(
                    "shadow_grasp_width_m"
                ),

            "score":
                reference.get(
                    "shadow_grasp_score"
                ),
        },

        "mature_grasp_candidates":
            enriched,

        # Copy toàn bộ calibration để file tự chứa.
        "camera_to_robot_calibration": {
            "source_path":
                str(CAL),

            "sha256":
                calibration_sha256,

            "calibration_id":
                tf.calibration_id,

            "rmse_mm":
                float(tf.rmse_mm),

            "max_error_mm":
                float(tf.max_error_mm),

            "data":
                calibration_raw,
        },

        # Giữ nguyên 1 message thật để sau này
        # nếu cần ta có thể viết fake publisher/replay.
        "reference_grasp_result_raw":
            reference,
    }

    text = json.dumps(
        snapshot,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )

    output.write_text(
        text,
        encoding="utf-8",
    )

    latest.write_text(
        text,
        encoding="utf-8",
    )

    sha = hashlib.sha256(
        output.read_bytes()
    ).hexdigest()

    print()
    print("=" * 70)
    print("===== SNAPSHOT SUMMARY =====")
    print("=" * 70)

    print(
        "class =",
        snapshot["workpiece"]["class_name"],
    )

    print(
        "surface_center_camera_m =",
        [
            round(x, 6)
            for x in surface_center_cam
        ],
    )

    print(
        "surface_normal_camera =",
        [
            round(x, 6)
            for x in surface_normal_cam
        ],
    )

    print(
        "surface_normal_robot =",
        [
            round(x, 6)
            for x in surface_normal_robot
        ],
    )

    print(
        "surface_tilt_deg =",
        round(float(tilt), 3),
    )

    print(
        "surface_yaw_deg =",
        snapshot["workpiece"][
            "surface_yaw_filtered_deg"
        ],
    )

    print(
        "unique_mature_tracks =",
        len(enriched),
    )

    print()

    for i, e in enumerate(enriched, 1):

        print(
            f"GRASP #{i}:",
            f"track={e['track_id']}",
            f"hits={e['hits']}",
            f"misses={e['misses']}",
        )

        print(
            "  center_mm =",
            None
            if e["center_tangent_distance_mm"]
            is None
            else round(
                e["center_tangent_distance_mm"],
                3,
            ),
        )

        print(
            "  robot_xyz_mm =",
            [
                round(x * 1000.0, 3)
                for x in e["position_robot_m"]
            ],
        )

        print(
            "  approach_robot =",
            [
                round(x, 6)
                for x in
                e["tool_approach_axis_robot"]
            ],
        )

        print(
            "  tool_rpy_deg =",
            [
                round(x, 3)
                for x in e["tool_rpy_deg"]
            ],
        )

        print(
            "  width_mm =",
            round(
                e["width_m"] * 1000.0,
                3,
            ),
            "| score =",
            round(e["score"], 5),
        )

    print()
    print("CALIBRATION =", tf.calibration_id)
    print(
        "CAL_RMSE_MM =",
        round(float(tf.rmse_mm), 3),
    )

    print()
    print("SNAPSHOT_SAVED =", output)
    print("LATEST_COPY    =", latest)
    print("SHA256         =", sha)
    print()
    print("[PASS] CAMERA SCENE FROZEN FOR OFFLINE DEVELOPMENT")
    print("[PASS] NO ROBOT COMMAND WAS SENT")
    print("=" * 70)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
