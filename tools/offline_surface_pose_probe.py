#!/usr/bin/env python3

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import rclpy

from datn_robot.camera_to_robot import CameraToRobotTransform
from datn_robot.pick_candidate import rotation_matrix_to_rpy_deg
from datn_robot.grasp_tool_mapping import GRASPNET_TO_TOOL
from datn_robot.plan_only_validator import CleanSupervisorPlanOnlyValidator


SNAPSHOT = (
    Path.home()
    / "datn_v2_ws"
    / "test_data"
    / "latest_phoi_snapshot.json"
)

CAL = (
    Path.home()
    / "datn_v2_ws"
    / "calibration"
    / "camera_to_robot_calibration.json"
)

OUT = Path("/tmp/datn_offline_surface_target.json")

PRE_M = 0.030

# Nếu mặt gần phẳng thì đi thẳng xuống theo robot -Z.
FLAT_TILT_DEG = 10.0

# phoi_vuong: 4 góc tương đương do đối xứng 90 độ.
ROLL_OFFSETS_DEG = [0.0, 90.0, 180.0, 270.0]


def unit(v):
    a = np.asarray(v, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(a))
    if n <= 1e-12:
        raise ValueError("zero vector")
    return a / n


def project_to_plane(v, normal):
    v = np.asarray(v, dtype=np.float64).reshape(3)
    n = unit(normal)

    q = v - np.dot(v, n) * n

    mag = float(np.linalg.norm(q))
    if mag <= 1e-8:
        return None

    return q / mag


def make_tool_rotation(
    approach_robot,
    object_axis_robot,
    roll_offset_deg,
):
    """
    Tool +Z = approach.

    Tool +X được dựng theo trục của phôi nằm trên mặt.
    Sau đó có thể xoay 0/90/180/270 quanh chính approach.
    """

    z = unit(approach_robot)

    x0 = project_to_plane(
        object_axis_robot,
        z,
    )

    if x0 is None:
        # fallback chỉ để tạo basis.
        for ref in (
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
        ):
            x0 = project_to_plane(ref, z)
            if x0 is not None:
                break

    if x0 is None:
        raise ValueError("cannot construct tool basis")

    # Right-handed:
    # x cross y = z
    y0 = unit(np.cross(z, x0))
    x0 = unit(np.cross(y0, z))

    a = math.radians(float(roll_offset_deg))
    c = math.cos(a)
    s = math.sin(a)

    # Rotate x/y around local +Z.
    x = c * x0 + s * y0
    y = -s * x0 + c * y0

    R = np.column_stack((
        unit(x),
        unit(y),
        z,
    ))

    return R


def tool_to_grasp_rotation(R_tool):
    """
    Existing project convention:

      R_tool = R_grasp @ GRASPNET_TO_TOOL

    Therefore:

      R_grasp = R_tool @ GRASPNET_TO_TOOL.T

    This makes the saved target compatible with the existing
    candidate_from_robot_target()/dynamic executor.
    """

    M = np.asarray(
        GRASPNET_TO_TOOL,
        dtype=np.float64,
    )

    return (
        np.asarray(R_tool, dtype=np.float64)
        @ M.T
    )


def pre_position(grasp, approach):
    p = np.asarray(grasp, dtype=np.float64)
    a = unit(approach)

    return p - PRE_M * a


def main():

    print("=" * 72)
    print("DATN V2 - OFFLINE SURFACE-DRIVEN GRASP POSE")
    print("NO CAMERA | NO YOLO | NO GRASPNET | PLAN ONLY")
    print("=" * 72)

    if not SNAPSHOT.is_file():
        print("[FAIL] snapshot missing:", SNAPSHOT)
        return 2

    if not CAL.is_file():
        print("[FAIL] calibration missing:", CAL)
        return 2

    snap = json.loads(
        SNAPSHOT.read_text(encoding="utf-8")
    )

    workpiece = snap["workpiece"]

    class_name = workpiece.get("class_name")

    tilt_deg = float(
        workpiece["surface_tilt_from_camera_z_deg"]
    )

    normal_robot = unit(
        workpiece["surface_normal_robot"]
    )

    yaw_deg = float(
        workpiece.get(
            "surface_yaw_filtered_deg",
            0.0,
        )
        or 0.0
    )

    mature = list(
        snap.get("mature_grasp_candidates", [])
    )

    if not mature:
        print("[FAIL] snapshot contains no mature grasp")
        return 3

    # ---------------------------------------------------------
    # APPROACH POLICY
    # ---------------------------------------------------------

    if tilt_deg <= FLAT_TILT_DEG:
        mode = "FLAT_TOPDOWN"

        # robot_base +Z = up, therefore approach downward.
        approach_robot = np.array(
            [0.0, 0.0, -1.0],
            dtype=np.float64,
        )

    else:
        mode = "INCLINED_SURFACE_NORMAL"

        # Saved surface normal points outward/upward.
        # Gripper must move into surface in opposite direction.
        approach_robot = -normal_robot

    # ---------------------------------------------------------
    # OBJECT IN-PLANE AXIS
    # ---------------------------------------------------------
    #
    # yaw_filtered is measured in camera image plane.
    # Build that direction in camera optical XY,
    # transform it into robot_base, then project onto surface.
    # ---------------------------------------------------------

    yaw_rad = math.radians(yaw_deg)

    axis_camera = np.array(
        [
            math.cos(yaw_rad),
            math.sin(yaw_rad),
            0.0,
        ],
        dtype=np.float64,
    )

    tf = CameraToRobotTransform(CAL)

    axis_robot = (
        np.asarray(tf.R, dtype=np.float64)
        @ axis_camera
    )

    axis_robot = project_to_plane(
        axis_robot,
        approach_robot,
    )

    if axis_robot is None:
        print("[FAIL] cannot construct object tangent")
        return 4

    # ---------------------------------------------------------
    # Rank saved grasp points BEFORE MoveIt.
    # ---------------------------------------------------------

    mature.sort(
        key=lambda e: (
            float(
                e.get(
                    "center_tangent_distance_mm",
                    1e9,
                )
            ),
            -int(e.get("hits", 0)),
            -float(e.get("score", 0.0)),
        )
    )

    print()
    print("===== FROZEN SCENE =====")
    print("class =", class_name)
    print("tilt_deg =", round(tilt_deg, 3))
    print("yaw_deg =", round(yaw_deg, 3))
    print("policy =", mode)

    print(
        "surface_normal_robot =",
        [
            round(float(x), 6)
            for x in normal_robot
        ],
    )

    print(
        "approach_robot =",
        [
            round(float(x), 6)
            for x in approach_robot
        ],
    )

    print(
        "object_axis_robot =",
        [
            round(float(x), 6)
            for x in axis_robot
        ],
    )

    print(
        "saved_mature_grasps =",
        len(mature),
    )

    # ---------------------------------------------------------
    # MoveIt PLAN ONLY
    # ---------------------------------------------------------

    rclpy.init()

    validator = CleanSupervisorPlanOnlyValidator()

    try:
        validator.wait_ready()
    except Exception as exc:
        validator.destroy_node()
        rclpy.shutdown()

        print()
        print("[FAIL] MoveIt supervisor unavailable")
        print("reason =", exc)
        print(
            "Start Gazebo/MoveIt + motion_supervisor first."
        )
        return 5

    winner = None
    tested = 0

    try:
        print()
        print("===== FAST REACHABILITY SEARCH =====")

        for e in mature:

            track_id = e.get("track_id")

            grasp = np.asarray(
                e["position_robot_m"],
                dtype=np.float64,
            )

            center_mm = float(
                e.get(
                    "center_tangent_distance_mm",
                    9999.0,
                )
            )

            hits = int(e.get("hits", 0))
            misses = int(e.get("misses", 0))
            score = float(e.get("score", 0.0))

            pre = pre_position(
                grasp,
                approach_robot,
            )

            print()
            print(
                f"--- TRACK {track_id} ---"
            )

            print(
                "grasp_mm =",
                [
                    round(float(x) * 1000.0, 3)
                    for x in grasp
                ],
            )

            print(
                "PRE30_mm =",
                [
                    round(float(x) * 1000.0, 3)
                    for x in pre
                ],
            )

            print(
                f"center={center_mm:.2f}mm "
                f"hits={hits} "
                f"misses={misses} "
                f"score={score:.4f}"
            )

            for offset in ROLL_OFFSETS_DEG:

                tested += 1

                R_tool = make_tool_rotation(
                    approach_robot,
                    axis_robot,
                    offset,
                )

                rpy = rotation_matrix_to_rpy_deg(
                    R_tool.tolist()
                )

                # Verify tool +Z stays equal to approach.
                z_check = R_tool[:, 2]

                print()
                print(
                    f"  wrist_offset={offset:.0f}deg"
                )

                print(
                    "  rpy_deg =",
                    [
                        round(float(x), 3)
                        for x in rpy
                    ],
                )

                print(
                    "  tool_z =",
                    [
                        round(float(x), 6)
                        for x in z_check
                    ],
                )

                result = validator.probe_pose(
                    position_robot_m=pre.tolist(),
                    rpy_deg=rpy,
                    path_mode="FREE_TCP",
                    speed_percent=8.0,
                    owner="DATN_V2_OFFLINE_SURFACE_POLICY",
                )

                print(
                    "  MOVEIT =",
                    "PASS"
                    if result.success
                    else "FAIL"
                )

                if not result.success:
                    continue

                R_grasp = tool_to_grasp_rotation(
                    R_tool
                )

                winner = {
                    "source":
                        "DATN_OFFLINE_SURFACE_POLICY_V1",

                    "ok": True,
                    "state": "VALID",

                    "offline_snapshot":
                        str(SNAPSHOT),

                    "class_id":
                        workpiece.get("class_id"),

                    "class_name":
                        class_name,

                    "grasp_position_robot_m": [
                        float(x)
                        for x in grasp
                    ],

                    # Stored in grasp-frame convention so
                    # existing candidate parser remains compatible.
                    "grasp_rotation_robot": [
                        [
                            float(x)
                            for x in row
                        ]
                        for row in R_grasp
                    ],

                    "gripper_width_m":
                        float(e["width_m"]),

                    "grasp_score":
                        score,

                    "offline_policy": {
                        "mode": mode,

                        "surface_tilt_deg":
                            tilt_deg,

                        "surface_yaw_deg":
                            yaw_deg,

                        "surface_normal_robot":
                            [
                                float(x)
                                for x in normal_robot
                            ],

                        "approach_robot":
                            [
                                float(x)
                                for x in approach_robot
                            ],

                        "object_axis_robot":
                            [
                                float(x)
                                for x in axis_robot
                            ],

                        "wrist_offset_deg":
                            float(offset),

                        "selected_track_id":
                            track_id,

                        "track_hits":
                            hits,

                        "track_misses":
                            misses,

                        "center_distance_mm":
                            center_mm,

                        "test_pre_distance_m":
                            PRE_M,

                        "test_pre_position_robot_m":
                            [
                                float(x)
                                for x in pre
                            ],

                        "tool_rotation_robot": [
                            [
                                float(x)
                                for x in row
                            ]
                            for row in R_tool
                        ],

                        "tool_rpy_deg": [
                            float(x)
                            for x in rpy
                        ],
                    },
                }

                # FAST policy:
                # first geometrically good reachable pose wins.
                break

            if winner is not None:
                break

    finally:
        validator.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()

    print()
    print("=" * 72)

    if winner is None:
        print("OFFLINE_POSE=FAIL")
        print(
            "reason=no surface-driven PRE30 pose reachable"
        )
        print("tested =", tested)
        print("EXECUTION=DISABLED")
        print("=" * 72)
        return 6

    OUT.write_text(
        json.dumps(
            winner,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    pol = winner["offline_policy"]

    print("OFFLINE_POSE=PASS")
    print(
        "selected_track =",
        pol["selected_track_id"],
    )
    print(
        "policy =",
        pol["mode"],
    )
    print(
        "wrist_offset_deg =",
        pol["wrist_offset_deg"],
    )
    print(
        "center_distance_mm =",
        round(
            pol["center_distance_mm"],
            3,
        ),
    )
    print(
        "tool_rpy_deg =",
        [
            round(x, 3)
            for x in pol["tool_rpy_deg"]
        ],
    )
    print(
        "approach_robot =",
        [
            round(x, 6)
            for x in pol["approach_robot"]
        ],
    )
    print("saved_target =", OUT)
    print("EXECUTION=DISABLED")
    print("=" * 72)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
