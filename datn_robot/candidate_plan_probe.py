"""End-to-end DATN V2 fake target -> candidate -> MoveIt PLAN-only probe.

NO execution client exists here.
"""

from __future__ import annotations

import rclpy

from .pick_candidate import candidate_from_robot_target
from .plan_only_validator import CleanSupervisorPlanOnlyValidator


def fake_tilt30_robot_target() -> dict:
    """Fake /robot_v2/target reproducing the frozen 30-deg simulation grasp.

    After the fixed GraspNet-frame -> tool-frame mapping this becomes:

        grasp XYZ = [400, 0, 350] mm
        tool RPY  = [180, 30, 0] deg
        tool +Z   = [-0.5, 0, -0.8660254]
    """

    return {
        "source": "DATN_V2_FAKE_TARGET",
        "ok": True,
        "state": "VALID",
        "robot_frame": "robot_base",

        "grasp_position_robot_m": [
            0.400,
            0.000,
            0.350,
        ],

        # Grasp-frame orientation in robot_base.
        #
        # grasp +X = desired approach
        #           = tool +Z
        "grasp_rotation_robot": [
            [-0.5, 0.0, -0.8660254037844386],
            [0.0, -1.0, 0.0],
            [-0.8660254037844386, 0.0, 0.5],
        ],

        "gripper_width_m": 0.040,
        "grasp_score": 0.90,
        "class_id": 1,
        "class_name": "phoi_vuong",
        "source_rgb_seq": 1,
    }


def main() -> int:
    payload = fake_tilt30_robot_target()
    candidate = candidate_from_robot_target(payload)

    print("===== ROBOT PICK CANDIDATE =====")
    print(
        "grasp_mm="
        f"[{candidate.grasp_position_robot_m[0]*1000:.3f}, "
        f"{candidate.grasp_position_robot_m[1]*1000:.3f}, "
        f"{candidate.grasp_position_robot_m[2]*1000:.3f}]"
    )
    print(
        "approach="
        f"[{candidate.approach_axis_robot[0]:.6f}, "
        f"{candidate.approach_axis_robot[1]:.6f}, "
        f"{candidate.approach_axis_robot[2]:.6f}]"
    )
    print(
        "rpy_deg="
        f"[{candidate.rpy_deg[0]:.3f}, "
        f"{candidate.rpy_deg[1]:.3f}, "
        f"{candidate.rpy_deg[2]:.3f}]"
    )
    print(
        f"width_mm={candidate.gripper_width_m*1000:.3f}"
    )
    print(
        f"score={candidate.grasp_score:.3f}"
    )

    rclpy.init()
    node = CleanSupervisorPlanOnlyValidator()

    try:
        node.wait_ready()

        result, probes = node.adaptive_pregrasp(
            grasp_position_robot_m=(
                candidate.grasp_position_robot_m
            ),
            approach_axis_robot=(
                candidate.approach_axis_robot
            ),
            rpy_deg=candidate.rpy_deg,
            desired_distance_m=0.100,
            minimum_distance_m=0.015,
            shrink_ratio=0.75,
            path_mode="CARTESIAN_Z",
            speed_percent=8.0,
        )

        print()
        print("===== ADAPTIVE RESULT =====")

        if result is None:
            print("REJECTED")
            print(f"probes={len(probes)}")
            print("EXECUTION=DISABLED")
            return 2

        p = result.pregrasp_position_robot_m

        print(
            "ACCEPTED "
            f"distance_mm="
            f"{result.accepted_distance_m*1000:.3f}"
        )
        print(
            "pregrasp_mm="
            f"[{p[0]*1000:.3f}, "
            f"{p[1]*1000:.3f}, "
            f"{p[2]*1000:.3f}]"
        )
        print(f"probes={len(probes)}")
        print("EXECUTION=DISABLED")

        return 0

    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
