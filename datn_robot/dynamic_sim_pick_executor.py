"""Candidate-driven DATN V2 simulation pick executor.

Pipeline
--------
robot target JSON
    -> RobotPickCandidate
    -> GraspNet/tool frame mapping
    -> adaptive MoveIt PLAN-only search
    -> execution reserve policy
    -> exact FINAL PRE re-plan
    -> optional simulation execution

Safety
------
- No execution unless --execute-sim is explicitly supplied.
- OLD workspace is used only through its ROS services.
- The frozen hard-coded sim_pick_executor remains unchanged.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import rclpy

from .pick_candidate import candidate_from_robot_target
from .pick_execution_policy import choose_execution_distance
from .pick_geometry import pregrasp_position
from .plan_only_validator import CleanSupervisorPlanOnlyValidator
from .sim_pick_executor import PoseTarget, SimPickExecutor


def _load_json(path: str) -> dict:
    p = Path(path).expanduser().resolve()

    with p.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    if not isinstance(payload, dict):
        raise ValueError("target JSON must contain one object")

    return payload



# DATN_V2_WAIT_PICK_SEQUENCE_V1
def _load_wait_pick_joint_anchor(path: str):
    p = Path(path).expanduser().resolve()

    with p.open(
        "r",
        encoding="utf-8",
    ) as f:
        data = json.load(f)

    # Support both historical layouts:
    #   {"WAIT_PICK": {...}}
    # and current V2 layout:
    #   {"anchors": {"WAIT_PICK": {...}}}
    item = data.get("WAIT_PICK")

    if not isinstance(item, dict):
        anchors = data.get("anchors", {})

        if isinstance(anchors, dict):
            item = anchors.get("WAIT_PICK")

    if not isinstance(item, dict):
        raise ValueError(
            "WAIT_PICK missing from route joint anchors "
            "(checked root and anchors.WAIT_PICK)"
        )

    if str(
        item.get("type", "")
    ).strip().upper() != "JOINT":
        raise ValueError(
            "WAIT_PICK anchor type must be JOINT"
        )

    expected_names = [
        "joint_1",
        "joint_2",
        "joint_3",
        "joint_4",
        "joint_5",
        "joint_6",
    ]

    names = list(
        item.get("joint_names", [])
    )

    if names != expected_names:
        raise ValueError(
            "WAIT_PICK joint_names mismatch: "
            f"{names}"
        )

    values = [
        float(v)
        for v in item.get(
            "values_deg",
            [],
        )
    ]

    if len(values) != 6:
        raise ValueError(
            "WAIT_PICK values_deg must contain 6 values"
        )

    status = str(
        item.get(
            "status",
            "",
        )
    )

    if status != "CAPTURED_AT_VALIDATED_WAIT_PICK":
        raise ValueError(
            "WAIT_PICK anchor is not validated: "
            f"status={status!r}"
        )

    return values, item



def _pose_target(position_m, rpy_deg) -> PoseTarget:
    return PoseTarget(
        xyz_mm=(
            float(position_m[0]) * 1000.0,
            float(position_m[1]) * 1000.0,
            float(position_m[2]) * 1000.0,
        ),
        rpy_deg=(
            float(rpy_deg[0]),
            float(rpy_deg[1]),
            float(rpy_deg[2]),
        ),
    )


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="DATN V2 candidate-driven simulation pick"
    )

    p.add_argument(
        "--target-json",
        required=True,
        help="JSON payload using /robot_v2/target contract",
    )

    p.add_argument(
        "--desired-mm",
        type=float,
        default=100.0,
    )

    p.add_argument(
        "--minimum-mm",
        type=float,
        default=15.0,
    )

    p.add_argument(
        "--reserve-mm",
        type=float,
        default=2.5,
    )

    p.add_argument(
        "--shrink-ratio",
        type=float,
        default=0.75,
    )

    p.add_argument(
        "--speed-percent",
        type=float,
        default=8.0,
    )

    p.add_argument(
        "--route-joint-anchors",
        default=str(
            Path.home()
            / "datn_v2_ws"
            / "config"
            / "route_joint_anchors.json"
        ),
        help=(
            "Validated JOINT anchors used for "
            "fixed robot route positions"
        ),
    )

    p.add_argument(
        "--execute-sim",
        action="store_true",
        help="Explicitly enable Gazebo/MoveIt execution",
    )

    return p


def main(args=None) -> int:
    ns = _parser().parse_args(args)

    payload = _load_json(ns.target_json)
    candidate = candidate_from_robot_target(payload)

    wait_pick_joints_deg, wait_pick_anchor = (
        _load_wait_pick_joint_anchor(
            ns.route_joint_anchors
        )
    )

    print("===== DYNAMIC ROBOT PICK CANDIDATE =====")

    print(
        "WAIT_PICK_JOINT_DEG="
        f"{[round(v, 3) for v in wait_pick_joints_deg]}"
    )

    print(
        "WAIT_PICK_STATUS="
        f"{wait_pick_anchor.get('status')}"
    )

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
        f"width_mm={candidate.gripper_width_m*1000.0:.3f}"
    )
    print(f"score={candidate.grasp_score:.3f}")
    print(f"class={candidate.class_name}")

    validator = None
    executor = None

    rclpy.init()

    try:
        # -------------------------------------------------------------
        # Phase 1: discover MoveIt feasibility boundary.
        # -------------------------------------------------------------
        validator = CleanSupervisorPlanOnlyValidator()
        validator.wait_ready()

        adaptive, probes = validator.adaptive_pregrasp(
            grasp_position_robot_m=(
                candidate.grasp_position_robot_m
            ),
            approach_axis_robot=(
                candidate.approach_axis_robot
            ),
            rpy_deg=candidate.rpy_deg,
            desired_distance_m=(
                float(ns.desired_mm) / 1000.0
            ),
            minimum_distance_m=(
                float(ns.minimum_mm) / 1000.0
            ),
            shrink_ratio=float(ns.shrink_ratio),
            path_mode="MOVEJ_TCP",
            speed_percent=float(ns.speed_percent),
        )

        print()
        print("===== FEASIBILITY =====")

        if adaptive is None:
            print("CANDIDATE=REJECTED")
            print("reason=no feasible PRE")
            print(f"probes={len(probes)}")
            print("EXECUTION=DISABLED")
            return 2

        boundary_m = adaptive.accepted_distance_m

        print(
            f"boundary_mm={boundary_m*1000.0:.3f}"
        )

        # -------------------------------------------------------------
        # Phase 2: move away from the observed feasibility boundary.
        # -------------------------------------------------------------
        decision = choose_execution_distance(
            feasible_boundary_m=boundary_m,
            minimum_distance_m=(
                float(ns.minimum_mm) / 1000.0
            ),
            reserve_m=(
                float(ns.reserve_mm) / 1000.0
            ),
        )

        if decision is None:
            print("CANDIDATE=REJECTED")
            print(
                "reason=full planning reserve unavailable"
            )
            print("EXECUTION=DISABLED")
            return 3

        final_pre_m = pregrasp_position(
            candidate.grasp_position_robot_m,
            candidate.approach_axis_robot,
            decision.execution_distance_m,
        )

        print(
            "execution_distance_mm="
            f"{decision.execution_distance_m*1000.0:.3f}"
        )

        print(
            "final_pre_mm="
            f"[{final_pre_m[0]*1000.0:.3f}, "
            f"{final_pre_m[1]*1000.0:.3f}, "
            f"{final_pre_m[2]*1000.0:.3f}]"
        )

        # -------------------------------------------------------------
        # Phase 3: PLAN exact pose that would actually be executed.
        # -------------------------------------------------------------
        final_probe = validator.probe_pose(
            position_robot_m=final_pre_m,
            rpy_deg=candidate.rpy_deg,
            path_mode="MOVEJ_TCP",
            speed_percent=float(ns.speed_percent),
            owner="DATN_V2_DYNAMIC_PLAN_ONLY",
        )

        print()
        print("===== FINAL PRE PLAN =====")
        print(
            f"success={final_probe.success} "
            f"message={final_probe.message}"
        )

        if not final_probe.success:
            print("CANDIDATE=REJECTED")
            print("reason=final PRE plan failed")
            print("EXECUTION=DISABLED")
            return 4

        # FINAL PRE is MOVEJ/OMPL. Cartesian fraction is checked
        # later, just-in-time, for PRE->GRASP and GRASP->LIFT.

        grasp_target = _pose_target(
            candidate.grasp_position_robot_m,
            candidate.rpy_deg,
        )

        pre_target = _pose_target(
            final_pre_m,
            candidate.rpy_deg,
        )

        print()
        print("===== READY =====")
        print(
            "GRASP="
            f"[{grasp_target.xyz_mm[0]:.3f}, "
            f"{grasp_target.xyz_mm[1]:.3f}, "
            f"{grasp_target.xyz_mm[2]:.3f}, "
            f"{grasp_target.rpy_deg[0]:.3f}, "
            f"{grasp_target.rpy_deg[1]:.3f}, "
            f"{grasp_target.rpy_deg[2]:.3f}]"
        )

        print(
            "PRE="
            f"[{pre_target.xyz_mm[0]:.3f}, "
            f"{pre_target.xyz_mm[1]:.3f}, "
            f"{pre_target.xyz_mm[2]:.3f}, "
            f"{pre_target.rpy_deg[0]:.3f}, "
            f"{pre_target.rpy_deg[1]:.3f}, "
            f"{pre_target.rpy_deg[2]:.3f}]"
        )

        if not ns.execute_sim:
            print("EXECUTION=DISABLED")
            return 0

        # -------------------------------------------------------------
        # From here onward execution was explicitly requested.
        # -------------------------------------------------------------
        print("EXECUTION=ENABLED_FOR_SIMULATION")

        validator.destroy_node()
        validator = None

        executor = SimPickExecutor()
        executor.wait_services()

        # DATN_V2_PICK_SEQUENCE_V1
        # DATN_V2_WAIT_PICK_SEQUENCE_V1
        #
        # 1) CURRENT -> fixed validated WAIT_PICK.
        #    Pure joint-space MOVEJ using captured J1..J6.
        executor.move_joint(
            request_id="V2_PICK_WAIT_001",
            step_name="PICK_CURRENT_TO_WAIT_PICK",
            joints_deg=wait_pick_joints_deg,
            speed_percent=float(ns.speed_percent),
        )

        # 2) WAIT_PICK -> dynamic PRE.
        #    TCP endpoint is solved exactly, then MoveIt plans
        #    the six joints in joint/configuration space.
        executor.move(
            request_id="V2_PICK_PRE_001",
            step_name="PICK_TRANSIT_TO_PRE",
            target=pre_target,
            path_mode="MOVEJ_TCP",
            speed_percent=float(ns.speed_percent),
        )

        # 3) Precision approach: PRE -> GRASP by MOVEL Cartesian path.
        # Planning happens AFTER PRE has actually been reached.
        executor.move(
            request_id="V2_PICK_APPROACH_001",
            step_name="PICK_PRE_TO_GRASP",
            target=grasp_target,
            path_mode="MOVEL",
            speed_percent=min(5.0, float(ns.speed_percent)),
        )

        # 4) Close gripper and attach the simulated object.
        executor.gripper(0.4)

        executor.trigger(
            name="MOVEIT_ATTACH",
            client=executor.moveit_attach_client,
        )

        executor.trigger(
            name="GAZEBO_ATTACH",
            client=executor.gazebo_attach_client,
        )

        # 5) Precision retreat: GRASP -> LIFT/PRE by MOVEL Cartesian path.
        executor.move(
            request_id="V2_PICK_LIFT_001",
            step_name="PICK_GRASP_TO_LIFT",
            target=pre_target,
            path_mode="MOVEL",
            speed_percent=min(5.0, float(ns.speed_percent)),
        )

        # PICK ends here. Keep the object attached for PLACE.
        print()
        print("===== RESULT =====")
        print("DYNAMIC_SIM_PICK=PASS")

        return 0

    except Exception as exc:
        print()
        print("===== RESULT =====")
        print(
            "DYNAMIC_SIM_PICK=FAIL "
            f"{type(exc).__name__}: {exc}"
        )
        return 10

    finally:
        if validator is not None:
            validator.destroy_node()

        if executor is not None:
            executor.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
