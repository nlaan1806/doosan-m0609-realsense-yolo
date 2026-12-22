"""Full fake PICK -> class routing -> PLACE -> RELEASE simulation probe.

Sequence
--------
CURRENT
 -> PRE                    FREE_TCP
 -> GRASP                  CARTESIAN_Z
 -> CLOSE
 -> MoveIt ATTACH
 -> Gazebo ATTACH
 -> PRE / LIFT             CARTESIAN_Z
 -> WAIT_PICK              FREE_TCP
 -> WAIT_DROP by class     FREE_TCP
 -> adaptive ABOVE_DROP    FREE_TCP
 -> DROP                   CARTESIAN_Z
 -> pre-plan DROP_UP       CARTESIAN_Z
 -> Gazebo DETACH
 -> OPEN
 -> MoveIt DETACH
 -> execute DROP_UP

Safety
------
- Simulation only.
- Requires BOTH:
      --execute-sim
      --accept-fake-target
- Taught WAIT_PICK / WAIT_DROP / DROP poses are never modified.
- No real-robot backend.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import rclpy
from ament_index_python.packages import get_package_share_directory

from robot_supervisor.srv import MotionPlan

from .place_approach_policy import (
    above_drop_pose,
    build_drop_clearance_candidates,
)
from .place_policy import build_place_route
from .sim_pick_executor import (
    GRASP,
    PRE,
    PoseTarget,
    SimPickExecutor,
)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="DATN V2 full fake PICK-PLACE simulation probe"
    )

    p.add_argument(
        "--class-name",
        required=True,
        choices=("phoi_tron", "phoi_vuong"),
    )

    p.add_argument(
        "--desired-mm",
        type=float,
        default=50.0,
    )

    p.add_argument(
        "--minimum-mm",
        type=float,
        default=25.0,
    )

    p.add_argument(
        "--step-mm",
        type=float,
        default=5.0,
    )

    p.add_argument(
        "--free-plan-attempts",
        type=int,
        default=3,
    )

    p.add_argument(
        "--speed-percent",
        type=float,
        default=8.0,
    )

    p.add_argument(
        "--execute-sim",
        action="store_true",
    )

    p.add_argument(
        "--accept-fake-target",
        action="store_true",
    )

    return p


def _load_config() -> dict:
    share = Path(
        get_package_share_directory("datn_robot")
    )

    path = (
        share
        / "config"
        / "place_waypoints.json"
    )

    if not path.is_file():
        raise RuntimeError(
            f"PLACE config not found: {path}"
        )

    cfg = json.loads(path.read_text())

    if cfg.get("version") != "PLACE_WAYPOINTS_V1":
        raise RuntimeError(
            f"unsupported config version: "
            f"{cfg.get('version')}"
        )

    if "wait_pick" not in cfg.get("poses", {}):
        raise RuntimeError(
            "wait_pick missing from PLACE config"
        )

    return cfg


def _target(values) -> PoseTarget:
    if len(values) != 6:
        raise ValueError(
            "pose must contain exactly 6 values"
        )

    return PoseTarget(
        xyz_mm=(
            float(values[0]),
            float(values[1]),
            float(values[2]),
        ),
        rpy_deg=(
            float(values[3]),
            float(values[4]),
            float(values[5]),
        ),
    )


def _free_move(
    node: SimPickExecutor,
    *,
    request_base: str,
    step_name: str,
    target: PoseTarget,
    speed_percent: float,
    plan_attempts: int,
) -> bool:
    """Retry PLAN only. Execute exactly once after first successful plan."""

    attempts = max(
        1,
        int(plan_attempts),
    )

    for attempt in range(
        1,
        attempts + 1,
    ):
        request_id = (
            f"{request_base}_TRY{attempt}"
        )

        req = MotionPlan.Request()

        req.request_id = request_id
        req.owner = "DATN_V2_SIM_PICK"
        req.step_name = step_name
        req.target_type = "MOVEL"

        req.target_values = [
            target.xyz_mm[0],
            target.xyz_mm[1],
            target.xyz_mm[2],
            target.rpy_deg[0],
            target.rpy_deg[1],
            target.rpy_deg[2],
        ]

        req.path_mode = "FREE_TCP"
        req.speed_percent = float(
            speed_percent
        )
        req.lock_orientation = True

        response = node._call(
            node.plan_client,
            req,
        )

        print(
            f"[FREE PLAN] {request_id} "
            f"success={response.success} "
            f"message={response.message}",
            flush=True,
        )

        if not response.success:
            continue

        # Long FREE_TCP transit motions can legitimately exceed
        # SimPickExecutor.execute()'s frozen 30 s timeout.
        # Use the same MotionExecute request here with a longer
        # simulation-only timeout. Do not modify SimPickExecutor.
        from robot_supervisor.srv import MotionExecute

        exec_req = MotionExecute.Request()
        exec_req.request_id = request_id
        exec_req.owner = "DATN_V2_SIM_PICK"

        exec_response = node._call(
            node.execute_client,
            exec_req,
            timeout_s=90.0,
        )

        print(
            f"[EXECUTE] {request_id} "
            f"success={exec_response.success} "
            f"message={exec_response.message}",
            flush=True,
        )

        if not exec_response.success:
            raise RuntimeError(
                f"EXECUTE failed: {request_id}: "
                f"{exec_response.message}"
            )

        return True

    return False


def main(args=None) -> int:
    ns = _parser().parse_args(args)

    cfg = _load_config()

    route = build_place_route(
        class_name=ns.class_name,
        poses=cfg["poses"],
        approach_offset_mm=float(
            cfg.get(
                "approach_offset_mm",
                50.0,
            )
        ),
    )

    wait_pick = _target(
        cfg["poses"]["wait_pick"]
    )

    wait_drop = _target(
        route.wait_drop_mm_deg
    )

    drop = _target(
        route.drop_mm_deg
    )

    clearances = (
        build_drop_clearance_candidates(
            desired_mm=float(
                ns.desired_mm
            ),
            minimum_mm=float(
                ns.minimum_mm
            ),
            step_mm=float(
                ns.step_mm
            ),
        )
    )

    prefix = (
        "ROUND"
        if ns.class_name == "phoi_tron"
        else "SQUARE"
    )

    print("===== FULL PICK-PLACE SIM PROBE =====")
    print(f"class={ns.class_name}")
    print(
        "clearance_candidates_mm=",
        list(clearances),
    )

    print(
        "sequence="
        "PRE -> GRASP -> CLOSE -> ATTACH -> "
        "LIFT -> WAIT_PICK -> WAIT_DROP -> "
        "ABOVE_DROP -> DROP -> RELEASE -> DROP_UP"
    )

    if (
        not ns.execute_sim
        or not ns.accept_fake_target
    ):
        print()
        print("EXECUTION=DISABLED")
        print(
            "Required gates: "
            "--execute-sim --accept-fake-target"
        )
        print("FULL_PICK_PLACE_SIM=NOT_RUN")
        return 0

    print()
    print("EXECUTION=ENABLED_FOR_SIMULATION")
    print("FAKE_TARGET=ACCEPTED")

    rclpy.init()

    node = SimPickExecutor()

    selected_clearance = None
    retreat_request_id = None

    try:
        node.wait_services()

        # Establish deterministic gripper state.
        node.gripper(0.0)

        # CURRENT -> PRE is a transit motion.
        if not _free_move(
            node,
            request_base=(
                f"V2_FULL_{prefix}_PRE"
            ),
            step_name="FULL_PICK_PRE",
            target=PRE,
            speed_percent=float(
                ns.speed_percent
            ),
            plan_attempts=int(
                ns.free_plan_attempts
            ),
        ):
            raise RuntimeError(
                "cannot reach PRE"
            )

        # PRE -> GRASP: validated Cartesian approach.
        node.move(
            request_id=(
                f"V2_FULL_{prefix}_GRASP"
            ),
            step_name="FULL_PICK_APPROACH",
            target=GRASP,
        )

        node.gripper(0.4)

        node.trigger(
            name="MOVEIT_ATTACH",
            client=node.moveit_attach_client,
        )

        node.trigger(
            name="GAZEBO_ATTACH",
            client=node.gazebo_attach_client,
        )

        # GRASP -> PRE: lift opposite the approach.
        node.move(
            request_id=(
                f"V2_FULL_{prefix}_LIFT"
            ),
            step_name="FULL_PICK_LIFT",
            target=PRE,
        )

        # Return through the taught safe pick-wait pose.
        if not _free_move(
            node,
            request_base=(
                f"V2_FULL_{prefix}_WAIT_PICK"
            ),
            step_name="FULL_WAIT_PICK",
            target=wait_pick,
            speed_percent=float(
                ns.speed_percent
            ),
            plan_attempts=int(
                ns.free_plan_attempts
            ),
        ):
            raise RuntimeError(
                "cannot reach WAIT_PICK"
            )

        # Class-specific taught wait-drop pose.
        if not _free_move(
            node,
            request_base=(
                f"V2_FULL_{prefix}_WAIT_DROP"
            ),
            step_name="FULL_WAIT_DROP",
            target=wait_drop,
            speed_percent=float(
                ns.speed_percent
            ),
            plan_attempts=int(
                ns.free_plan_attempts
            ),
        ):
            raise RuntimeError(
                "cannot reach WAIT_DROP"
            )

        # Try temporary ABOVE_DROP clearances.
        for index, clearance in enumerate(
            clearances,
            start=1,
        ):
            above_values = above_drop_pose(
                route.drop_mm_deg,
                clearance,
            )

            above = _target(
                above_values
            )

            print()
            print(
                f"===== PLACE CANDIDATE "
                f"{index}/{len(clearances)} "
                f"clearance={clearance:.3f} mm ====="
            )

            if not _free_move(
                node,
                request_base=(
                    f"V2_FULL_{prefix}_"
                    f"ABOVE_{index:02d}"
                ),
                step_name="FULL_ABOVE_DROP",
                target=above,
                speed_percent=float(
                    ns.speed_percent
                ),
                plan_attempts=int(
                    ns.free_plan_attempts
                ),
            ):
                print(
                    f"[REJECT] "
                    f"clearance={clearance:.3f} "
                    "reason=ABOVE_FREE_TCP"
                )
                continue

            down_id = (
                f"V2_FULL_{prefix}_"
                f"DOWN_{index:02d}"
            )

            try:
                node.plan(
                    request_id=down_id,
                    step_name="FULL_DROP_DOWN",
                    target=drop,
                )
            except RuntimeError as exc:
                print(
                    f"[REJECT] "
                    f"clearance={clearance:.3f} "
                    f"reason=DROP_DOWN_PLAN "
                    f"detail={exc}"
                )
                continue

            # Robot physically enters DROP while still holding the object.
            node.execute(down_id)

            up_id = (
                f"V2_FULL_{prefix}_"
                f"UP_{index:02d}"
            )

            try:
                # IMPORTANT:
                # Verify the retreat BEFORE release.
                node.plan(
                    request_id=up_id,
                    step_name="FULL_DROP_UP",
                    target=above,
                )
            except RuntimeError as exc:
                print(
                    f"[REJECT] "
                    f"clearance={clearance:.3f} "
                    f"reason=DROP_UP_PLAN "
                    f"detail={exc}"
                )

                # Object is still held. Recover safely and try
                # another clearance.
                recovered = _free_move(
                    node,
                    request_base=(
                        f"V2_FULL_{prefix}_"
                        f"RECOVER_{index:02d}"
                    ),
                    step_name="FULL_PLACE_RECOVER",
                    target=wait_drop,
                    speed_percent=float(
                        ns.speed_percent
                    ),
                    plan_attempts=int(
                        ns.free_plan_attempts
                    ),
                )

                if not recovered:
                    raise RuntimeError(
                        "DROP_UP planning failed and "
                        "WAIT_DROP recovery failed"
                    )

                continue

            selected_clearance = float(
                clearance
            )
            retreat_request_id = up_id

            print(
                f"[PLACE ACCEPT] "
                f"clearance={selected_clearance:.3f} mm"
            )

            break

        if (
            selected_clearance is None
            or retreat_request_id is None
        ):
            raise RuntimeError(
                "no valid PLACE clearance"
            )

        # Retreat has already been fully planned while object
        # is still attached. Now perform the release.
        node.trigger(
            name="GAZEBO_DETACH",
            client=node.gazebo_detach_client,
        )

        node.gripper(0.0)

        node.trigger(
            name="MOVEIT_DETACH",
            client=node.moveit_detach_client,
        )

        # Execute the already validated DROP -> ABOVE retreat.
        node.execute(
            retreat_request_id
        )

        print()
        print("===== RESULT =====")
        print(f"class={ns.class_name}")
        print("PICK=PASS")
        print("GRIPPER_CLOSE=PASS")
        print("MOVEIT_ATTACH=PASS")
        print("GAZEBO_ATTACH=PASS")
        print("LIFT=PASS")
        print("WAIT_PICK=PASS")
        print("WAIT_DROP=PASS")
        print(
            f"SELECTED_CLEARANCE_MM="
            f"{selected_clearance:.3f}"
        )
        print("DROP_DOWN=PASS")
        print("RETREAT_PREPLAN=PASS")
        print("GAZEBO_DETACH=PASS")
        print("GRIPPER_OPEN=PASS")
        print("MOVEIT_DETACH=PASS")
        print("DROP_UP=PASS")
        print("FULL_PICK_PLACE_SIM=PASS")

        return 0

    except Exception as exc:
        print()
        print("===== RESULT =====")
        print(f"class={ns.class_name}")
        print(
            "FULL_PICK_PLACE_SIM=FAIL "
            f"{type(exc).__name__}: {exc}"
        )
        print(
            "Do not automatically retry execution. "
            "Inspect the last successful step."
        )

        return 2

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
