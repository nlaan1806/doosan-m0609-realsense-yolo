"""Adaptive PLACE clearance probe for DATN V2 simulation.

The taught poses are immutable:
- WAIT_DROP stays exactly as taught.
- DROP stays exactly as taught.

Only the temporary ABOVE_DROP clearance is selected.

Candidate clearances:
    desired -> ... -> minimum

A clearance is accepted only when:
    ABOVE -> DROP   CARTESIAN_Z fraction=1.000
    DROP  -> ABOVE  CARTESIAN_Z fraction=1.000

Safety:
- simulation only
- execution requires --execute-sim
- no gripper
- no attach/detach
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
from .sim_pick_executor import PoseTarget, SimPickExecutor


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="DATN V2 adaptive PLACE simulation clearance probe"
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
        "--speed-percent",
        type=float,
        default=8.0,
    )

    p.add_argument(
        "--free-plan-attempts",
        type=int,
        default=3,
    )

    p.add_argument(
        "--execute-sim",
        action="store_true",
        help="REQUIRED to enable Gazebo/MoveIt motion",
    )

    return p


def _load_config() -> dict:
    share = Path(
        get_package_share_directory("datn_robot")
    )

    path = share / "config" / "place_waypoints.json"

    if not path.is_file():
        raise RuntimeError(
            f"PLACE config not found: {path}"
        )

    cfg = json.loads(path.read_text())

    if cfg.get("version") != "PLACE_WAYPOINTS_V1":
        raise RuntimeError(
            f"unsupported PLACE config version: "
            f"{cfg.get('version')}"
        )

    return cfg


def _target(values) -> PoseTarget:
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
    """Finite PLAN retries for FREE_TCP; execute exactly once on success."""

    attempts = max(1, int(plan_attempts))

    for attempt in range(1, attempts + 1):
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
        req.speed_percent = float(speed_percent)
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

        # Do not retry after execution begins.
        node.execute(request_id)
        return True

    return False


def main(args=None) -> int:
    ns = _parser().parse_args(args)

    cfg = _load_config()

    route = build_place_route(
        class_name=ns.class_name,
        poses=cfg["poses"],
        approach_offset_mm=float(
            cfg.get("approach_offset_mm", 50.0)
        ),
    )

    clearances = build_drop_clearance_candidates(
        desired_mm=float(ns.desired_mm),
        minimum_mm=float(ns.minimum_mm),
        step_mm=float(ns.step_mm),
    )

    wait_drop = _target(
        route.wait_drop_mm_deg
    )

    drop = _target(
        route.drop_mm_deg
    )

    prefix = (
        "ROUND"
        if route.class_name == "phoi_tron"
        else "SQUARE"
    )

    print("===== ADAPTIVE PLACE SIM PROBE =====")
    print(f"class={route.class_name}")
    print(f"wait_drop={route.wait_drop_name}")
    print(f"drop={route.drop_name}")
    print(
        "candidate_clearances_mm=",
        list(clearances),
    )
    print(
        "WAIT_DROP=",
        [round(v, 3) for v in route.wait_drop_mm_deg],
    )
    print(
        "DROP=",
        [round(v, 3) for v in route.drop_mm_deg],
    )

    if not ns.execute_sim:
        print()
        print("EXECUTION=DISABLED")
        print("SELECTED_CLEARANCE_MM=NONE")
        print("ADAPTIVE_PLACE_SIM=NOT_RUN")
        return 0

    print()
    print("EXECUTION=ENABLED_FOR_SIMULATION")
    print("GRIPPER=UNCHANGED")
    print("ATTACH_DETACH=DISABLED")

    rclpy.init()
    node = SimPickExecutor()

    selected = None

    try:
        # This probe needs only motion services.
        if not node.plan_client.wait_for_service(
            timeout_sec=8.0
        ):
            raise RuntimeError(
                "plan service unavailable"
            )

        if not node.execute_client.wait_for_service(
            timeout_sec=8.0
        ):
            raise RuntimeError(
                "execute service unavailable"
            )

        # Establish the taught WAIT_DROP as the start state.
        ok = _free_move(
            node,
            request_base=f"V2_ADAPT_{prefix}_WAIT",
            step_name="ADAPTIVE_PLACE_WAIT_DROP",
            target=wait_drop,
            speed_percent=float(ns.speed_percent),
            plan_attempts=int(ns.free_plan_attempts),
        )

        if not ok:
            raise RuntimeError(
                "cannot reach taught WAIT_DROP"
            )

        for index, clearance in enumerate(
            clearances,
            start=1,
        ):
            above_values = above_drop_pose(
                route.drop_mm_deg,
                clearance,
            )

            above = _target(above_values)

            print()
            print(
                f"===== CANDIDATE {index}/{len(clearances)} "
                f"clearance={clearance:.3f} mm ====="
            )

            print(
                "ABOVE_DROP=",
                [round(v, 3) for v in above_values],
            )

            # Reach candidate ABOVE using transit planning.
            reached = _free_move(
                node,
                request_base=(
                    f"V2_ADAPT_{prefix}_"
                    f"ABOVE_{index:02d}"
                ),
                step_name="ADAPTIVE_PLACE_ABOVE",
                target=above,
                speed_percent=float(ns.speed_percent),
                plan_attempts=int(
                    ns.free_plan_attempts
                ),
            )

            if not reached:
                print(
                    f"[REJECT] clearance={clearance:.3f} "
                    "reason=ABOVE_FREE_TCP_UNREACHABLE"
                )
                continue

            down_id = (
                f"V2_ADAPT_{prefix}_"
                f"DOWN_{index:02d}"
            )

            try:
                node.plan(
                    request_id=down_id,
                    step_name="ADAPTIVE_PLACE_DROP_DOWN",
                    target=drop,
                )
            except RuntimeError as exc:
                # DOWN was only planned, never executed.
                # Robot therefore remains at ABOVE_DROP.
                print(
                    f"[REJECT] clearance={clearance:.3f} "
                    f"reason=DROP_DOWN_PLAN "
                    f"detail={exc}"
                )
                continue

            # Full Cartesian DOWN was accepted.
            node.execute(down_id)

            up_id = (
                f"V2_ADAPT_{prefix}_"
                f"UP_{index:02d}"
            )

            try:
                node.plan(
                    request_id=up_id,
                    step_name="ADAPTIVE_PLACE_DROP_UP",
                    target=above,
                )
            except RuntimeError as exc:
                print(
                    f"[REJECT] clearance={clearance:.3f} "
                    f"reason=DROP_UP_PLAN "
                    f"detail={exc}"
                )

                # Robot is now physically at DROP.
                # Recover to the taught WAIT_DROP before trying
                # another candidate.
                recovered = _free_move(
                    node,
                    request_base=(
                        f"V2_ADAPT_{prefix}_"
                        f"RECOVER_{index:02d}"
                    ),
                    step_name="ADAPTIVE_PLACE_RECOVER",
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
                        "DROP_UP failed and recovery "
                        "to WAIT_DROP also failed"
                    )

                continue

            # Full Cartesian UP was also accepted.
            node.execute(up_id)

            selected = float(clearance)

            print(
                f"[ACCEPT] clearance={selected:.3f} mm "
                "DOWN=PASS UP=PASS"
            )

            break

        print()
        print("===== RESULT =====")
        print(f"class={route.class_name}")

        if selected is None:
            print("SELECTED_CLEARANCE_MM=NONE")
            print("ADAPTIVE_PLACE_SIM=FAIL")
            return 2

        print(
            f"SELECTED_CLEARANCE_MM="
            f"{selected:.3f}"
        )
        print("DROP_POSE=UNCHANGED")
        print("WAIT_DROP_POSE=UNCHANGED")
        print("CARTESIAN_DOWN=PASS")
        print("CARTESIAN_UP=PASS")
        print("ADAPTIVE_PLACE_SIM=PASS")

        return 0

    except Exception as exc:
        print()
        print("===== RESULT =====")
        print(f"class={route.class_name}")
        print(
            "ADAPTIVE_PLACE_SIM=FAIL "
            f"{type(exc).__name__}: {exc}"
        )
        return 3

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
