"""Sequential PLACE motion probe for DATN V2 simulation.

Purpose
-------
Validate the actual sequential PLACE trajectory:

    CURRENT
      -> WAIT_DROP       FREE_TCP
      -> ABOVE_DROP      FREE_TCP
      -> DROP            CARTESIAN_Z
      -> ABOVE_DROP      CARTESIAN_Z

Safety
------
- Simulation only.
- Robot motion is impossible unless --execute-sim is supplied.
- NO gripper command.
- NO object attach/detach.
- Does NOT modify the frozen SimPickExecutor.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import rclpy
from ament_index_python.packages import get_package_share_directory

from robot_supervisor.srv import MotionPlan

from .place_policy import build_place_route
from .sim_pick_executor import PoseTarget, SimPickExecutor


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="DATN V2 sequential PLACE simulation probe"
    )

    p.add_argument(
        "--class-name",
        required=True,
        choices=("phoi_tron", "phoi_vuong"),
    )

    p.add_argument(
        "--execute-sim",
        action="store_true",
        help="REQUIRED to enable Gazebo/MoveIt robot motion",
    )

    p.add_argument(
        "--speed-percent",
        type=float,
        default=8.0,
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
    request_id: str,
    step_name: str,
    target: PoseTarget,
    speed_percent: float,
) -> None:
    """PLAN + EXECUTE one FREE_TCP motion."""

    req = MotionPlan.Request()

    req.request_id = request_id

    # Keep owner identical to SimPickExecutor.execute().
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

    # Interface compatibility only.
    # OLD supervisor currently does not enforce this flag.
    req.lock_orientation = True

    response = node._call(
        node.plan_client,
        req,
    )

    print(
        f"[PLAN] {request_id} "
        f"path_mode=FREE_TCP "
        f"success={response.success} "
        f"message={response.message}",
        flush=True,
    )

    if not response.success:
        raise RuntimeError(
            f"PLAN failed: {request_id}: "
            f"{response.message}"
        )

    node.execute(request_id)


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

    wait_drop = _target(
        route.wait_drop_mm_deg
    )

    above_drop = _target(
        route.above_drop_mm_deg
    )

    drop = _target(
        route.drop_mm_deg
    )

    print("===== DATN V2 PLACE SEQUENCE SIM PROBE =====")
    print(f"class={route.class_name}")
    print(f"wait_drop={route.wait_drop_name}")
    print(f"drop={route.drop_name}")

    print(
        "WAIT_DROP =",
        [
            round(x, 3)
            for x in route.wait_drop_mm_deg
        ],
    )

    print(
        "ABOVE_DROP =",
        [
            round(x, 3)
            for x in route.above_drop_mm_deg
        ],
    )

    print(
        "DROP =",
        [
            round(x, 3)
            for x in route.drop_mm_deg
        ],
    )

    print()
    print(
        "sequence="
        "CURRENT -> WAIT_DROP(FREE_TCP) "
        "-> ABOVE_DROP(FREE_TCP) "
        "-> DROP(CARTESIAN_Z) "
        "-> ABOVE_DROP(CARTESIAN_Z)"
    )

    if not ns.execute_sim:
        print()
        print("EXECUTION=DISABLED")
        print("PLACE_SEQUENCE_SIM=NOT_RUN")
        return 0

    print()
    print("EXECUTION=ENABLED_FOR_SIMULATION")
    print("GRIPPER=UNCHANGED")
    print("ATTACH_DETACH=DISABLED")

    rclpy.init()
    node = SimPickExecutor()

    prefix = (
        "ROUND"
        if route.class_name == "phoi_tron"
        else "SQUARE"
    )

    try:
        # This probe needs motion services only.
        # Do NOT require attach/detach services because this test
        # intentionally does not manipulate an object.
        if not node.plan_client.wait_for_service(timeout_sec=8.0):
            raise RuntimeError(
                "required service unavailable: plan"
            )

        if not node.execute_client.wait_for_service(timeout_sec=8.0):
            raise RuntimeError(
                "required service unavailable: execute"
            )

        _free_move(
            node,
            request_id=f"V2_PLACE_{prefix}_WAIT",
            step_name="PLACE_WAIT_DROP",
            target=wait_drop,
            speed_percent=float(ns.speed_percent),
        )

        _free_move(
            node,
            request_id=f"V2_PLACE_{prefix}_ABOVE",
            step_name="PLACE_ABOVE_DROP",
            target=above_drop,
            speed_percent=float(ns.speed_percent),
        )

        # SimPickExecutor.plan()/move() is intentionally reused here:
        # it enforces CARTESIAN_Z and rejects fraction < 1.000.
        node.move(
            request_id=f"V2_PLACE_{prefix}_DOWN",
            step_name="PLACE_DROP_DOWN",
            target=drop,
        )

        node.move(
            request_id=f"V2_PLACE_{prefix}_UP",
            step_name="PLACE_DROP_UP",
            target=above_drop,
        )

        print()
        print("===== RESULT =====")
        print(f"class={route.class_name}")
        print("WAIT_DROP=PASS")
        print("ABOVE_DROP=PASS")
        print("DROP_DOWN=PASS")
        print("DROP_UP=PASS")
        print("GRIPPER=UNCHANGED")
        print("PLACE_SEQUENCE_SIM=PASS")

        return 0

    except Exception as exc:
        print()
        print("===== RESULT =====")
        print(f"class={route.class_name}")
        print(
            f"PLACE_SEQUENCE_SIM=FAIL "
            f"{type(exc).__name__}: {exc}"
        )
        print(
            "Robot may remain at the last successfully "
            "executed simulation pose."
        )

        return 2

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
