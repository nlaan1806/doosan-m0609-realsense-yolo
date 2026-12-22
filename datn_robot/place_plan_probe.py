"""PLAN-only reachability probe for DATN V2 PLACE targets.

Safety:
- NO execute client.
- NO gripper command.
- NO attach/detach.
- Reuses CleanSupervisorPlanOnlyValidator.
- This checks target reachability from the CURRENT robot state.
- It does NOT prove the sequential Cartesian ABOVE_DROP -> DROP segment.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import rclpy
from ament_index_python.packages import get_package_share_directory

from .place_policy import build_place_route
from .plan_only_validator import CleanSupervisorPlanOnlyValidator


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="DATN V2 PLACE target PLAN-only reachability probe"
    )
    p.add_argument(
        "--class-name",
        choices=("all", "phoi_tron", "phoi_vuong"),
        default="all",
    )
    p.add_argument(
        "--speed-percent",
        type=float,
        default=8.0,
    )
    p.add_argument(
        "--config",
        default=None,
        help="Optional place_waypoints.json path",
    )
    return p


def _load_config(path_arg: str | None) -> tuple[Path, dict]:
    if path_arg:
        path = Path(path_arg).expanduser().resolve()
    else:
        share = Path(get_package_share_directory("datn_robot"))
        path = share / "config" / "place_waypoints.json"

    if not path.is_file():
        raise RuntimeError(f"PLACE config not found: {path}")

    data = json.loads(path.read_text())

    if data.get("version") != "PLACE_WAYPOINTS_V1":
        raise RuntimeError(
            f"unsupported PLACE config version: {data.get('version')}"
        )

    poses = data.get("poses")
    if not isinstance(poses, dict):
        raise RuntimeError("PLACE config poses must be an object")

    return path, data


def main(args=None) -> int:
    ns = _parser().parse_args(args)

    config_path, cfg = _load_config(ns.config)

    classes = (
        ("phoi_tron", "phoi_vuong")
        if ns.class_name == "all"
        else (ns.class_name,)
    )

    print("===== PLACE PLAN-ONLY REACHABILITY =====")
    print(f"config={config_path}")
    print(f"classes={','.join(classes)}")
    print(f"speed_percent={ns.speed_percent:.1f}")
    print("EXECUTION=DISABLED")
    print()

    rclpy.init()
    node = CleanSupervisorPlanOnlyValidator()

    total = 0
    passed = 0

    try:
        node.wait_ready()

        for class_name in classes:
            route = build_place_route(
                class_name=class_name,
                poses=cfg["poses"],
                approach_offset_mm=float(
                    cfg.get("approach_offset_mm", 50.0)
                ),
            )

            targets = (
                (
                    route.wait_drop_name.upper(),
                    route.wait_drop_mm_deg,
                ),
                (
                    f"ABOVE_{route.drop_name.upper()}",
                    route.above_drop_mm_deg,
                ),
                (
                    route.drop_name.upper(),
                    route.drop_mm_deg,
                ),
            )

            print(f"===== {class_name} =====")

            for label, pose in targets:
                total += 1

                probe = node.probe_pose(
                    position_robot_m=(
                        pose[0] / 1000.0,
                        pose[1] / 1000.0,
                        pose[2] / 1000.0,
                    ),
                    rpy_deg=pose[3:6],

                    # Reachability preflight only.
                    # Intended DROP Cartesian segment is tested later
                    # from the actual ABOVE_DROP state.
                    path_mode="FREE_TCP",

                    speed_percent=float(ns.speed_percent),
                    owner="DATN_V2_PLACE_PLAN_ONLY",
                )

                state = "PASS" if probe.success else "FAIL"

                if probe.success:
                    passed += 1

                print(
                    f"[{state}] {label} "
                    f"pose=["
                    f"{pose[0]:.3f}, "
                    f"{pose[1]:.3f}, "
                    f"{pose[2]:.3f}, "
                    f"{pose[3]:.3f}, "
                    f"{pose[4]:.3f}, "
                    f"{pose[5]:.3f}] "
                    f"message={probe.message}",
                    flush=True,
                )

            print()

        print("===== RESULT =====")
        print(f"targets_passed={passed}/{total}")
        print("EXECUTION=DISABLED")
        print("SEQUENTIAL_CARTESIAN=NOT_TESTED")

        if passed != total:
            print("PLACE_TARGET_REACHABILITY=FAIL")
            return 2

        print("PLACE_TARGET_REACHABILITY=PASS")
        return 0

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
