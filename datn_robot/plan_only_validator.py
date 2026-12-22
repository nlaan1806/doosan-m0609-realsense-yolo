"""PLAN-only adapter from DATN V2 pick geometry to clean_motion_supervisor.

Safety rule:
- This module creates ONLY /clean_supervisor/plan_motion client.
- It has NO execute client.
- Positions inside DATN V2 use metres.
- MotionPlan target XYZ uses millimetres.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from typing import Sequence

import rclpy
from rclpy.node import Node

from robot_supervisor.srv import MotionPlan

from .pick_geometry import (
    AdaptivePregraspResult,
    Vec3,
    select_adaptive_pregrasp,
)


@dataclass(frozen=True)
class PlanProbe:
    request_id: str
    position_robot_m: Vec3
    success: bool
    message: str


class CleanSupervisorPlanOnlyValidator(Node):
    """Read/PLAN-only bridge. Never executes a trajectory."""

    def __init__(
        self,
        *,
        service_name: str = "/clean_supervisor/plan_motion",
        wait_timeout_s: float = 60.0,  # DATN_V2_PLAN_TIMEOUT_60S_V2
    ) -> None:
        super().__init__("datn_v2_plan_only_validator")

        self._service_name = str(service_name)
        self._wait_timeout_s = float(wait_timeout_s)
        self._seq = 0
        self._client = self.create_client(
            MotionPlan,
            self._service_name,
        )

    def wait_ready(self) -> None:
        if not self._client.wait_for_service(
            timeout_sec=self._wait_timeout_s
        ):
            raise RuntimeError(
                f"service unavailable: {self._service_name}"
            )

    @staticmethod
    def _finite3(
        values: Sequence[float],
        name: str,
    ) -> tuple[float, float, float]:
        if len(values) != 3:
            raise ValueError(f"{name} must contain 3 values")

        out = tuple(float(x) for x in values)

        if not all(math.isfinite(x) for x in out):
            raise ValueError(f"{name} must be finite")

        return out  # type: ignore[return-value]

    def probe_pose(
        self,
        *,
        position_robot_m: Sequence[float],
        rpy_deg: Sequence[float],
        path_mode: str = "CARTESIAN_Z",
        speed_percent: float = 8.0,
        owner: str = "DATN_V2_PLAN_ONLY",
    ) -> PlanProbe:
        p = self._finite3(
            position_robot_m,
            "position_robot_m",
        )
        rpy = self._finite3(
            rpy_deg,
            "rpy_deg",
        )

        self._seq += 1
        request_id = (
            f"V2_PLAN_ONLY_{self._seq:03d}"
        )

        req = MotionPlan.Request()
        req.request_id = request_id
        req.owner = str(owner)
        req.step_name = "ADAPTIVE_PREGRASP_PROBE"
        requested_mode = str(path_mode).strip().upper()

        if requested_mode in (
                "FREE",
                "FREE_TCP",
                "MOVEJ_TCP",
                "TCP_POSE"):
            req.target_type = "MOVEJ"
            wire_mode = "MOVEJ_TCP"

        elif requested_mode in (
                "MOVEL",
                "CARTESIAN",
                "CARTESIAN_Z",
                "CARTESIAN_XY"):
            req.target_type = "MOVEL"
            wire_mode = "MOVEL"

        else:
            raise ValueError(
                f"unsupported path_mode: {path_mode!r}"
            )

        req.target_values = [
            p[0] * 1000.0,
            p[1] * 1000.0,
            p[2] * 1000.0,
            rpy[0],
            rpy[1],
            rpy[2],
        ]

        req.path_mode = wire_mode
        req.speed_percent = float(speed_percent)

        # Present in the OLD interface, but OLD clean_motion_supervisor
        # currently does not enforce this flag.
        req.lock_orientation = True

        future = self._client.call_async(req)

        rclpy.spin_until_future_complete(
            self,
            future,
            timeout_sec=self._wait_timeout_s,
        )

        if not future.done():
            return PlanProbe(
                request_id=request_id,
                position_robot_m=p,
                success=False,
                message="PLAN service timeout",
            )

        exc = future.exception()
        if exc is not None:
            return PlanProbe(
                request_id=request_id,
                position_robot_m=p,
                success=False,
                message=f"{type(exc).__name__}: {exc}",
            )

        response = future.result()

        return PlanProbe(
            request_id=request_id,
            position_robot_m=p,
            success=bool(response.success),
            message=str(response.message),
        )

    def adaptive_pregrasp(
        self,
        *,
        grasp_position_robot_m: Sequence[float],
        approach_axis_robot: Sequence[float],
        rpy_deg: Sequence[float],
        desired_distance_m: float,
        minimum_distance_m: float,
        shrink_ratio: float = 0.75,
        path_mode: str = "CARTESIAN_Z",
        speed_percent: float = 8.0,
    ) -> tuple[
        AdaptivePregraspResult | None,
        tuple[PlanProbe, ...],
    ]:
        probes: list[PlanProbe] = []

        def validator(pre: Vec3) -> bool:
            probe = self.probe_pose(
                position_robot_m=pre,
                rpy_deg=rpy_deg,
                path_mode=path_mode,
                speed_percent=speed_percent,
            )
            probes.append(probe)

            print(
                f"[PLAN-ONLY] {probe.request_id} "
                f"xyz_mm=("
                f"{pre[0]*1000:.2f}, "
                f"{pre[1]*1000:.2f}, "
                f"{pre[2]*1000:.2f}) "
                f"success={probe.success} "
                f"message={probe.message}",
                flush=True,
            )

            return probe.success

        result = select_adaptive_pregrasp(
            grasp_position_robot_m=grasp_position_robot_m,
            approach_axis_robot=approach_axis_robot,
            validator=validator,
            desired_distance_m=desired_distance_m,
            minimum_distance_m=minimum_distance_m,
            shrink_ratio=shrink_ratio,
        )

        return result, tuple(probes)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="DATN V2 adaptive PRE-GRASP PLAN-only verifier"
    )

    p.add_argument(
        "--grasp-mm",
        nargs=3,
        type=float,
        default=(400.0, 0.0, 350.0),
    )
    p.add_argument(
        "--approach",
        nargs=3,
        type=float,
        default=(-0.5, 0.0, -0.8660254037844386),
    )
    p.add_argument(
        "--rpy-deg",
        nargs=3,
        type=float,
        default=(180.0, 30.0, 0.0),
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
        "--shrink-ratio",
        type=float,
        default=0.75,
    )
    p.add_argument(
        "--path-mode",
        default="CARTESIAN_Z",
    )
    p.add_argument(
        "--speed-percent",
        type=float,
        default=8.0,
    )

    return p


def main(args=None) -> int:
    ns = _parser().parse_args(args)

    grasp_m = tuple(
        float(x) / 1000.0
        for x in ns.grasp_mm
    )

    rclpy.init()

    node = CleanSupervisorPlanOnlyValidator()

    try:
        node.wait_ready()

        result, probes = node.adaptive_pregrasp(
            grasp_position_robot_m=grasp_m,
            approach_axis_robot=ns.approach,
            rpy_deg=ns.rpy_deg,
            desired_distance_m=float(ns.desired_mm) / 1000.0,
            minimum_distance_m=float(ns.minimum_mm) / 1000.0,
            shrink_ratio=float(ns.shrink_ratio),
            path_mode=ns.path_mode,
            speed_percent=ns.speed_percent,
        )

        print()
        print("===== RESULT =====")

        if result is None:
            print("REJECTED: no feasible PRE-GRASP")
            print(f"probes={len(probes)}")
            return 2

        p = result.pregrasp_position_robot_m

        print(
            "ACCEPTED "
            f"distance_mm={result.accepted_distance_m*1000.0:.3f}"
        )
        print(
            "pregrasp_mm="
            f"[{p[0]*1000.0:.3f}, "
            f"{p[1]*1000.0:.3f}, "
            f"{p[2]*1000.0:.3f}]"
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
