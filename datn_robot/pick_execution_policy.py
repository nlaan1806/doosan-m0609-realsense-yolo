"""Execution policy after PLAN-only adaptive pregrasp search.

This module does not control ROS or the robot.

The first feasible distance found by MoveIt is treated as a feasibility
boundary, not automatically as the distance to execute.  Execution uses
a configurable reserve toward the grasp pose.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from .pick_geometry import PickGeometryError


@dataclass(frozen=True)
class ExecutionDistanceDecision:
    feasible_boundary_m: float
    execution_distance_m: float
    minimum_distance_m: float
    requested_reserve_m: float
    actual_reserve_m: float


def choose_execution_distance(
    *,
    feasible_boundary_m: float,
    minimum_distance_m: float,
    reserve_m: float,
) -> ExecutionDistanceDecision | None:
    boundary = float(feasible_boundary_m)
    minimum = float(minimum_distance_m)
    reserve = float(reserve_m)

    if not math.isfinite(boundary) or boundary <= 0.0:
        raise PickGeometryError(
            "feasible_boundary_m must be finite and > 0"
        )

    if not math.isfinite(minimum) or minimum <= 0.0:
        raise PickGeometryError(
            "minimum_distance_m must be finite and > 0"
        )

    if boundary < minimum:
        raise PickGeometryError(
            "feasible boundary is below minimum distance"
        )

    if not math.isfinite(reserve) or reserve < 0.0:
        raise PickGeometryError(
            "reserve_m must be finite and >= 0"
        )

    # Require the full requested reserve.  If MoveIt only succeeds almost
    # exactly at the minimum distance, do not automatically execute.
    if boundary < minimum + reserve:
        return None

    execution = boundary - reserve

    return ExecutionDistanceDecision(
        feasible_boundary_m=boundary,
        execution_distance_m=execution,
        minimum_distance_m=minimum,
        requested_reserve_m=reserve,
        actual_reserve_m=boundary - execution,
    )
