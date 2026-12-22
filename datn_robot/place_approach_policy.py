"""Adaptive PLACE approach-distance policy.

Pure Python:
- no ROS
- no MoveIt
- no execution

The taught WAIT_DROP and DROP poses are never modified.

This module only generates candidate vertical clearances above DROP.
Candidates are tried from larger clearance to smaller clearance.

Unlike adaptive PRE-GRASP, this policy does NOT assume monotonic
MoveIt feasibility. It simply provides an explicit ordered candidate set.
"""

from __future__ import annotations

import math


class PlaceApproachPolicyError(ValueError):
    pass


def build_drop_clearance_candidates(
    *,
    desired_mm: float = 50.0,
    minimum_mm: float = 25.0,
    step_mm: float = 5.0,
) -> tuple[float, ...]:
    desired = float(desired_mm)
    minimum = float(minimum_mm)
    step = float(step_mm)

    if not all(math.isfinite(x) for x in (desired, minimum, step)):
        raise PlaceApproachPolicyError(
            "clearance parameters must be finite"
        )

    if desired <= 0:
        raise PlaceApproachPolicyError(
            "desired_mm must be positive"
        )

    if minimum <= 0:
        raise PlaceApproachPolicyError(
            "minimum_mm must be positive"
        )

    if step <= 0:
        raise PlaceApproachPolicyError(
            "step_mm must be positive"
        )

    if minimum > desired:
        raise PlaceApproachPolicyError(
            "minimum_mm cannot exceed desired_mm"
        )

    values = []
    current = desired

    while current >= minimum - 1e-9:
        values.append(round(current, 9))
        current -= step

    if abs(values[-1] - minimum) > 1e-9:
        values.append(minimum)

    # Preserve order while protecting against floating duplicates.
    out = []
    seen = set()

    for value in values:
        key = round(value, 9)

        if key in seen:
            continue

        seen.add(key)
        out.append(float(value))

    return tuple(out)


def above_drop_pose(
    drop_mm_deg,
    clearance_mm: float,
) -> tuple[float, ...]:
    if not isinstance(drop_mm_deg, (list, tuple)):
        raise PlaceApproachPolicyError(
            "drop pose must be list/tuple"
        )

    if len(drop_mm_deg) != 6:
        raise PlaceApproachPolicyError(
            "drop pose must contain exactly 6 values"
        )

    pose = tuple(float(v) for v in drop_mm_deg)

    if not all(math.isfinite(v) for v in pose):
        raise PlaceApproachPolicyError(
            "drop pose contains NaN/Inf"
        )

    clearance = float(clearance_mm)

    if not math.isfinite(clearance) or clearance <= 0:
        raise PlaceApproachPolicyError(
            "clearance_mm must be positive"
        )

    return (
        pose[0],
        pose[1],
        pose[2] + clearance,
        pose[3],
        pose[4],
        pose[5],
    )
