"""Pure geometry for DATN V2 pick planning.

No ROS, no MoveIt and no hardware control in this module.

Conventions
-----------
- Positions are metres in robot_base.
- ``R_robot_tool`` has tool-frame axes as columns expressed in robot_base.
- Tool +Z is the approach direction used by the current fake-pick proof.
- PRE is computed opposite the approach direction:

      p_pre = p_grasp - distance * approach

GraspNet currently uses rotation[:, 0] as its approach axis.  Do NOT directly
treat that as tool +Z.  A fixed GraspNet-frame -> gripper-tool-frame rotation
must be supplied by the integration layer.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Iterable, Sequence


class PickGeometryError(ValueError):
    """Invalid pick geometry or planner configuration."""


Vec3 = tuple[float, float, float]
Rot3 = tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]


def _vec3(value: Sequence[float], name: str) -> Vec3:
    if len(value) != 3:
        raise PickGeometryError(f"{name} must contain 3 values")

    out = tuple(float(x) for x in value)

    if not all(math.isfinite(x) for x in out):
        raise PickGeometryError(f"{name} must be finite")

    return out  # type: ignore[return-value]


def _rot3(value: Sequence[Sequence[float]], name: str) -> Rot3:
    if len(value) != 3 or any(len(row) != 3 for row in value):
        raise PickGeometryError(f"{name} must be 3x3")

    out = tuple(
        tuple(float(x) for x in row)
        for row in value
    )

    if not all(
        math.isfinite(x)
        for row in out
        for x in row
    ):
        raise PickGeometryError(f"{name} must be finite")

    return out  # type: ignore[return-value]


def normalize_vector(value: Sequence[float]) -> Vec3:
    x, y, z = _vec3(value, "vector")
    norm = math.sqrt(x*x + y*y + z*z)

    if norm <= 1e-12:
        raise PickGeometryError("vector norm is zero")

    return (x / norm, y / norm, z / norm)


def multiply_rotations(
    left: Sequence[Sequence[float]],
    right: Sequence[Sequence[float]],
) -> Rot3:
    """Return left @ right for two 3x3 rotation matrices."""
    a = _rot3(left, "left rotation")
    b = _rot3(right, "right rotation")

    return tuple(
        tuple(
            sum(a[i][k] * b[k][j] for k in range(3))
            for j in range(3)
        )
        for i in range(3)
    )  # type: ignore[return-value]


def tool_rotation_from_grasp_rotation(
    rotation_robot_grasp: Sequence[Sequence[float]],
    rotation_grasp_tool: Sequence[Sequence[float]],
) -> Rot3:
    """Convert grasp-frame orientation to gripper tool-frame orientation.

    ``rotation_grasp_tool`` is the FIXED frame mapping that must later be
    established explicitly for GraspNet -> gripper_tcp.
    """
    return multiply_rotations(
        rotation_robot_grasp,
        rotation_grasp_tool,
    )


def approach_axis_from_tool_rotation(
    rotation_robot_tool: Sequence[Sequence[float]],
) -> Vec3:
    """Tool +Z expressed in robot_base."""
    r = _rot3(rotation_robot_tool, "rotation_robot_tool")
    return normalize_vector((r[0][2], r[1][2], r[2][2]))


def pregrasp_position(
    grasp_position_robot_m: Sequence[float],
    approach_axis_robot: Sequence[float],
    distance_m: float,
) -> Vec3:
    """Compute PRE position opposite the approach direction."""
    p = _vec3(grasp_position_robot_m, "grasp_position_robot_m")
    a = normalize_vector(approach_axis_robot)
    distance = float(distance_m)

    if not math.isfinite(distance) or distance <= 0.0:
        raise PickGeometryError("distance_m must be finite and > 0")

    return (
        p[0] - distance * a[0],
        p[1] - distance * a[1],
        p[2] - distance * a[2],
    )


def distance_schedule(
    desired_distance_m: float,
    minimum_distance_m: float,
    shrink_ratio: float = 0.75,
) -> tuple[float, ...]:
    """Generate a compact descending adaptive-distance schedule.

    Example:
        100 mm -> 75 -> 56 -> 42 -> 32 -> 24 -> 18 -> 15 mm

    This avoids sending dozens of nearly-identical MoveIt requests.
    """
    desired = float(desired_distance_m)
    minimum = float(minimum_distance_m)
    ratio = float(shrink_ratio)

    if not math.isfinite(desired) or desired <= 0.0:
        raise PickGeometryError("desired_distance_m must be > 0")

    if not math.isfinite(minimum) or minimum <= 0.0:
        raise PickGeometryError("minimum_distance_m must be > 0")

    if minimum > desired:
        raise PickGeometryError(
            "minimum_distance_m cannot exceed desired_distance_m"
        )

    if not math.isfinite(ratio) or not (0.0 < ratio < 1.0):
        raise PickGeometryError("shrink_ratio must be between 0 and 1")

    values: list[float] = []
    d = desired

    while d > minimum:
        values.append(d)

        next_d = d * ratio
        if next_d <= minimum:
            break

        # Numerical guard.
        if d - next_d <= 1e-9:
            break

        d = next_d

    if not values or abs(values[-1] - minimum) > 1e-9:
        values.append(minimum)

    return tuple(values)


@dataclass(frozen=True)
class PregraspAttempt:
    distance_m: float
    position_robot_m: Vec3
    feasible: bool


@dataclass(frozen=True)
class AdaptivePregraspResult:
    accepted_distance_m: float
    pregrasp_position_robot_m: Vec3
    attempts: tuple[PregraspAttempt, ...]


def select_adaptive_pregrasp(
    *,
    grasp_position_robot_m: Sequence[float],
    approach_axis_robot: Sequence[float],
    validator: Callable[[Vec3], bool],
    desired_distance_m: float,
    minimum_distance_m: float,
    shrink_ratio: float = 0.75,
) -> AdaptivePregraspResult | None:
    """Try progressively shorter PRE distances.

    ``validator`` will later be backed by MoveIt PLAN-only validation.
    No execution belongs in this function.
    """
    attempts: list[PregraspAttempt] = []

    for distance in distance_schedule(
        desired_distance_m,
        minimum_distance_m,
        shrink_ratio,
    ):
        pre = pregrasp_position(
            grasp_position_robot_m,
            approach_axis_robot,
            distance,
        )

        feasible = bool(validator(pre))

        attempts.append(
            PregraspAttempt(
                distance_m=distance,
                position_robot_m=pre,
                feasible=feasible,
            )
        )

        if feasible:
            return AdaptivePregraspResult(
                accepted_distance_m=distance,
                pregrasp_position_robot_m=pre,
                attempts=tuple(attempts),
            )

    return None
