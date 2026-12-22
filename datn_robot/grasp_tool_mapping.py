"""Explicit GraspNet grasp-frame -> gripper tool-frame mapping.

Known project convention:
    GraspNet rotation[:, 0] = grasp approach axis.

Current robot planning convention:
    gripper_tcp +Z = approach direction.

Therefore the mapping must explicitly make:

    tool +Z == grasp +X

The remaining tool axes are fixed here to form a right-handed frame:

    tool +X = -grasp +Z
    tool +Y =  grasp +Y
    tool +Z =  grasp +X

This mapping is a SIMULATION/INTEGRATION convention until verified against
the real gripper/GraspNet closing-axis convention.
"""

from __future__ import annotations

import math
from typing import Sequence

from .pick_geometry import (
    PickGeometryError,
    Rot3,
    multiply_rotations,
)


# Columns are tool axes expressed in GraspNet grasp frame.
#
# tool X = -grasp Z
# tool Y =  grasp Y
# tool Z =  grasp X
GRASPNET_TO_TOOL: Rot3 = (
    (0.0, 0.0, 1.0),
    (0.0, 1.0, 0.0),
    (-1.0, 0.0, 0.0),
)


def _rot3(value: Sequence[Sequence[float]]) -> Rot3:
    if len(value) != 3 or any(len(row) != 3 for row in value):
        raise PickGeometryError("rotation must be 3x3")

    out = tuple(
        tuple(float(x) for x in row)
        for row in value
    )

    if not all(
        math.isfinite(x)
        for row in out
        for x in row
    ):
        raise PickGeometryError("rotation must be finite")

    return out  # type: ignore[return-value]


def determinant3(R: Sequence[Sequence[float]]) -> float:
    r = _rot3(R)

    return (
        r[0][0] * (r[1][1]*r[2][2] - r[1][2]*r[2][1])
        - r[0][1] * (r[1][0]*r[2][2] - r[1][2]*r[2][0])
        + r[0][2] * (r[1][0]*r[2][1] - r[1][1]*r[2][0])
    )


def validate_rotation(
    R: Sequence[Sequence[float]],
    *,
    tolerance: float = 1e-4,
) -> Rot3:
    """Validate approximately orthonormal right-handed rotation."""
    r = _rot3(R)

    for i in range(3):
        norm = math.sqrt(
            sum(r[k][i] * r[k][i] for k in range(3))
        )
        if abs(norm - 1.0) > tolerance:
            raise PickGeometryError(
                f"rotation column {i} norm={norm:.6f}"
            )

    for i in range(3):
        for j in range(i + 1, 3):
            dot = sum(
                r[k][i] * r[k][j]
                for k in range(3)
            )
            if abs(dot) > tolerance:
                raise PickGeometryError(
                    f"rotation columns {i},{j} dot={dot:.6f}"
                )

    det = determinant3(r)

    if abs(det - 1.0) > tolerance:
        raise PickGeometryError(
            f"rotation determinant={det:.6f}, expected +1"
        )

    return r


def grasp_rotation_to_tool(
    rotation_robot_grasp: Sequence[Sequence[float]],
) -> Rot3:
    """Convert GraspNet grasp orientation in robot_base to gripper tool pose."""
    grasp = validate_rotation(rotation_robot_grasp)
    mapping = validate_rotation(GRASPNET_TO_TOOL)

    tool = multiply_rotations(
        grasp,
        mapping,
    )

    return validate_rotation(tool)


def tool_approach_axis(
    rotation_robot_tool: Sequence[Sequence[float]],
) -> tuple[float, float, float]:
    """Return gripper_tcp +Z in robot_base."""
    r = validate_rotation(rotation_robot_tool)

    return (
        r[0][2],
        r[1][2],
        r[2][2],
    )
