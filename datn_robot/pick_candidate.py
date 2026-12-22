"""Validated robot-frame pick candidate for DATN V2.

This module is pure geometry/data validation:
- no ROS client
- no MoveIt client
- no execution
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

from .grasp_tool_mapping import (
    grasp_rotation_to_tool,
    tool_approach_axis,
    validate_rotation,
)
from .pick_geometry import PickGeometryError, Rot3, Vec3


def _vec3(value: Sequence[float], name: str) -> Vec3:
    if len(value) != 3:
        raise PickGeometryError(f"{name} must contain 3 values")

    out = tuple(float(x) for x in value)

    if not all(math.isfinite(x) for x in out):
        raise PickGeometryError(f"{name} must be finite")

    return out  # type: ignore[return-value]


def rotation_matrix_to_rpy_deg(
    rotation_robot_tool: Sequence[Sequence[float]],
) -> Vec3:
    """Convert rotation matrix to ROS-style roll/pitch/yaw degrees.

    Convention:
        R = Rz(yaw) @ Ry(pitch) @ Rx(roll)

    This matches the [roll, pitch, yaw] convention used by the
    existing clean supervisor target interface.
    """
    r = validate_rotation(rotation_robot_tool)

    sy = math.sqrt(
        r[0][0] * r[0][0]
        + r[1][0] * r[1][0]
    )

    singular = sy < 1e-8

    if not singular:
        roll = math.atan2(
            r[2][1],
            r[2][2],
        )
        pitch = math.atan2(
            -r[2][0],
            sy,
        )
        yaw = math.atan2(
            r[1][0],
            r[0][0],
        )
    else:
        # Gimbal-lock representation.
        roll = math.atan2(
            -r[1][2],
            r[1][1],
        )
        pitch = math.atan2(
            -r[2][0],
            sy,
        )
        yaw = 0.0

    return (
        math.degrees(roll),
        math.degrees(pitch),
        math.degrees(yaw),
    )


@dataclass(frozen=True)
class RobotPickCandidate:
    grasp_position_robot_m: Vec3
    rotation_robot_tool: Rot3
    rpy_deg: Vec3
    approach_axis_robot: Vec3
    gripper_width_m: float
    grasp_score: float
    class_id: int | None = None
    class_name: str | None = None
    source_rgb_seq: int | None = None


def candidate_from_robot_target(
    payload: dict[str, Any],
) -> RobotPickCandidate:
    """Build a robot pick candidate from /robot_v2/target JSON."""

    if not isinstance(payload, dict):
        raise PickGeometryError("robot target must be an object")

    if payload.get("ok") is not True:
        raise PickGeometryError("robot target ok != true")

    if payload.get("state") != "VALID":
        raise PickGeometryError(
            f"robot target state={payload.get('state')}"
        )

    position = _vec3(
        payload.get("grasp_position_robot_m"),
        "grasp_position_robot_m",
    )

    grasp_rotation_raw = payload.get(
        "grasp_rotation_robot"
    )

    if grasp_rotation_raw is None:
        raise PickGeometryError(
            "missing grasp_rotation_robot"
        )

    tool_rotation = grasp_rotation_to_tool(
        grasp_rotation_raw
    )

    approach = tool_approach_axis(
        tool_rotation
    )

    rpy_deg = rotation_matrix_to_rpy_deg(
        tool_rotation
    )

    try:
        width = float(payload["gripper_width_m"])
        score = float(payload["grasp_score"])
    except Exception as exc:
        raise PickGeometryError(
            "invalid gripper width / grasp score"
        ) from exc

    if not math.isfinite(width) or width <= 0.0:
        raise PickGeometryError(
            "gripper_width_m must be finite and > 0"
        )

    if not math.isfinite(score):
        raise PickGeometryError(
            "grasp_score must be finite"
        )

    class_id_raw = payload.get("class_id")
    class_id = (
        int(class_id_raw)
        if class_id_raw is not None
        else None
    )

    class_name_raw = payload.get("class_name")
    class_name = (
        str(class_name_raw)
        if class_name_raw is not None
        else None
    )

    seq_raw = payload.get("source_rgb_seq")
    source_rgb_seq = (
        int(seq_raw)
        if seq_raw is not None
        else None
    )

    return RobotPickCandidate(
        grasp_position_robot_m=position,
        rotation_robot_tool=tool_rotation,
        rpy_deg=rpy_deg,
        approach_axis_robot=approach,
        gripper_width_m=width,
        grasp_score=score,
        class_id=class_id,
        class_name=class_name,
        source_rgb_seq=source_rgb_seq,
    )
