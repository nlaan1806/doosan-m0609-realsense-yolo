"""Pure place-routing policy for DATN V2.

No ROS.
No MoveIt.
No robot execution.

The taught drop poses come from the previous operator-teached workflow.
This module only converts:

    class_name -> WAIT_DROP -> ABOVE_DROP -> DROP

ABOVE_DROP is derived from DROP by a configurable +Z clearance.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence


class PlacePolicyError(ValueError):
    pass


@dataclass(frozen=True)
class PlaceRoute:
    class_name: str
    wait_drop_mm_deg: tuple[float, ...]
    above_drop_mm_deg: tuple[float, ...]
    drop_mm_deg: tuple[float, ...]
    drop_name: str
    wait_drop_name: str


def _finite6(
    values: Sequence[float],
    label: str,
) -> tuple[float, ...]:
    if not isinstance(values, (list, tuple)) or len(values) != 6:
        raise PlacePolicyError(
            f"{label} must contain exactly 6 values"
        )

    out = tuple(float(v) for v in values)

    if not all(math.isfinite(v) for v in out):
        raise PlacePolicyError(
            f"{label} contains NaN/Inf"
        )

    return out


def wrap_deg(value: float) -> float:
    return (float(value) + 180.0) % 360.0 - 180.0


def nearest_equivalent_yaw(
    target_deg: float,
    reference_deg: float,
    symmetry_deg: float,
) -> float:
    if not math.isfinite(float(symmetry_deg)) or symmetry_deg <= 0:
        raise PlacePolicyError(
            "symmetry_deg must be positive"
        )

    turns = max(
        1,
        int(round(360.0 / float(symmetry_deg))),
    )

    candidates = []

    for k in range(turns):
        candidate = wrap_deg(
            float(target_deg) + k * float(symmetry_deg)
        )

        error = abs(
            wrap_deg(candidate - float(reference_deg))
        )

        candidates.append(
            (error, candidate)
        )

    return min(candidates, key=lambda item: item[0])[1]


def build_place_route(
    *,
    class_name: str,
    poses: Mapping[str, Sequence[float]],
    approach_offset_mm: float = 50.0,
    reference_yaw_deg: float | None = None,
) -> PlaceRoute:
    cls = str(class_name)

    if cls == "phoi_tron":
        wait_name = "wait_drop_round"
        drop_name = "drop_1"
        symmetry_deg = None

    elif cls == "phoi_vuong":
        wait_name = "wait_drop_square"
        drop_name = "drop_2"
        symmetry_deg = 90.0

    else:
        raise PlacePolicyError(
            f"unsupported class: {cls}"
        )

    if wait_name not in poses:
        raise PlacePolicyError(
            f"missing pose: {wait_name}"
        )

    if drop_name not in poses:
        raise PlacePolicyError(
            f"missing pose: {drop_name}"
        )

    wait_drop = list(
        _finite6(
            poses[wait_name],
            wait_name,
        )
    )

    drop = list(
        _finite6(
            poses[drop_name],
            drop_name,
        )
    )

    clearance = float(approach_offset_mm)

    if not math.isfinite(clearance) or clearance <= 0:
        raise PlacePolicyError(
            "approach_offset_mm must be positive"
        )

    # Preserve the old square-workpiece policy:
    # choose the equivalent 90-deg yaw closest to the current tool yaw.
    if (
        symmetry_deg is not None
        and reference_yaw_deg is not None
    ):
        drop[5] = nearest_equivalent_yaw(
            drop[5],
            float(reference_yaw_deg),
            symmetry_deg,
        )

    above_drop = list(drop)
    above_drop[2] += clearance

    return PlaceRoute(
        class_name=cls,
        wait_drop_mm_deg=tuple(wait_drop),
        above_drop_mm_deg=tuple(above_drop),
        drop_mm_deg=tuple(drop),
        drop_name=drop_name,
        wait_drop_name=wait_name,
    )
