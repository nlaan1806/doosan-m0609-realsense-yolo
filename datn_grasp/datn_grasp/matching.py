"""Pure target identity/compatibility helpers for Phase 4."""
from __future__ import annotations
import math
from typing import Any


def target_key(det: dict[str, Any]) -> tuple[Any, ...] | None:
    if not det.get("target_present", True):
        return None
    center = det.get("locked_center")
    if not isinstance(center, (list, tuple)) or len(center) < 2:
        return None
    try:
        return (
            int(det.get("class_id")),
            str(det.get("class_name")),
            int(center[0]),
            int(center[1]),
        )
    except Exception:
        return None


def same_target(a: dict[str, Any], b: dict[str, Any], max_center_shift_px: float) -> bool:
    ka = target_key(a)
    kb = target_key(b)
    if ka is None or kb is None:
        return False
    if ka[0] != kb[0] or ka[1] != kb[1]:
        return False
    return math.hypot(float(ka[2] - kb[2]), float(ka[3] - kb[3])) <= float(max_center_shift_px)


def compatible_vision_grasp(vision: dict, grasp: dict, max_center_shift_px: float) -> bool:
    if not grasp.get("ok") or grasp.get("state") != "VALID":
        return False
    a = dict(vision)
    b = dict(grasp)
    a.setdefault("target_present", True)
    b.setdefault("target_present", True)
    return same_target(a, b, max_center_shift_px)
