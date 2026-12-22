"""Shared data models/rate meter for DATN Vision V2."""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from typing import Any
import time

MM = 1000.0

def now_s() -> float:
    return time.monotonic()

@dataclass
class DetectionV2:
    class_id: int
    class_name: str
    confidence: float
    center_pixel: tuple[int, int]
    bbox_xyxy: list[float]
    mask_polygon: list[list[int]] | None = None


@dataclass
class SoftwareFilterResult:
    accepted: bool
    output_m: float
    candidate_m: float
    gate_mm: float
    state: str
    reason: str


@dataclass
class RobustRoiResult:
    z_m: float
    mad_mm: float
    valid_count: int
    core_count: int
    radius_px: int
    bounds_xyxy: list[int]


@dataclass
class RobustZSnapshot:
    depth_seq: int
    last_processed_depth_seq: int
    depth_stamp_s: float
    locked_center: list[int] | None
    target_identity: int | None
    roi_mode: str
    roi_radius_px: int | None
    roi_bounds_xyxy: list[int] | None
    valid_point_count: int
    spatial_mad_mm: float | None
    z_robust: float | None
    z_final: float | None
    depth_valid: bool
    depth_state: str
    rejection_reason: str | None
    robust_fps: float | None
    reset_count: int
    last_reset_reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "depth_seq": self.depth_seq,
            "last_processed_depth_seq": self.last_processed_depth_seq,
            "depth_stamp_s": self.depth_stamp_s,
            "locked_center": self.locked_center,
            "target_identity": self.target_identity,
            "roi_mode": self.roi_mode,
            "roi_radius_px": self.roi_radius_px,
            "roi_bounds_xyxy": self.roi_bounds_xyxy,
            "valid_point_count": self.valid_point_count,
            "spatial_mad_mm": self.spatial_mad_mm,
            "z_robust": self.z_robust,
            "z_final": self.z_final,
            "depth_valid": self.depth_valid,
            "depth_state": self.depth_state,
            "rejection_reason": self.rejection_reason,
            "robust_fps": self.robust_fps,
            "reset_count": self.reset_count,
            "last_reset_reason": self.last_reset_reason,
        }

class RateMeter:
    def __init__(self, window: int = 40) -> None:
        self.times: deque[float] = deque(maxlen=max(2, int(window)))

    def tick(self, t: float | None = None) -> float | None:
        self.times.append(now_s() if t is None else float(t))
        return self.fps()

    def fps(self) -> float | None:
        if len(self.times) < 2:
            return None
        dt = self.times[-1] - self.times[0]
        if dt <= 1e-9:
            return None
        return (len(self.times) - 1) / dt
