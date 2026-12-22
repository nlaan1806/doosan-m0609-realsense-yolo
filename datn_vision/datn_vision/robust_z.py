"""Phase 2 Robust Z migrated from validated Vision Runtime V2.

No thresholds have been retuned during migration.
"""
from __future__ import annotations
import math
from collections import deque
import numpy as np
from .models import (
    MM, SoftwareFilterResult, RobustRoiResult, RobustZSnapshot, RateMeter
)

class UltraStableTemporalFilter:
    def __init__(
        self,
        *,
        hampel_window: int = 15,
        median_window: int = 11,
        min_gate_mm: float = 1.5,
        max_gate_mm: float = 12.0,
        hampel_sigma: float = 3.0,
        jump_mm: float = 20.0,
        jump_cluster_mm: float = 3.0,
        jump_frames: int = 3,
    ) -> None:
        self.hampel_window = int(hampel_window)
        self.median_window = int(median_window)
        self.min_gate_m = float(min_gate_mm) / MM
        self.max_gate_m = float(max_gate_mm) / MM
        self.hampel_sigma = float(hampel_sigma)
        self.jump_m = float(jump_mm) / MM
        self.jump_cluster_m = float(jump_cluster_mm) / MM
        self.jump_frames = int(jump_frames)
        self.innovation = deque(maxlen=self.hampel_window)
        self.good = deque(maxlen=self.median_window)
        self.jump_probe = deque(maxlen=self.jump_frames)
        self.output: float | None = None
        self.last_reset_reason = "init"
        self.reset_count = 0

    def reset(self, z_m: float | None = None, reason: str = "manual") -> None:
        self.reset_count += 1
        self.innovation.clear()
        self.good.clear()
        self.jump_probe.clear()
        self.output = None if z_m is None else float(z_m)
        if z_m is not None:
            self.innovation.append(float(z_m))
            self.good.append(float(z_m))
        self.last_reset_reason = reason

    def _real_jump_detected(self) -> float | None:
        if self.output is None or len(self.jump_probe) < self.jump_frames:
            return None
        arr = np.asarray(self.jump_probe, dtype=np.float64)
        if float(np.ptp(arr)) > self.jump_cluster_m:
            return None
        med = float(np.median(arr))
        if abs(med - self.output) >= self.jump_m:
            return med
        return None

    def update(self, z_m: float) -> SoftwareFilterResult:
        z = float(z_m)
        if not math.isfinite(z) or z <= 0:
            if self.output is None:
                return SoftwareFilterResult(False, math.nan, math.nan, math.nan, "INVALID", self.last_reset_reason)
            return SoftwareFilterResult(False, self.output, math.nan, math.nan, "HOLD_INVALID", self.last_reset_reason)

        self.jump_probe.append(z)
        jumped = self._real_jump_detected()
        if jumped is not None:
            self.reset(jumped, reason="real_depth_jump")
            return SoftwareFilterResult(True, jumped, jumped, math.nan, "RESET_JUMP", self.last_reset_reason)

        accepted = True
        gate_m = math.inf
        if len(self.innovation) >= 7:
            arr = np.asarray(self.innovation, dtype=np.float64)
            med = float(np.median(arr))
            mad = float(np.median(np.abs(arr - med)))
            gate_m = min(
                self.max_gate_m,
                max(self.min_gate_m, self.hampel_sigma * 1.4826 * mad),
            )
            accepted = abs(z - med) <= gate_m

        if not accepted:
            if self.output is None:
                return SoftwareFilterResult(False, math.nan, math.nan, gate_m * MM, "REJECT_OUTLIER", self.last_reset_reason)
            return SoftwareFilterResult(False, self.output, math.nan, gate_m * MM, "HOLD_OUTLIER", self.last_reset_reason)

        self.innovation.append(z)
        self.good.append(z)
        candidate = float(np.median(np.asarray(self.good, dtype=np.float64)))

        if self.output is None:
            self.output = candidate
        else:
            error_mm = abs(candidate - self.output) * MM
            if error_mm <= 2.0:
                alpha = 0.05
            elif error_mm <= 5.0:
                alpha = 0.15
            else:
                alpha = 0.35
            self.output = alpha * candidate + (1.0 - alpha) * self.output

        state = "LOCKED" if len(self.good) >= self.median_window else "WARMING"
        return SoftwareFilterResult(
            True,
            float(self.output),
            candidate,
            math.nan if not math.isfinite(gate_m) else gate_m * MM,
            state,
            self.last_reset_reason,
        )


def robust_roi_z(depth_m: np.ndarray, u: int, v: int, radius: int, min_depth: float, max_depth: float) -> RobustRoiResult:
    h, w = depth_m.shape
    u = int(np.clip(u, 0, w - 1))
    v = int(np.clip(v, 0, h - 1))
    x0, x1 = max(0, u - radius), min(w, u + radius + 1)
    y0, y1 = max(0, v - radius), min(h, v + radius + 1)
    patch = depth_m[y0:y1, x0:x1]
    valid = patch[np.isfinite(patch) & (patch >= min_depth) & (patch <= max_depth)]
    if valid.size < 30:
        raise ValueError(f"ROI has only {valid.size} valid depth pixels")

    med = float(np.median(valid))
    mad = float(np.median(np.abs(valid - med)))
    gate_m = max(0.0015, 3.0 * 1.4826 * mad)
    gate_m = min(gate_m, 0.015)
    kept = valid[np.abs(valid - med) <= gate_m]
    if kept.size < 20:
        raise ValueError(f"ROI has only {kept.size} pixels after MAD rejection")

    kept = np.sort(kept)
    trim = int(0.10 * kept.size)
    if trim > 0 and kept.size - 2 * trim >= 20:
        core = kept[trim:-trim]
    else:
        core = kept
    return RobustRoiResult(
        z_m=float(np.mean(core)),
        mad_mm=mad * MM,
        valid_count=int(valid.size),
        core_count=int(core.size),
        radius_px=int(radius),
        bounds_xyxy=[int(x0), int(y0), int(x1), int(y1)],
    )


def robust_roi_z_adaptive(
    depth_m: np.ndarray,
    u: int,
    v: int,
    radius: int,
    max_radius: int,
    min_depth: float,
    max_depth: float,
) -> RobustRoiResult:
    radii: list[int] = []
    r = max(1, int(radius))
    mr = max(r, int(max_radius))
    while r <= mr:
        radii.append(r)
        if r == mr:
            break
        r = min(mr, max(r + 2, int(round(r * 1.5))))
    last_exc: Exception | None = None
    for rr in radii:
        try:
            return robust_roi_z(depth_m, u, v, rr, min_depth, max_depth)
        except ValueError as exc:
            last_exc = exc
    raise ValueError(str(last_exc) if last_exc else "no valid ROI")



class RobustZRuntimeV2:
    def __init__(
        self,
        *,
        roi_radius_px: int = 12,
        roi_max_radius_px: int = 30,
        min_depth_m: float = 0.20,
        max_depth_m: float = 1.50,
    ) -> None:
        self.roi_radius_px = int(roi_radius_px)
        self.roi_max_radius_px = int(roi_max_radius_px)
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self.temporal = UltraStableTemporalFilter()
        self.rate = RateMeter()
        self.last_processed_depth_seq = 0
        self.last_target_identity: int | None = None
        self.snapshot: RobustZSnapshot | None = None
        self._lost_reset_done = False

    def mark_target_lost(self, reason: str = "target_lost") -> None:
        if self.last_target_identity is None or self._lost_reset_done:
            return
        self.temporal.reset(reason=reason)
        self.last_target_identity = None
        self._lost_reset_done = True
        if self.snapshot is not None:
            self.snapshot = RobustZSnapshot(
                depth_seq=self.snapshot.depth_seq,
                last_processed_depth_seq=self.last_processed_depth_seq,
                depth_stamp_s=self.snapshot.depth_stamp_s,
                locked_center=None,
                target_identity=None,
                roi_mode="fixed_adaptive_roi",
                roi_radius_px=None,
                roi_bounds_xyxy=None,
                valid_point_count=0,
                spatial_mad_mm=None,
                z_robust=None,
                z_final=None,
                depth_valid=False,
                depth_state="TARGET_LOST",
                rejection_reason=reason,
                robust_fps=self.rate.fps(),
                reset_count=self.temporal.reset_count,
                last_reset_reason=self.temporal.last_reset_reason,
            )

    def process(
        self,
        *,
        depth_m: np.ndarray,
        depth_seq: int,
        depth_stamp_s: float,
        locked_center: tuple[int, int] | None,
        target_identity: int | None,
    ) -> RobustZSnapshot | None:
        if locked_center is None or target_identity is None:
            self.mark_target_lost()
            return self.snapshot
        if int(depth_seq) <= self.last_processed_depth_seq:
            return self.snapshot

        depth_seq = int(depth_seq)
        if self.last_target_identity != int(target_identity):
            reason = "target_changed" if self.last_target_identity is not None else "target_acquired"
            self.temporal.reset(reason=reason)
            self.last_target_identity = int(target_identity)
        self._lost_reset_done = False

        u, v = int(locked_center[0]), int(locked_center[1])
        robust_fps = self.rate.tick()
        try:
            roi = robust_roi_z_adaptive(
                depth_m,
                u,
                v,
                self.roi_radius_px,
                self.roi_max_radius_px,
                self.min_depth_m,
                self.max_depth_m,
            )
            filtered = self.temporal.update(roi.z_m)
            z_final = filtered.output_m if math.isfinite(filtered.output_m) else None
            depth_valid = bool(filtered.accepted and z_final is not None)
            depth_state = filtered.state
            rejection_reason = None if filtered.accepted else filtered.state
            self.snapshot = RobustZSnapshot(
                depth_seq=depth_seq,
                last_processed_depth_seq=depth_seq,
                depth_stamp_s=float(depth_stamp_s),
                locked_center=[u, v],
                target_identity=int(target_identity),
                roi_mode="fixed_adaptive_roi",
                roi_radius_px=int(roi.radius_px),
                roi_bounds_xyxy=roi.bounds_xyxy,
                valid_point_count=int(roi.valid_count),
                spatial_mad_mm=float(roi.mad_mm),
                z_robust=float(roi.z_m),
                z_final=z_final,
                depth_valid=depth_valid,
                depth_state=depth_state,
                rejection_reason=rejection_reason,
                robust_fps=robust_fps,
                reset_count=self.temporal.reset_count,
                last_reset_reason=self.temporal.last_reset_reason,
            )
        except ValueError as exc:
            output = self.temporal.output
            self.snapshot = RobustZSnapshot(
                depth_seq=depth_seq,
                last_processed_depth_seq=depth_seq,
                depth_stamp_s=float(depth_stamp_s),
                locked_center=[u, v],
                target_identity=int(target_identity),
                roi_mode="fixed_adaptive_roi",
                roi_radius_px=None,
                roi_bounds_xyxy=None,
                valid_point_count=0,
                spatial_mad_mm=None,
                z_robust=None,
                z_final=float(output) if output is not None and math.isfinite(output) else None,
                depth_valid=False,
                depth_state="INVALID",
                rejection_reason=str(exc),
                robust_fps=robust_fps,
                reset_count=self.temporal.reset_count,
                last_reset_reason=self.temporal.last_reset_reason,
            )
        self.last_processed_depth_seq = depth_seq
        return self.snapshot
