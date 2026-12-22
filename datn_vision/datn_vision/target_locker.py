"""Phase 1 Target Locker V2.

Uses floating-point internal EMA state to avoid integer-rounding deadlock.
Public locked_center remains integer pixel coordinates.
"""

from __future__ import annotations

import math

from .models import DetectionV2


class TargetLockerV2:
    def __init__(
        self,
        *,
        max_match_distance_px: float = 40.0,
        smoothing_alpha: float = 0.20,
        miss_tolerance_frames: int = 5,
    ) -> None:

        self.max_match_distance_px = float(max_match_distance_px)
        self.smoothing_alpha = float(smoothing_alpha)
        self.miss_tolerance_frames = int(miss_tolerance_frames)

        # Public center:
        # Robust Z / XYZ vẫn dùng integer pixel.
        self.locked_center: tuple[int, int] | None = None

        # Internal center:
        # giữ dạng float để EMA không bị kẹt do round().
        self._locked_center_f: tuple[float, float] | None = None

        self.locked_class_id: int | None = None
        self.locked_class_name: str | None = None

        self.target_generation = 0
        self.miss_count = 0

        self.state = "SEARCHING"

    def _set_center(
        self,
        center: tuple[int, int],
    ) -> None:

        x = float(center[0])
        y = float(center[1])

        self._locked_center_f = (x, y)

        self.locked_center = (
            int(round(x)),
            int(round(y)),
        )

    def update(
        self,
        detections: list[DetectionV2],
    ) -> DetectionV2 | None:

        # =========================================
        # CASE 1: không thấy detection
        # =========================================
        if not detections:

            if (
                self.locked_center is not None
                and self.miss_count < self.miss_tolerance_frames
            ):
                self.miss_count += 1
                self.state = "HOLD"

                return None

            self.locked_center = None
            self._locked_center_f = None

            self.locked_class_id = None
            self.locked_class_name = None

            self.state = "SEARCHING"

            return None

        # =========================================
        # CASE 2: acquire target mới
        # =========================================
        if self.locked_center is None:

            chosen = max(
                detections,
                key=lambda item: item.confidence,
            )

            self._set_center(
                tuple(chosen.center_pixel)
            )

            self.locked_class_id = int(
                chosen.class_id
            )

            self.locked_class_name = str(
                chosen.class_name
            )

            self.target_generation += 1

            self.miss_count = 0
            self.state = "TRACKED"

            return chosen

        # =========================================
        # CASE 3: đã có target đang lock
        # =========================================
        lx, ly = self.locked_center

        def score(
            det: DetectionV2,
        ) -> tuple[float, float]:

            same_class_penalty = (
                0.0
                if det.class_id == self.locked_class_id
                else 10000.0
            )

            dist = math.hypot(
                det.center_pixel[0] - lx,
                det.center_pixel[1] - ly,
            )

            return (
                same_class_penalty + dist,
                -det.confidence,
            )

        chosen = min(
            detections,
            key=score,
        )

        distance = math.hypot(
            chosen.center_pixel[0] - lx,
            chosen.center_pixel[1] - ly,
        )

        same_class = (
            chosen.class_id
            == self.locked_class_id
        )

        # =========================================
        # SAME TARGET → EMA smoothing
        # =========================================
        if (
            same_class
            and distance <= self.max_match_distance_px
        ):

            alpha = min(
                1.0,
                max(
                    0.0,
                    self.smoothing_alpha,
                ),
            )

            # Backward safe:
            # nếu float state chưa tồn tại
            # thì khởi tạo từ integer center.
            if self._locked_center_f is None:

                self._locked_center_f = (
                    float(lx),
                    float(ly),
                )

            flx, fly = self._locked_center_f

            # =====================================
            # EMA TRÊN FLOAT
            # =====================================
            fx = (
                (1.0 - alpha) * flx
                + alpha
                * float(chosen.center_pixel[0])
            )

            fy = (
                (1.0 - alpha) * fly
                + alpha
                * float(chosen.center_pixel[1])
            )

            self._locked_center_f = (
                fx,
                fy,
            )

            # chỉ round khi public ra ngoài
            self.locked_center = (
                int(round(fx)),
                int(round(fy)),
            )

        # =========================================
        # TARGET đổi / quá xa
        # =========================================
        else:

            self._set_center(
                tuple(chosen.center_pixel)
            )

            self.locked_class_id = int(
                chosen.class_id
            )

            self.locked_class_name = str(
                chosen.class_name
            )

            self.target_generation += 1

        self.miss_count = 0
        self.state = "TRACKED"

        return chosen
