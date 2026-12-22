"""Phase 1 YOLO segmentation adapter.

Algorithmic behavior:
- Ultralytics YOLO predict(conf, imgsz)
- segmentation-mask centroid as center_pixel
- segmentation contour -> approximated polygon
- deterministic pre-order before TargetLockerV2
"""
from __future__ import annotations

import cv2
import numpy as np

from .models import DetectionV2
from .selection import select_single_detection


class YoloSegmenterV2:
    def __init__(
        self,
        model_path: str,
        confidence: float = 0.50,
        imgsz: int = 416,
    ):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                f"ultralytics is not available: {exc}"
            ) from exc

        self.model_path = str(model_path)
        self.confidence = float(confidence)
        self.imgsz = int(imgsz)
        self.model = YOLO(self.model_path)

    def predict(self, frame):
        return self.model.predict(
            frame,
            conf=self.confidence,
            imgsz=self.imgsz,
            verbose=False,
        )

    def mask_polygon_from_result(
        self,
        result,
        index: int,
        image_shape,
    ) -> list[list[int]] | None:
        if result.masks is None or result.masks.data is None:
            return None

        h, w = image_shape[:2]

        mask = (
            result.masks.data[index]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        if mask.shape != (h, w):
            mask = cv2.resize(
                mask,
                (w, h),
                interpolation=cv2.INTER_NEAREST,
            )

        binary = (mask > 0.5).astype(np.uint8)

        contours, _ = cv2.findContours(
            binary,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        if not contours:
            return None

        contour = max(contours, key=cv2.contourArea)

        epsilon = max(
            1.0,
            0.01 * cv2.arcLength(contour, True),
        )

        approx = cv2.approxPolyDP(
            contour,
            epsilon,
            True,
        ).reshape(-1, 2)

        return [
            [int(x), int(y)]
            for x, y in approx[:200]
        ]

    def mask_center_from_result(
        self,
        result,
        index: int,
        image_shape,
    ) -> tuple[int, int] | None:
        if result.masks is None or result.masks.data is None:
            return None

        h, w = image_shape[:2]

        mask = (
            result.masks.data[index]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        if mask.shape != (h, w):
            mask = cv2.resize(
                mask,
                (w, h),
                interpolation=cv2.INTER_NEAREST,
            )

        binary = mask > 0.5
        ys, xs = np.nonzero(binary)

        if xs.size == 0:
            return None

        return (
            int(round(float(xs.mean()))),
            int(round(float(ys.mean()))),
        )

    def detections_from_yolo(
        self,
        result,
        image_shape,
    ) -> list[DetectionV2]:
        boxes = getattr(result, "boxes", None)

        if (
            boxes is None
            or boxes.xyxy is None
            or len(boxes.xyxy) == 0
        ):
            return []

        boxes_xyxy = (
            boxes.xyxy.detach()
            .cpu()
            .numpy()
            .astype(float)
            .tolist()
        )

        confs = (
            boxes.conf.detach()
            .cpu()
            .numpy()
            .astype(float)
            .tolist()
        )

        classes = (
            boxes.cls.detach()
            .cpu()
            .numpy()
            .astype(int)
            .tolist()
        )

        selection_input = [
            {
                "confidence": float(conf),
                "bbox_xyxy": [
                    float(v)
                    for v in boxes_xyxy[i]
                ],
            }
            for i, conf in enumerate(confs)
        ]

        index, _policy = select_single_detection(
            selection_input,
            image_width=int(image_shape[1]),
            image_height=int(image_shape[0]),
        )

        ordered = list(range(len(boxes_xyxy)))

        if index is not None:
            ordered.remove(index)
            ordered.insert(0, index)

        detections: list[DetectionV2] = []

        for i in ordered:
            x1, y1, x2, y2 = [
                float(v)
                for v in boxes_xyxy[i]
            ]

            # PRIMARY CENTER = segmentation mask centroid.
            center = self.mask_center_from_result(
                result,
                i,
                image_shape,
            )

            # Fallback only if mask is unavailable or empty.
            if center is None:
                center = (
                    int(round((x1 + x2) * 0.5)),
                    int(round((y1 + y2) * 0.5)),
                )

            class_id = int(classes[i])

            class_name = str(
                self.model.names.get(
                    class_id,
                    class_id,
                )
            )

            detections.append(
                DetectionV2(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=float(confs[i]),
                    center_pixel=center,
                    bbox_xyxy=[x1, y1, x2, y2],
                    mask_polygon=self.mask_polygon_from_result(
                        result,
                        i,
                        image_shape,
                    ),
                )
            )

        return detections
