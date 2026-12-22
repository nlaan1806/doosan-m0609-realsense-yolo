"""Self-contained deterministic single-detection ordering helper.

The validated runtime imported this helper from the legacy workspace:
`vision.roi_core.runtime_helpers.select_single_detection`.
That dependency was not included in the migration archive.  This local copy
implements the policy recorded by the old runtime:
CONF_DESC_ROI_CENTER_ASC_AREA_DESC_X_ASC_Y_ASC_INDEX_ASC.

Important: TargetLockerV2 still performs the actual target choice.  This
function only orders YOLO detections before they are handed to the locker.
"""
from __future__ import annotations
import math
from typing import Any

POLICY = "CONF_DESC_ROI_CENTER_ASC_AREA_DESC_X_ASC_Y_ASC_INDEX_ASC"

def select_single_detection(detections, *, image_width: int, image_height: int):
    if not detections:
        return None, POLICY
    cx0 = float(image_width) * 0.5
    cy0 = float(image_height) * 0.5
    ranked = []
    for i, d in enumerate(detections):
        box = d.get("bbox_xyxy") or [0.0, 0.0, 0.0, 0.0]
        x1, y1, x2, y2 = [float(v) for v in box[:4]]
        conf = float(d.get("confidence", 0.0))
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        dist = math.hypot(cx - cx0, cy - cy0)
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        key = (-conf, dist, -area, x1, y1, i)
        ranked.append((key, i))
    ranked.sort(key=lambda x: x[0])
    return ranked[0][1], POLICY
