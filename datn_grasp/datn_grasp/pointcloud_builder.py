"""Point-cloud construction for DATN V2 Phase 4.

Inputs are aligned depth in the color pixel grid, color intrinsics, and the
locked-target segmentation polygon produced by datn_vision.  This module is
pure NumPy/OpenCV and owns no RealSense device.

The object/scene cloud math intentionally follows the already-proven legacy
remote_grasp_vision_node implementation:
- deproject with COLOR intrinsics
- object mask erosion
- 0.20..1.50 m depth gate
- robust object Z MAD gate
- max object/scene point sampling
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class ColorIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    frame_id: str = "camera_color_optical_frame"


@dataclass
class PointCloudSample:
    object_points: np.ndarray
    scene_points: np.ndarray
    object_median_z: float
    object_mask_pixels: int
    object_points_before_sampling: int
    scene_points_before_sampling: int


def polygon_to_mask(
    polygon: Sequence[Sequence[float]],
    height: int,
    width: int,
) -> np.ndarray:
    """Rasterize a YOLO segmentation polygon into a bool mask."""
    mask = np.zeros((int(height), int(width)), dtype=np.uint8)
    if polygon is None or len(polygon) < 3:
        return mask.astype(bool)

    pts = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    if len(pts) < 3:
        return mask.astype(bool)

    pts[:, 0] = np.clip(pts[:, 0], 0, max(0, int(width) - 1))
    pts[:, 1] = np.clip(pts[:, 1], 0, max(0, int(height) - 1))
    pts_i = np.rint(pts).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(mask, [pts_i], 1)
    return mask.astype(bool)


def depth_image_to_meters(msg) -> np.ndarray:
    """Decode sensor_msgs/Image depth without cv_bridge."""
    encoding = str(msg.encoding).upper()
    h = int(msg.height)
    w = int(msg.width)

    if encoding in {"16UC1", "MONO16", "Z16"}:
        dtype = np.dtype(">u2" if bool(msg.is_bigendian) else "<u2")
        row_values = int(msg.step) // 2
        arr = np.frombuffer(msg.data, dtype=dtype, count=h * row_values)
        arr = arr.reshape(h, row_values)[:, :w]
        return arr.astype(np.float32) * 0.001

    if encoding == "32FC1":
        dtype = np.dtype(">f4" if bool(msg.is_bigendian) else "<f4")
        row_values = int(msg.step) // 4
        arr = np.frombuffer(msg.data, dtype=dtype, count=h * row_values)
        return arr.reshape(h, row_values)[:, :w].astype(np.float32, copy=True)

    raise ValueError(f"unsupported depth encoding: {msg.encoding}")


class PointCloudBuilder:
    def __init__(
        self,
        *,
        depth_min_m: float = 0.20,
        depth_max_m: float = 1.50,
        mask_erode_px: int = 2,
        min_object_points: int = 300,
        max_object_points: int = 10000,
        max_scene_points: int = 80000,
        rng_seed: int = 12345,
    ) -> None:
        self.depth_min_m = float(depth_min_m)
        self.depth_max_m = float(depth_max_m)
        self.mask_erode_px = max(0, int(mask_erode_px))
        self.min_object_points = max(1, int(min_object_points))
        self.max_object_points = max(self.min_object_points, int(max_object_points))
        self.max_scene_points = max(100, int(max_scene_points))
        self.rng = np.random.default_rng(int(rng_seed))

    @staticmethod
    def _deproject(uu, vv, zz, intr: ColorIntrinsics) -> np.ndarray:
        xx = (uu.astype(np.float32) - np.float32(intr.cx)) / np.float32(intr.fx) * zz
        yy = (vv.astype(np.float32) - np.float32(intr.cy)) / np.float32(intr.fy) * zz
        return np.column_stack((xx, yy, zz)).astype(np.float32)

    def build(
        self,
        *,
        depth_m: np.ndarray,
        mask_polygon: Sequence[Sequence[float]],
        intr: ColorIntrinsics,
    ) -> PointCloudSample:
        if depth_m.ndim != 2:
            raise ValueError(f"depth must be HxW, got {depth_m.shape}")
        if depth_m.shape != (intr.height, intr.width):
            raise ValueError(
                f"aligned depth shape {depth_m.shape} != color intrinsics "
                f"{(intr.height, intr.width)}"
            )
        if not all(np.isfinite(v) for v in (intr.fx, intr.fy, intr.cx, intr.cy)):
            raise ValueError("non-finite color intrinsics")
        if abs(intr.fx) < 1e-9 or abs(intr.fy) < 1e-9:
            raise ValueError("invalid focal length")

        mask = polygon_to_mask(mask_polygon, intr.height, intr.width).astype(np.uint8)
        if self.mask_erode_px > 0:
            k = 2 * self.mask_erode_px + 1
            mask = cv2.erode(mask, np.ones((k, k), np.uint8), iterations=1)

        valid_depth = (
            np.isfinite(depth_m)
            & (depth_m >= self.depth_min_m)
            & (depth_m <= self.depth_max_m)
        )
        object_valid = (mask > 0) & valid_depth
        vv, uu = np.nonzero(object_valid)
        if len(uu) < self.min_object_points:
            raise ValueError(f"object cloud too small before Z gate: {len(uu)}")

        zz = depth_m[vv, uu].astype(np.float32)
        object_median_z = float(np.median(zz))
        zmad = float(np.median(np.abs(zz.astype(np.float64) - object_median_z)))
        gate_m = max(0.008, 3.0 * 1.4826 * zmad)
        keep = np.abs(zz.astype(np.float64) - object_median_z) <= gate_m
        uu = uu[keep]
        vv = vv[keep]
        zz = zz[keep]
        if len(uu) < self.min_object_points:
            raise ValueError(f"object cloud too small after Z gate: {len(uu)}")

        object_count_before_sampling = int(len(uu))
        if len(uu) > self.max_object_points:
            idx = self.rng.choice(len(uu), self.max_object_points, replace=False)
            uu, vv, zz = uu[idx], vv[idx], zz[idx]
        object_points = self._deproject(uu, vv, zz, intr)

        sv, su = np.nonzero(valid_depth)
        if len(su) < 500:
            raise ValueError(f"scene cloud too small: {len(su)}")
        scene_count_before_sampling = int(len(su))
        if len(su) > self.max_scene_points:
            idx = self.rng.choice(len(su), self.max_scene_points, replace=False)
            su, sv = su[idx], sv[idx]
        sz = depth_m[sv, su].astype(np.float32)
        scene_points = self._deproject(su, sv, sz, intr)

        return PointCloudSample(
            object_points=object_points,
            scene_points=scene_points,
            object_median_z=object_median_z,
            object_mask_pixels=int(np.count_nonzero(mask)),
            object_points_before_sampling=object_count_before_sampling,
            scene_points_before_sampling=scene_count_before_sampling,
        )
