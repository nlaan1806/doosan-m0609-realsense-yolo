#!/usr/bin/env python3
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


EXPECTED_CAMERA_FRAME = "camera_color_optical_frame"
ROBOT_FRAME = "robot_base"


class CalibrationError(RuntimeError):
    pass


class CameraToRobotTransform:
    """Frozen camera->robot rigid transform loaded from calibration JSON."""

    def __init__(self, calibration_file: str | Path):
        self.path = Path(calibration_file).expanduser().resolve()
        with self.path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        if not bool(data.get("valid", False)):
            raise CalibrationError("calibration JSON is not marked valid")

        self.data = data
        self.calibration_id = str(data.get("id", "UNKNOWN"))
        self.point_count = int(data.get("point_count", 0))
        self.rmse_mm = float(data.get("rmse_mm", float("nan")))
        self.max_error_mm = float(data.get("max_error_mm", float("nan")))

        T = np.asarray(data.get("camera_to_base_matrix"), dtype=np.float64)
        if T.shape != (4, 4):
            raise CalibrationError(
                f"camera_to_base_matrix must be 4x4, got {T.shape}"
            )
        if not np.isfinite(T).all():
            raise CalibrationError("camera_to_base_matrix contains non-finite values")
        if not np.allclose(T[3], [0.0, 0.0, 0.0, 1.0], atol=1e-9):
            raise CalibrationError("invalid homogeneous matrix bottom row")

        R = T[:3, :3]
        t = T[:3, 3]

        if not np.allclose(R.T @ R, np.eye(3), atol=1e-6):
            raise CalibrationError("rotation matrix is not orthonormal")
        det = float(np.linalg.det(R))
        if not math.isclose(det, 1.0, rel_tol=0.0, abs_tol=1e-6):
            raise CalibrationError(f"rotation determinant must be +1, got {det}")

        # Cross-check duplicate fields if present.
        if "rotation_matrix" in data:
            R2 = np.asarray(data["rotation_matrix"], dtype=np.float64)
            if R2.shape != (3, 3) or not np.allclose(R, R2, atol=1e-9):
                raise CalibrationError(
                    "rotation_matrix disagrees with camera_to_base_matrix"
                )
        if "translation_m" in data:
            t2 = np.asarray(data["translation_m"], dtype=np.float64)
            if t2.shape != (3,) or not np.allclose(t, t2, atol=1e-9):
                raise CalibrationError(
                    "translation_m disagrees with camera_to_base_matrix"
                )

        self.T = T
        self.R = R
        self.t = t

    @staticmethod
    def _vec3(value: Sequence[float], name: str) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float64)
        if arr.shape != (3,) or not np.isfinite(arr).all():
            raise ValueError(f"{name} must be finite length-3 vector")
        return arr

    @staticmethod
    def _rot3(value: Sequence[Sequence[float]], name: str) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float64)
        if arr.shape != (3, 3) or not np.isfinite(arr).all():
            raise ValueError(f"{name} must be finite 3x3 matrix")
        return arr

    def transform_point(self, point_camera_m: Sequence[float]) -> list[float]:
        p = self._vec3(point_camera_m, "point_camera_m")
        out = self.R @ p + self.t
        return [float(x) for x in out]

    def transform_rotation(
        self,
        rotation_camera: Sequence[Sequence[float]],
    ) -> list[list[float]]:
        R_cam_grasp = self._rot3(rotation_camera, "rotation_camera")
        R_robot_grasp = self.R @ R_cam_grasp
        return [[float(x) for x in row] for row in R_robot_grasp]

    def transform_pose(
        self,
        position_camera_m: Sequence[float],
        rotation_camera: Sequence[Sequence[float]],
    ) -> tuple[list[float], list[list[float]]]:
        return (
            self.transform_point(position_camera_m),
            self.transform_rotation(rotation_camera),
        )

    def calibration_residuals_mm(self) -> list[float]:
        camera_points = np.asarray(
            self.data.get("camera_points_m", []), dtype=np.float64
        )
        robot_points = np.asarray(
            self.data.get("robot_points_m", []), dtype=np.float64
        )
        if camera_points.ndim != 2 or camera_points.shape[1:] != (3,):
            raise CalibrationError("camera_points_m has invalid shape")
        if robot_points.shape != camera_points.shape:
            raise CalibrationError("robot_points_m shape mismatch")

        pred = (self.R @ camera_points.T).T + self.t
        err = np.linalg.norm(pred - robot_points, axis=1) * 1000.0
        return [float(x) for x in err]
