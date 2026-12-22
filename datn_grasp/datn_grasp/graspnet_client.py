"""HTTP client for the existing WSL GraspNet server.

Confirmed server contract:
- GET  /health
- POST /infer
- multipart file field: sample
- sample is an NPZ (uncompressed on the VMware client to avoid wasting CPU)
- top_k is a multipart form field (query/NPZ are compatibility fallbacks)
"""
from __future__ import annotations

import io
import math
from typing import Any

import numpy as np
import requests


class GraspNetClient:
    def __init__(self, server_url: str, *, health_timeout_s: float = 2.0, infer_timeout_s: float = 15.0):
        self.server_url = str(server_url).rstrip("/")
        self.health_timeout_s = float(health_timeout_s)
        self.infer_timeout_s = float(infer_timeout_s)
        self.session = requests.Session()

    def health(self) -> dict[str, Any]:
        response = self.session.get(self.server_url + "/health", timeout=self.health_timeout_s)
        response.raise_for_status()
        try:
            data = response.json()
        except Exception:
            data = {"ok": True, "text": response.text[:500]}
        return data

    @staticmethod
    def sample_to_npz_bytes(
        *,
        object_points: np.ndarray,
        scene_points: np.ndarray,
        class_id: int,
        class_name: str,
        confidence: float,
        bbox_xyxy,
        object_median_z: float,
        camera_frame: str,
        width: int,
        height: int,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
    ) -> bytes:
        bio = io.BytesIO()
        # WSL is a local virtual-network hop.  Compression burns CPU on the
        # 4-vCPU VMware guest and directly competes with YOLO, while saving
        # little useful latency.  The server uses np.load(), so plain NPZ is
        # fully compatible with the confirmed HTTP contract.
        np.savez(
            bio,
            object_points=np.asarray(object_points, dtype=np.float32),
            scene_points=np.asarray(scene_points, dtype=np.float32),
            fx=np.float32(fx),
            fy=np.float32(fy),
            cx=np.float32(cx),
            cy=np.float32(cy),
            image_width=np.int32(width),
            image_height=np.int32(height),
            depth_scale=np.float32(1.0),
            class_id=np.int32(class_id),
            class_name=np.array(str(class_name)),
            confidence=np.float32(confidence),
            bbox_xyxy=np.asarray(bbox_xyxy, dtype=np.float32),
            scene_bbox_xyxy=np.asarray([0, 0, width - 1, height - 1], dtype=np.float32),
            object_median_z=np.float32(object_median_z),
            camera_frame=np.array(str(camera_frame)),
        )
        return bio.getvalue()

    def infer(self, *, sample_bytes: bytes, top_k: int = 100) -> dict[str, Any]:
        requested_top_k = max(1, min(100, int(top_k)))
        response = self.session.post(
            self.server_url + "/infer",
            data={
                "top_k": str(requested_top_k),
                # Legacy client also sent this; server may ignore it.
                "candidate_pool_size": str(requested_top_k),
            },
            files={
                "sample": (
                    "grasp_sample.npz",
                    sample_bytes,
                    "application/octet-stream",
                )
            },
            timeout=self.infer_timeout_s,
        )
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise RuntimeError("GraspNet response is not a JSON object")
        return data

    @staticmethod
    def response_candidates(data: dict[str, Any]) -> list[dict[str, Any]]:
        candidates = data.get("top_grasps")
        if isinstance(candidates, list) and candidates:
            return [g for g in candidates if isinstance(g, dict)]
        grasp = data.get("grasp")
        return [grasp] if isinstance(grasp, dict) else []

    @staticmethod
    def validate_candidate(grasp: dict[str, Any]) -> None:
        required = ("score", "width_m", "translation_camera_m", "rotation_camera")
        missing = [k for k in required if k not in grasp]
        if missing:
            raise ValueError(f"grasp candidate missing fields: {missing}")
        p = np.asarray(grasp["translation_camera_m"], dtype=float).reshape(-1)
        R = np.asarray(grasp["rotation_camera"], dtype=float)
        if p.shape != (3,) or not np.all(np.isfinite(p)):
            raise ValueError("invalid translation_camera_m")
        if R.shape != (3, 3) or not np.all(np.isfinite(R)):
            raise ValueError("invalid rotation_camera")
        if not math.isfinite(float(grasp["score"])):
            raise ValueError("invalid score")
        if not math.isfinite(float(grasp["width_m"])) or float(grasp["width_m"]) <= 0.0:
            raise ValueError("invalid width_m")
