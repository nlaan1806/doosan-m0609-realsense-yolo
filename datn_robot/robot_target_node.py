#!/usr/bin/env python3
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from .camera_to_robot import (
    CameraToRobotTransform,
    CalibrationError,
    EXPECTED_CAMERA_FRAME,
    ROBOT_FRAME,
)


DEFAULT_CALIBRATION = (
    Path.home()
    / "datn_v2_ws"
    / "calibration"
    / "camera_to_robot_calibration.json"
)


def _finite_vec3(value: Any) -> bool:
    try:
        arr = np.asarray(value, dtype=np.float64)
    except Exception:
        return False
    return arr.shape == (3,) and bool(np.isfinite(arr).all())


def _finite_rot3(value: Any) -> bool:
    try:
        arr = np.asarray(value, dtype=np.float64)
    except Exception:
        return False
    return arr.shape == (3, 3) and bool(np.isfinite(arr).all())


class RobotTargetNode(Node):
    """
    Phase 5 only:
      COMPLETE VISION (camera frame)
        -> frozen camera->robot calibration
        -> ROBOT TARGET (robot_base)

    No IK, no trajectory, no robot motion.
    """

    def __init__(self):
        super().__init__("robot_target_v2")

        self.declare_parameter(
            "calibration_file",
            str(DEFAULT_CALIBRATION),
        )
        calibration_file = (
            self.get_parameter("calibration_file")
            .get_parameter_value()
            .string_value
        )

        self.tf = CameraToRobotTransform(calibration_file)

        self.pub = self.create_publisher(
            String,
            "/robot_v2/target",
            10,
        )
        self.status_pub = self.create_publisher(
            String,
            "/robot_v2/status",
            10,
        )
        self.sub = self.create_subscription(
            String,
            "/vision_v2/phoi/complete",
            self.on_complete,
            10,
        )

        self.valid_count = 0
        self.invalid_count = 0

        self.get_logger().info(
            "Phase5 robot_target_v2 ready: "
            f"calibration={self.tf.calibration_id}, "
            f"rmse={self.tf.rmse_mm:.3f} mm, "
            f"max={self.tf.max_error_mm:.3f} mm"
        )

    def publish_json(self, publisher, payload: dict[str, Any]) -> None:
        msg = String()
        msg.data = json.dumps(
            payload,
            separators=(",", ":"),
            allow_nan=False,
        )
        publisher.publish(msg)

    def reject(self, source: dict[str, Any] | None, reason: str) -> None:
        self.invalid_count += 1
        payload = {
            "source": "DATN_ROBOT_TARGET_V2",
            "ok": False,
            "state": "INVALID",
            "reason": reason,
            "camera_frame": (
                source.get("camera_frame")
                if isinstance(source, dict)
                else None
            ),
            "robot_frame": ROBOT_FRAME,
            "calibration_id": self.tf.calibration_id,
            "calibration_rmse_mm": self.tf.rmse_mm,
            "calibration_max_error_mm": self.tf.max_error_mm,
        }
        self.publish_json(self.pub, payload)
        self.publish_json(
            self.status_pub,
            {
                **payload,
                "valid_count": self.valid_count,
                "invalid_count": self.invalid_count,
            },
        )

    def on_complete(self, msg: String) -> None:
        try:
            d = json.loads(msg.data)
        except Exception as exc:
            self.reject(None, f"invalid complete JSON: {type(exc).__name__}")
            return

        if not isinstance(d, dict):
            self.reject(None, "complete payload is not an object")
            return

        if d.get("camera_frame") != EXPECTED_CAMERA_FRAME:
            self.reject(
                d,
                f"unexpected camera_frame: {d.get('camera_frame')}",
            )
            return

        if d.get("state") != "TRACKED":
            self.reject(d, f"vision state is {d.get('state')}")
            return

        if not bool(d.get("target_present", False)):
            self.reject(d, "target not present")
            return

        if not bool(d.get("xyz_valid", False)):
            self.reject(d, "object XYZ invalid")
            return

        if not bool(d.get("grasp_valid", False)):
            self.reject(d, "grasp invalid")
            return

        # Robot-side safety contract:
        # accept only the temporally stabilized production grasp.
        # Never allow raw GraspNet pose to reach motion planning.
        if d.get("grasp_pose_source") != "SHADOW_STABLE":
            self.reject(
                d,
                f"unexpected grasp_pose_source: {d.get('grasp_pose_source')}",
            )
            return

        object_camera = d.get("position_camera_m")
        grasp_camera = d.get("grasp_position_camera_m")
        grasp_rot_camera = d.get("grasp_rotation_camera")

        if not _finite_vec3(object_camera):
            self.reject(d, "invalid position_camera_m")
            return
        if not _finite_vec3(grasp_camera):
            self.reject(d, "invalid grasp_position_camera_m")
            return
        if not _finite_rot3(grasp_rot_camera):
            self.reject(d, "invalid grasp_rotation_camera")
            return

        width_m = d.get("grasp_width_m")
        score = d.get("grasp_score")
        try:
            width_m = float(width_m)
            score = float(score)
        except Exception:
            self.reject(d, "invalid grasp width/score")
            return
        if not np.isfinite(width_m) or width_m <= 0.0:
            self.reject(d, "grasp width must be finite and > 0")
            return
        if not np.isfinite(score):
            self.reject(d, "grasp score must be finite")
            return

        try:
            object_robot = self.tf.transform_point(object_camera)
            grasp_robot, grasp_rot_robot = self.tf.transform_pose(
                grasp_camera,
                grasp_rot_camera,
            )
        except Exception as exc:
            self.reject(d, f"transform failed: {type(exc).__name__}: {exc}")
            return

        self.valid_count += 1

        payload = {
            "source": "DATN_ROBOT_TARGET_V2",
            "ok": True,
            "state": "VALID",
            "robot_target_seq": self.valid_count,
            "source_rgb_seq": d.get("rgb_seq"),
            "source_rgb_stamp_s": d.get("rgb_stamp_s"),
            "camera_frame": EXPECTED_CAMERA_FRAME,
            "robot_frame": ROBOT_FRAME,
            "calibration_id": self.tf.calibration_id,
            "calibration_point_count": self.tf.point_count,
            "calibration_rmse_mm": self.tf.rmse_mm,
            "calibration_max_error_mm": self.tf.max_error_mm,
            "class_id": d.get("class_id"),
            "class_name": d.get("class_name"),
            "confidence": d.get("confidence"),
            "object_position_camera_m": object_camera,
            "object_position_robot_m": object_robot,
            "grasp_position_camera_m": grasp_camera,
            "grasp_position_robot_m": grasp_robot,
            "grasp_rotation_camera": grasp_rot_camera,
            "grasp_rotation_robot": grasp_rot_robot,
            "gripper_width_m": width_m,
            "grasp_score": score,
            "candidate_count": d.get("candidate_count"),
            "grasp_age_s": d.get("grasp_age_s"),
            "graspnet_request_latency_ms": d.get(
                "graspnet_request_latency_ms"
            ),
        }

        self.publish_json(self.pub, payload)
        self.publish_json(
            self.status_pub,
            {
                "source": "DATN_ROBOT_TARGET_V2",
                "ok": True,
                "state": "VALID",
                "valid_count": self.valid_count,
                "invalid_count": self.invalid_count,
                "robot_frame": ROBOT_FRAME,
                "calibration_id": self.tf.calibration_id,
                "calibration_rmse_mm": self.tf.rmse_mm,
                "calibration_max_error_mm": self.tf.max_error_mm,
            },
        )


def main(args=None):
    rclpy.init(args=args)
    try:
        node = RobotTargetNode()
    except Exception:
        rclpy.shutdown()
        raise

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
