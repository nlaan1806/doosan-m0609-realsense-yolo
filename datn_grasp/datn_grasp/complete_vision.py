#!/usr/bin/env python3
"""Fuse frozen Vision V2 object result with latest valid Phase4 grasp."""
from __future__ import annotations

import json
import math
import threading
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from .matching import compatible_vision_grasp


class CompleteVisionV2(Node):
    def __init__(self) -> None:
        super().__init__("datn_complete_vision")
        self.declare_parameter("vision_result_topic", "/vision_v2/phoi/vision_result")
        self.declare_parameter("grasp_result_topic", "/vision_v2/phoi/grasp_result")
        self.declare_parameter("complete_topic", "/vision_v2/phoi/complete")
        self.declare_parameter("max_grasp_age_s", 2.5)
        self.declare_parameter("max_target_center_shift_px", 40.0)
        self.max_grasp_age_s = float(self.get_parameter("max_grasp_age_s").value)
        self.max_target_center_shift_px = float(self.get_parameter("max_target_center_shift_px").value)
        self.lock = threading.Lock()
        self.latest_grasp = None
        self.latest_grasp_received = 0.0
        self.pub = self.create_publisher(String, str(self.get_parameter("complete_topic").value), 10)
        self.create_subscription(String, str(self.get_parameter("grasp_result_topic").value), self.grasp_cb, 10)
        self.create_subscription(String, str(self.get_parameter("vision_result_topic").value), self.vision_cb, 10)

    def grasp_cb(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
        except Exception:
            return

        stable = (
            isinstance(data, dict)
            and data.get("ok") is True
            and data.get("state") == "VALID"
            and data.get("shadow_grasp_valid") is True
            and data.get("shadow_grasp_position_camera_m") is not None
            and data.get("shadow_grasp_rotation_camera") is not None
        )

        with self.lock:
            # Safety rule:
            # never retain/fallback to raw GraspNet pose when the
            # production shadow pose is not currently valid.
            if not stable:
                self.latest_grasp = None
                self.latest_grasp_received = 0.0
                return

            promoted = dict(data)

            # Promote temporally stabilized shadow pose to the
            # official grasp interface consumed downstream.
            promoted["grasp_position_camera_m"] = (
                data["shadow_grasp_position_camera_m"]
            )
            promoted["grasp_rotation_camera"] = (
                data["shadow_grasp_rotation_camera"]
            )
            promoted["grasp_width_m"] = (
                data.get("shadow_grasp_width_m")
            )
            promoted["grasp_score"] = (
                data.get("shadow_grasp_score")
            )
            promoted["grasp_pose_source"] = "SHADOW_STABLE"

            self.latest_grasp = promoted
            self.latest_grasp_received = time.monotonic()

    def vision_cb(self, msg: String) -> None:
        try:
            vision = json.loads(msg.data)
        except Exception:
            return
        if not isinstance(vision, dict):
            return
        with self.lock:
            grasp = None if self.latest_grasp is None else dict(self.latest_grasp)
            age = time.monotonic() - self.latest_grasp_received if self.latest_grasp is not None else math.inf
        use_grasp = (
            grasp is not None
            and age <= self.max_grasp_age_s
            and compatible_vision_grasp(vision, grasp, self.max_target_center_shift_px)
        )
        out = dict(vision)
        out["complete_source"] = "DATN_COMPLETE_VISION_V2"
        out["grasp_valid"] = bool(use_grasp)
        out["grasp_age_s"] = None if not math.isfinite(age) else float(age)
        if use_grasp:
            for key in (
                "grasp_seq",
                "grasp_position_camera_m",
                "grasp_rotation_camera",
                "grasp_width_m",
                "grasp_score",
                "grasp_pose_source",
                "shadow_grasp_track_id",
                "shadow_grasp_hits",
                "shadow_grasp_state",
                "nearest_object_distance_m",
                "candidate_count",
                "graspnet_request_latency_ms",
            ):
                out[key] = grasp.get(key)
        msg_out = String()
        msg_out.data = json.dumps(out, ensure_ascii=False, separators=(",", ":"))
        self.pub.publish(msg_out)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = CompleteVisionV2()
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
