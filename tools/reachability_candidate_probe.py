#!/usr/bin/env python3

import json
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from datn_robot.camera_to_robot import CameraToRobotTransform
from datn_robot.pick_candidate import candidate_from_robot_target
from datn_robot.pick_execution_policy import choose_execution_distance
from datn_robot.pick_geometry import pregrasp_position
from datn_robot.plan_only_validator import CleanSupervisorPlanOnlyValidator


TOPIC = "/vision_v2/phoi/grasp_result"

CAL = (
    Path.home()
    / "datn_v2_ws"
    / "calibration"
    / "camera_to_robot_calibration.json"
)

OUT = Path("/tmp/datn_reachable_robot_target.json")

DESIRED_M = 0.100
MINIMUM_M = 0.015
RESERVE_M = 0.0025
SHRINK = 0.75


class Receiver(Node):
    def __init__(self):
        super().__init__("reachability_candidate_receiver")
        self.payload = None

        self.create_subscription(
            String,
            TOPIC,
            self.cb,
            10,
        )

    def cb(self, msg):
        try:
            d = json.loads(msg.data)
        except Exception:
            return

        # Never use raw unstable grasp for robot selection.
        if d.get("ok") is not True:
            return

        if d.get("state") != "VALID":
            return

        if d.get("shadow_grasp_valid") is not True:
            return

        modes = d.get("shadow_mature_candidates_camera")

        if not isinstance(modes, list) or not modes:
            return

        self.payload = d


def main():
    OUT.unlink(missing_ok=True)

    rclpy.init()

    rx = Receiver()

    print("============================================================")
    print("DATN V2 - MATURE GRASP -> MOVEIT REACHABILITY SELECTOR")
    print("PLAN ONLY - NO ROBOT EXECUTION")
    print("============================================================")
    print("Waiting for mature shadow grasp modes...")

    deadline = time.monotonic() + 300.0

    while (
        rclpy.ok()
        and rx.payload is None
        and time.monotonic() < deadline
    ):
        rclpy.spin_once(rx, timeout_sec=0.2)

    if rx.payload is None:
        print("RESULT=FAIL")
        print("reason=no mature shadow candidate set within 90 s")
        rx.destroy_node()
        rclpy.shutdown()
        return 2

    d = rx.payload
    modes = d["shadow_mature_candidates_camera"]

    print()
    print("========== INPUT ==========")
    print("grasp_seq =", d.get("grasp_seq"))
    print("class =", d.get("class_name"))
    print("mature_modes =", len(modes))

    rx.destroy_node()

    tf = CameraToRobotTransform(CAL)

    validator = CleanSupervisorPlanOnlyValidator()
    validator.wait_ready()

    try:
        for number, mode in enumerate(modes, 1):
            try:
                p_cam = mode["position_camera_m"]
                R_cam = mode["rotation_camera"]

                p_robot, R_robot = tf.transform_pose(
                    p_cam,
                    R_cam,
                )

                target = {
                    "source": "DATN_REACHABILITY_SELECTOR_V1",
                    "ok": True,
                    "state": "VALID",
                    "source_rgb_seq": d.get("source_rgb_seq"),
                    "source_rgb_stamp_s": d.get(
                        "source_rgb_stamp_s"
                    ),
                    "camera_frame": d.get("camera_frame"),
                    "robot_frame": "robot_base",
                    "class_id": d.get("class_id"),
                    "class_name": d.get("class_name"),
                    "confidence": d.get("confidence"),
                    "grasp_position_camera_m": p_cam,
                    "grasp_position_robot_m": p_robot,
                    "grasp_rotation_camera": R_cam,
                    "grasp_rotation_robot": R_robot,
                    "gripper_width_m": float(mode["width_m"]),
                    "grasp_score": float(mode["score"]),
                    "candidate_count": d.get("candidate_count"),
                    "grasp_pose_source":
                        "SHADOW_MATURE_REACHABILITY",
                    "shadow_track_id": mode.get("track_id"),
                    "shadow_hits": mode.get("hits"),
                    "shadow_misses": mode.get("misses"),
                    "shadow_candidate_index":
                        mode.get("candidate_index"),
                }

                candidate = candidate_from_robot_target(
                    target
                )

                print()
                print(
                    f"========== MODE {number}/{len(modes)} =========="
                )
                print(
                    "track =",
                    mode.get("track_id"),
                    "hits =",
                    mode.get("hits"),
                    "misses =",
                    mode.get("misses"),
                    "selected =",
                    mode.get("selected"),
                )
                print(
                    "grasp_mm =",
                    [
                        round(x * 1000.0, 3)
                        for x in
                        candidate.grasp_position_robot_m
                    ],
                )
                print(
                    "rpy_deg =",
                    [
                        round(x, 3)
                        for x in candidate.rpy_deg
                    ],
                )
                print(
                    "approach =",
                    [
                        round(x, 6)
                        for x in
                        candidate.approach_axis_robot
                    ],
                )
                print(
                    "score =",
                    round(candidate.grasp_score, 4),
                )

                adaptive, probes = (
                    validator.adaptive_pregrasp(
                        grasp_position_robot_m=(
                            candidate.grasp_position_robot_m
                        ),
                        approach_axis_robot=(
                            candidate.approach_axis_robot
                        ),
                        rpy_deg=candidate.rpy_deg,
                        desired_distance_m=DESIRED_M,
                        minimum_distance_m=MINIMUM_M,
                        shrink_ratio=SHRINK,
                        path_mode="FREE_TCP",
                        speed_percent=8.0,
                    )
                )

                if adaptive is None:
                    print("MODE_RESULT=REJECT")
                    print("reason=no feasible PRE")
                    continue

                decision = choose_execution_distance(
                    feasible_boundary_m=(
                        adaptive.accepted_distance_m
                    ),
                    minimum_distance_m=MINIMUM_M,
                    reserve_m=RESERVE_M,
                )

                if decision is None:
                    print("MODE_RESULT=REJECT")
                    print(
                        "reason=planning reserve unavailable"
                    )
                    continue

                final_pre = pregrasp_position(
                    candidate.grasp_position_robot_m,
                    candidate.approach_axis_robot,
                    decision.execution_distance_m,
                )

                final_probe = validator.probe_pose(
                    position_robot_m=final_pre,
                    rpy_deg=candidate.rpy_deg,
                    path_mode="FREE_TCP",
                    speed_percent=8.0,
                    owner=(
                        "DATN_V2_REACHABILITY_SELECTOR"
                    ),
                )

                if not final_probe.success:
                    print("MODE_RESULT=REJECT")
                    print("reason=final PRE re-plan failed")
                    continue

                target[
                    "selected_pre_distance_m"
                ] = decision.execution_distance_m

                target[
                    "selected_pre_position_robot_m"
                ] = list(final_pre)

                target[
                    "reachability_selected"
                ] = True

                OUT.write_text(
                    json.dumps(
                        target,
                        indent=2,
                        ensure_ascii=False,
                    )
                )

                print()
                print("============================================")
                print("REACHABLE_GRASP=PASS")
                print(
                    "selected_track =",
                    mode.get("track_id"),
                )
                print(
                    "pre_distance_mm =",
                    round(
                        decision.execution_distance_m
                        * 1000.0,
                        3,
                    ),
                )
                print(
                    "PRE_mm =",
                    [
                        round(x * 1000.0, 3)
                        for x in final_pre
                    ],
                )
                print("saved =", OUT)
                print("EXECUTION=DISABLED")
                print("============================================")

                return 0

            except Exception as exc:
                print("MODE_RESULT=ERROR")
                print(
                    "reason=",
                    type(exc).__name__,
                    str(exc),
                )
                continue

        print()
        print("============================================")
        print("REACHABLE_GRASP=FAIL")
        print("reason=all mature shadow modes rejected")
        print("EXECUTION=DISABLED")
        print("============================================")
        return 3

    finally:
        validator.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
