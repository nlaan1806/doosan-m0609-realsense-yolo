"""One-shot /robot_v2/target -> dynamic simulation pick runtime.

Default mode is PLAN ONLY.

Execution is possible only when BOTH:
    --execute-sim
    --accept-fake-target

are explicitly supplied.

This node consumes one VALID /robot_v2/target message, converts it to a
RobotPickCandidate, performs adaptive MoveIt planning, applies the execution
reserve, re-plans the exact PRE pose, and optionally runs the frozen
simulation pick sequence.

OLD workspace is not modified.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.utilities import remove_ros_args
from std_msgs.msg import String

from .pick_candidate import candidate_from_robot_target
from .pick_execution_policy import choose_execution_distance
from .pick_geometry import pregrasp_position
from .plan_only_validator import CleanSupervisorPlanOnlyValidator
from .sim_pick_executor import PoseTarget, SimPickExecutor


class TargetReceiver(Node):
    def __init__(
        self,
        *,
        topic: str,
    ) -> None:
        super().__init__("datn_v2_target_receiver")

        self.payload = None
        self.received_mono = None

        self.sub = self.create_subscription(
            String,
            topic,
            self._callback,
            10,
        )

    def _callback(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
        except Exception:
            return

        if not isinstance(payload, dict):
            return

        if payload.get("ok") is not True:
            return

        if payload.get("state") != "VALID":
            return

        if self.payload is None:
            self.payload = payload
            self.received_mono = time.monotonic()


def wait_for_target(
    node: TargetReceiver,
    *,
    timeout_s: float,
) -> dict | None:
    deadline = time.monotonic() + float(timeout_s)

    while rclpy.ok() and time.monotonic() < deadline:
        rclpy.spin_once(
            node,
            timeout_sec=0.1,
        )

        if node.payload is not None:
            return dict(node.payload)

    return None


def pose_target(position_m, rpy_deg) -> PoseTarget:
    return PoseTarget(
        xyz_mm=(
            float(position_m[0]) * 1000.0,
            float(position_m[1]) * 1000.0,
            float(position_m[2]) * 1000.0,
        ),
        rpy_deg=(
            float(rpy_deg[0]),
            float(rpy_deg[1]),
            float(rpy_deg[2]),
        ),
    )


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="DATN V2 one-shot target-driven pick runtime"
    )

    p.add_argument(
        "--topic",
        default="/robot_v2/target",
    )

    p.add_argument(
        "--timeout-s",
        type=float,
        default=15.0,
    )

    p.add_argument(
        "--desired-mm",
        type=float,
        default=100.0,
    )

    p.add_argument(
        "--minimum-mm",
        type=float,
        default=15.0,
    )

    p.add_argument(
        "--reserve-mm",
        type=float,
        default=2.5,
    )

    p.add_argument(
        "--shrink-ratio",
        type=float,
        default=0.75,
    )

    p.add_argument(
        "--speed-percent",
        type=float,
        default=8.0,
    )

    p.add_argument(
        "--execute-sim",
        action="store_true",
    )

    p.add_argument(
        "--accept-fake-target",
        action="store_true",
        help="Second explicit gate required for fake simulation target execution",
    )

    return p


def main(args=None) -> int:
    # launch_ros appends ROS CLI arguments such as:
    #   --ros-args -r __node:=...
    # Strip those before handing application arguments to argparse.
    raw_args = sys.argv if args is None else [sys.argv[0], *args]
    app_args = remove_ros_args(args=raw_args)[1:]
    ns = parser().parse_args(app_args)

    if ns.execute_sim and not ns.accept_fake_target:
        print("EXECUTION=BLOCKED")
        print(
            "reason=--execute-sim requires "
            "--accept-fake-target"
        )
        return 20

    rclpy.init()

    receiver = None
    validator = None
    executor = None

    try:
        receiver = TargetReceiver(
            topic=ns.topic,
        )

        print("===== WAITING FOR ROBOT TARGET =====")
        print(f"topic={ns.topic}")
        print(
            f"mode={'EXECUTE_SIM' if ns.execute_sim else 'PLAN_ONLY'}"
        )

        payload = wait_for_target(
            receiver,
            timeout_s=ns.timeout_s,
        )

        if payload is None:
            print("TARGET=TIMEOUT")
            return 2

        print("TARGET=RECEIVED")

        candidate = candidate_from_robot_target(
            payload
        )

        print()
        print("===== CANDIDATE =====")

        print(
            "grasp_mm="
            f"[{candidate.grasp_position_robot_m[0]*1000:.3f}, "
            f"{candidate.grasp_position_robot_m[1]*1000:.3f}, "
            f"{candidate.grasp_position_robot_m[2]*1000:.3f}]"
        )

        print(
            "approach="
            f"[{candidate.approach_axis_robot[0]:.6f}, "
            f"{candidate.approach_axis_robot[1]:.6f}, "
            f"{candidate.approach_axis_robot[2]:.6f}]"
        )

        print(
            "rpy_deg="
            f"[{candidate.rpy_deg[0]:.3f}, "
            f"{candidate.rpy_deg[1]:.3f}, "
            f"{candidate.rpy_deg[2]:.3f}]"
        )

        print(
            f"width_mm={candidate.gripper_width_m*1000:.3f}"
        )

        print(
            f"score={candidate.grasp_score:.3f}"
        )

        receiver.destroy_node()
        receiver = None

        validator = CleanSupervisorPlanOnlyValidator()
        validator.wait_ready()

        adaptive, probes = validator.adaptive_pregrasp(
            grasp_position_robot_m=(
                candidate.grasp_position_robot_m
            ),
            approach_axis_robot=(
                candidate.approach_axis_robot
            ),
            rpy_deg=candidate.rpy_deg,
            desired_distance_m=(
                float(ns.desired_mm) / 1000.0
            ),
            minimum_distance_m=(
                float(ns.minimum_mm) / 1000.0
            ),
            shrink_ratio=float(ns.shrink_ratio),
            path_mode="CARTESIAN_Z",
            speed_percent=float(ns.speed_percent),
        )

        print()
        print("===== FEASIBILITY =====")

        if adaptive is None:
            print("CANDIDATE=REJECTED")
            print("reason=no feasible PRE")
            return 3

        boundary_m = (
            adaptive.accepted_distance_m
        )

        print(
            f"boundary_mm={boundary_m*1000:.3f}"
        )

        decision = choose_execution_distance(
            feasible_boundary_m=boundary_m,
            minimum_distance_m=(
                float(ns.minimum_mm) / 1000.0
            ),
            reserve_m=(
                float(ns.reserve_mm) / 1000.0
            ),
        )

        if decision is None:
            print("CANDIDATE=REJECTED")
            print(
                "reason=planning reserve unavailable"
            )
            return 4

        final_pre = pregrasp_position(
            candidate.grasp_position_robot_m,
            candidate.approach_axis_robot,
            decision.execution_distance_m,
        )

        print(
            "execution_distance_mm="
            f"{decision.execution_distance_m*1000:.3f}"
        )

        print(
            "final_pre_mm="
            f"[{final_pre[0]*1000:.3f}, "
            f"{final_pre[1]*1000:.3f}, "
            f"{final_pre[2]*1000:.3f}]"
        )

        final_probe = validator.probe_pose(
            position_robot_m=final_pre,
            rpy_deg=candidate.rpy_deg,
            path_mode="CARTESIAN_Z",
            speed_percent=float(ns.speed_percent),
            owner="DATN_V2_TOPIC_TARGET",
        )

        print()
        print("===== FINAL PRE PLAN =====")

        print(
            f"success={final_probe.success} "
            f"message={final_probe.message}"
        )

        if (
            not final_probe.success
            or "fraction=1.000"
            not in final_probe.message
        ):
            print("CANDIDATE=REJECTED")
            print("reason=final PRE plan failed")
            return 5

        if not ns.execute_sim:
            print()
            print("TARGET_PICK_PLAN=PASS")
            print("EXECUTION=DISABLED")
            return 0

        grasp_target = pose_target(
            candidate.grasp_position_robot_m,
            candidate.rpy_deg,
        )

        pre_target = pose_target(
            final_pre,
            candidate.rpy_deg,
        )

        validator.destroy_node()
        validator = None

        executor = SimPickExecutor()
        executor.wait_services()

        print()
        print("EXECUTION=ENABLED_FOR_SIMULATION")

        executor.move(
            request_id="V2_TOPIC_PRE_001",
            step_name="TOPIC_TARGET_PRE",
            target=pre_target,
        )

        executor.move(
            request_id="V2_TOPIC_APPROACH_001",
            step_name="TOPIC_TARGET_APPROACH",
            target=grasp_target,
        )

        executor.gripper(0.4)

        executor.trigger(
            name="MOVEIT_ATTACH",
            client=executor.moveit_attach_client,
        )

        executor.trigger(
            name="GAZEBO_ATTACH",
            client=executor.gazebo_attach_client,
        )

        executor.move(
            request_id="V2_TOPIC_LIFT_001",
            step_name="TOPIC_TARGET_LIFT",
            target=pre_target,
        )

        executor.move(
            request_id="V2_TOPIC_RETURN_001",
            step_name="TOPIC_TARGET_RETURN",
            target=grasp_target,
        )

        executor.trigger(
            name="GAZEBO_DETACH",
            client=executor.gazebo_detach_client,
        )

        executor.gripper(0.0)

        executor.trigger(
            name="MOVEIT_DETACH",
            client=executor.moveit_detach_client,
        )

        print()
        print("===== RESULT =====")
        print("TOPIC_DRIVEN_SIM_PICK=PASS")

        return 0

    except Exception as exc:
        print()
        print("===== RESULT =====")
        print(
            "TOPIC_DRIVEN_SIM_PICK=FAIL "
            f"{type(exc).__name__}: {exc}"
        )
        return 10

    finally:
        if receiver is not None:
            receiver.destroy_node()

        if validator is not None:
            validator.destroy_node()

        if executor is not None:
            executor.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
