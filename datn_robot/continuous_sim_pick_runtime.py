"""Continuous DATN V2 simulation pick runtime.

Default:
    PLAN_ONLY
    EXECUTION=DISABLED

Simulation execution requires BOTH:
    --execute-sim
    --accept-fake-target

Existing frozen SimPickExecutor is reused unchanged.

State behaviour:
    READY -> BUSY

PLAN-only:
    BUSY -> READY

Successful simulation execution:
    BUSY -> WAIT_CLEAR
    WAIT_CLEAR + INVALID target -> READY

Execution exception:
    BUSY -> FAULT
    process stops; manual simulator inspection/restart required.
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import sys
from typing import Any

import rclpy
from rclpy.node import Node
from rclpy.utilities import remove_ros_args
from std_msgs.msg import String

from .continuous_pick_gate import (
    ContinuousPickGate,
    PickRuntimeState,
)
from .pick_candidate import candidate_from_robot_target
from .pick_execution_policy import choose_execution_distance
from .pick_geometry import pregrasp_position
from .plan_only_validator import CleanSupervisorPlanOnlyValidator
from .sim_pick_executor import PoseTarget, SimPickExecutor


class TargetQueue(Node):
    def __init__(self, topic: str) -> None:
        super().__init__("datn_v2_continuous_sim_target_queue")

        self.queue = deque(maxlen=64)

        self.create_subscription(
            String,
            str(topic),
            self._callback,
            10,
        )

    def _callback(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
        except Exception:
            return

        if isinstance(payload, dict):
            self.queue.append(payload)

    def pop(self) -> dict[str, Any] | None:
        if not self.queue:
            return None

        return self.queue.popleft()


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
        description="DATN V2 continuous simulation pick runtime"
    )

    p.add_argument(
        "--topic",
        default="/robot_v2/target",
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
        help="Second explicit safety gate for fake simulation execution",
    )

    p.add_argument(
        "--max-completed",
        type=int,
        default=0,
        help="0 = run forever; nonzero is useful for deterministic tests",
    )

    return p


def execute_frozen_cycle(
    executor: SimPickExecutor,
    *,
    cycle: int,
    pre_target: PoseTarget,
    grasp_target: PoseTarget,
) -> None:
    prefix = f"V2_CONT_{cycle:04d}"

    executor.move(
        request_id=f"{prefix}_PRE",
        step_name="CONTINUOUS_GRASP_TO_PRE",
        target=pre_target,
    )

    executor.move(
        request_id=f"{prefix}_APPROACH",
        step_name="CONTINUOUS_PRE_TO_GRASP",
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
        request_id=f"{prefix}_LIFT",
        step_name="CONTINUOUS_ATTACHED_LIFT",
        target=pre_target,
    )

    executor.move(
        request_id=f"{prefix}_RETURN",
        step_name="CONTINUOUS_ATTACHED_RETURN",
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


def main(args=None) -> int:
    raw_args = (
        sys.argv
        if args is None
        else [sys.argv[0], *args]
    )

    app_args = remove_ros_args(
        args=raw_args
    )[1:]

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
        receiver = TargetQueue(ns.topic)

        validator = CleanSupervisorPlanOnlyValidator()
        validator.wait_ready()

        if ns.execute_sim:
            executor = SimPickExecutor()
            executor.wait_services()

        gate = ContinuousPickGate()

        completed_count = 0
        cycle = 0

        print("===== CONTINUOUS SIM PICK RUNTIME =====")
        print(f"topic={ns.topic}")
        print(
            f"mode={'EXECUTE_SIM' if ns.execute_sim else 'PLAN_ONLY'}"
        )
        print(
            f"EXECUTION={'ENABLED_FOR_SIMULATION' if ns.execute_sim else 'DISABLED'}"
        )
        print("state=READY")
        print(flush=True)

        while rclpy.ok():
            rclpy.spin_once(
                receiver,
                timeout_sec=0.1,
            )

            payload = receiver.pop()

            if payload is None:
                continue

            gate_result = gate.observe(payload)

            print(
                "[GATE] "
                f"seq={payload.get('source_rgb_seq')} "
                f"input_state={payload.get('state')} "
                f"accepted={gate_result.accepted} "
                f"runtime_state={gate_result.state.value} "
                f"reason={gate_result.reason}",
                flush=True,
            )

            if not gate_result.accepted:
                continue

            cycle += 1

            success = False
            execution_started = False
            state = PickRuntimeState.BUSY

            try:
                candidate = candidate_from_robot_target(
                    payload
                )

                print(
                    "[CANDIDATE] "
                    f"seq={candidate.source_rgb_seq} "
                    f"grasp_mm=("
                    f"{candidate.grasp_position_robot_m[0]*1000:.3f},"
                    f"{candidate.grasp_position_robot_m[1]*1000:.3f},"
                    f"{candidate.grasp_position_robot_m[2]*1000:.3f}) "
                    f"rpy_deg=("
                    f"{candidate.rpy_deg[0]:.3f},"
                    f"{candidate.rpy_deg[1]:.3f},"
                    f"{candidate.rpy_deg[2]:.3f})",
                    flush=True,
                )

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

                if adaptive is None:
                    print(
                        "[PLAN RESULT] REJECTED "
                        "reason=no feasible PRE",
                        flush=True,
                    )
                    continue

                decision = choose_execution_distance(
                    feasible_boundary_m=(
                        adaptive.accepted_distance_m
                    ),
                    minimum_distance_m=(
                        float(ns.minimum_mm) / 1000.0
                    ),
                    reserve_m=(
                        float(ns.reserve_mm) / 1000.0
                    ),
                )

                if decision is None:
                    print(
                        "[PLAN RESULT] REJECTED "
                        "reason=planning reserve unavailable",
                        flush=True,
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
                    path_mode="CARTESIAN_Z",
                    speed_percent=float(ns.speed_percent),
                    owner="DATN_V2_CONTINUOUS_SIM_FINAL_PRE",
                )

                if not final_probe.success:
                    print(
                        "[PLAN RESULT] REJECTED "
                        f"reason=final PRE failed: "
                        f"{final_probe.message}",
                        flush=True,
                    )
                    continue

                if "fraction=1.000" not in final_probe.message:
                    print(
                        "[PLAN RESULT] REJECTED "
                        f"reason=final PRE partial: "
                        f"{final_probe.message}",
                        flush=True,
                    )
                    continue

                print(
                    "[PLAN RESULT] PASS "
                    f"seq={candidate.source_rgb_seq} "
                    f"boundary_mm="
                    f"{adaptive.accepted_distance_m*1000:.3f} "
                    f"execution_distance_mm="
                    f"{decision.execution_distance_m*1000:.3f} "
                    f"final_pre_mm=("
                    f"{final_pre[0]*1000:.3f},"
                    f"{final_pre[1]*1000:.3f},"
                    f"{final_pre[2]*1000:.3f}) "
                    "fraction=1.000",
                    flush=True,
                )

                if not ns.execute_sim:
                    success = True

                    print(
                        "[CYCLE] PLAN_ONLY_PASS "
                        "EXECUTION=DISABLED",
                        flush=True,
                    )

                else:
                    grasp_target = pose_target(
                        candidate.grasp_position_robot_m,
                        candidate.rpy_deg,
                    )

                    pre_target = pose_target(
                        final_pre,
                        candidate.rpy_deg,
                    )

                    print(
                        f"[EXECUTION] cycle={cycle} START",
                        flush=True,
                    )

                    # From this point on, any exception is a physical
                    # execution fault and must latch FAULT.
                    execution_started = True

                    execute_frozen_cycle(
                        executor,
                        cycle=cycle,
                        pre_target=pre_target,
                        grasp_target=grasp_target,
                    )

                    success = True

                    print(
                        f"[EXECUTION] cycle={cycle} PASS",
                        flush=True,
                    )

            except Exception as exc:
                print(
                    "[CYCLE] FAIL "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )

            finally:
                state = gate.complete(
                    success=success,
                    executed=execution_started,
                )

                print(
                    f"[STATE] {state.value}",
                    flush=True,
                )

            if state == PickRuntimeState.FAULT:
                print()
                print("===== FAULT =====")
                print("CONTINUOUS_SIM_RUNTIME=FAULT")
                print(
                    "MANUAL_RESET_REQUIRED="
                    "inspect simulator state before restart"
                )
                return 30

            if success:
                completed_count += 1

            if (
                int(ns.max_completed) > 0
                and completed_count >= int(ns.max_completed)
            ):
                print()
                print("===== RESULT =====")
                print(
                    f"completed_count={completed_count}"
                )
                print("CONTINUOUS_SIM_RUNTIME=PASS")
                print(
                    f"EXECUTION="
                    f"{'ENABLED_FOR_SIMULATION' if ns.execute_sim else 'DISABLED'}"
                )
                return 0

    except KeyboardInterrupt:
        return 0

    finally:
        if receiver is not None:
            receiver.destroy_node()

        if validator is not None:
            validator.destroy_node()

        if executor is not None:
            executor.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
