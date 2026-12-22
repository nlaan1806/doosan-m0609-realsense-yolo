"""Continuous /robot_v2/target -> MoveIt PLAN-only runtime.

This runtime intentionally contains NO trajectory execution client.

Pipeline:
    /robot_v2/target
        -> ContinuousPickGate
        -> RobotPickCandidate
        -> adaptive PRE search
        -> reserve policy
        -> exact FINAL PRE re-plan
        -> READY for another target

Physical execution will be integrated only after this continuous
state/queue behaviour has passed independently.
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

from .continuous_pick_gate import ContinuousPickGate
from .pick_candidate import candidate_from_robot_target
from .pick_execution_policy import choose_execution_distance
from .pick_geometry import pregrasp_position
from .plan_only_validator import CleanSupervisorPlanOnlyValidator


class TargetQueue(Node):
    def __init__(self, topic: str) -> None:
        super().__init__("datn_v2_continuous_target_queue")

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


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="DATN V2 continuous PLAN-only pick runtime"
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
        "--max-accepted",
        type=int,
        default=0,
        help="0 = run forever; useful nonzero value for deterministic tests",
    )

    return p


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

    rclpy.init()

    receiver = None
    validator = None

    try:
        receiver = TargetQueue(
            ns.topic
        )

        validator = CleanSupervisorPlanOnlyValidator()
        validator.wait_ready()

        gate = ContinuousPickGate()

        accepted_count = 0

        print("===== CONTINUOUS PICK RUNTIME =====")
        print(f"topic={ns.topic}")
        print("mode=PLAN_ONLY")
        print("EXECUTION=DISABLED")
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

            result = gate.observe(payload)

            print(
                "[GATE] "
                f"seq={payload.get('source_rgb_seq')} "
                f"input_state={payload.get('state')} "
                f"accepted={result.accepted} "
                f"runtime_state={result.state.value} "
                f"reason={result.reason}",
                flush=True,
            )

            if not result.accepted:
                continue

            accepted_count += 1
            success = False

            try:
                candidate = candidate_from_robot_target(
                    payload
                )

                print(
                    "[CANDIDATE] "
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
                    owner="DATN_V2_CONTINUOUS_PLAN_ONLY",
                )

                if (
                    not final_probe.success
                    or "fraction=1.000"
                    not in final_probe.message
                ):
                    print(
                        "[PLAN RESULT] REJECTED "
                        f"reason=final PRE: {final_probe.message}",
                        flush=True,
                    )
                    continue

                success = True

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

            except Exception as exc:
                print(
                    "[PLAN RESULT] FAIL "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )

            finally:
                state = gate.complete(
                    success=success,
                    executed=False,
                )

                print(
                    f"[STATE] {state.value}",
                    flush=True,
                )

            if (
                int(ns.max_accepted) > 0
                and accepted_count >= int(ns.max_accepted)
            ):
                print()
                print("===== RESULT =====")
                print(
                    f"accepted_count={accepted_count}"
                )
                print("CONTINUOUS_PLAN_RUNTIME=PASS")
                print("EXECUTION=DISABLED")
                return 0

    except KeyboardInterrupt:
        return 0

    finally:
        if receiver is not None:
            receiver.destroy_node()

        if validator is not None:
            validator.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
