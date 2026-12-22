"""Explicitly gated fake-pick executor for the OLD Gazebo/MoveIt simulation.

IMPORTANT
---------
- Lives in DATN V2.
- Uses OLD runtime services only.
- Does NOT modify the OLD workspace.
- Robot motion is impossible unless --execute-sim is supplied.
- This is a simulation integration test, not the final real-robot executor.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import rclpy
from rclpy.node import Node

from std_msgs.msg import Float64MultiArray
from std_srvs.srv import Trigger

from robot_supervisor.srv import MotionPlan, MotionExecute


@dataclass(frozen=True)
class PoseTarget:
    xyz_mm: tuple[float, float, float]
    rpy_deg: tuple[float, float, float]


GRASP = PoseTarget(
    xyz_mm=(400.0, 0.0, 350.0),
    rpy_deg=(180.0, 30.0, 0.0),
)

PRE = PoseTarget(
    # 15.298 mm opposite tool approach [-0.5, 0, -0.8660254]
    xyz_mm=(407.649, 0.0, 363.248),
    rpy_deg=(180.0, 30.0, 0.0),
)


class SimPickExecutor(Node):
    def __init__(self) -> None:
        super().__init__("datn_v2_sim_pick_executor")

        self.plan_client = self.create_client(
            MotionPlan,
            "/clean_supervisor/plan_motion",
        )

        self.execute_client = self.create_client(
            MotionExecute,
            "/clean_supervisor/execute_motion",
        )

        self.moveit_attach_client = self.create_client(
            Trigger,
            "/supervisor/attach_object",
        )

        self.moveit_detach_client = self.create_client(
            Trigger,
            "/supervisor/detach_object",
        )

        self.gazebo_attach_client = self.create_client(
            Trigger,
            "/supervisor/gazebo_attach_object",
        )

        self.gazebo_detach_client = self.create_client(
            Trigger,
            "/supervisor/gazebo_detach_object",
        )

        self.gripper_pub = self.create_publisher(
            Float64MultiArray,
            "/sim01/gz/robotiq_position_controller/commands",
            10,
        )

    # DATN_V2_SPLIT_MOTION_ATTACH_WAIT_V1
    def _wait_service_group(self, services, timeout_s: float) -> None:
        for name, client in services:
            if not client.wait_for_service(timeout_sec=timeout_s):
                raise RuntimeError(
                    f"required service unavailable: {name}"
                )

    def wait_motion_services(self, timeout_s: float = 8.0) -> None:
        """Wait only for services required to plan/execute robot motion."""
        self._wait_service_group(
            [
                ("plan", self.plan_client),
                ("execute", self.execute_client),
            ],
            timeout_s,
        )

    def wait_attach_services(self, timeout_s: float = 8.0) -> None:
        """Wait only for simulation attach/detach services."""
        self._wait_service_group(
            [
                ("MoveIt attach", self.moveit_attach_client),
                ("MoveIt detach", self.moveit_detach_client),
                ("Gazebo attach", self.gazebo_attach_client),
                ("Gazebo detach", self.gazebo_detach_client),
            ],
            timeout_s,
        )

    def wait_services(self, timeout_s: float = 8.0) -> None:
        """Backward-compatible full simulation wait."""
        self.wait_motion_services(timeout_s)
        self.wait_attach_services(timeout_s)

    def _call(self, client, request, timeout_s: float = 15.0):
        future = client.call_async(request)

        rclpy.spin_until_future_complete(
            self,
            future,
            timeout_sec=timeout_s,
        )

        if not future.done():
            raise RuntimeError("service timeout")

        exc = future.exception()
        if exc is not None:
            raise RuntimeError(
                f"{type(exc).__name__}: {exc}"
            )

        return future.result()

    # DATN_V2_PICK_PATH_POLICY_V1
    def plan(
        self,
        *,
        request_id: str,
        step_name: str,
        target: PoseTarget,
        path_mode: str = "MOVEL",
        speed_percent: float = 8.0,
    ) -> None:
        req = MotionPlan.Request()

        req.request_id = request_id
        req.owner = "DATN_V2_SIM_PICK"
        req.step_name = step_name

        requested_mode = str(
            path_mode
        ).strip().upper()

        if requested_mode in (
                "FREE",
                "FREE_TCP",
                "MOVEJ_TCP",
                "TCP_POSE"):
            motion_type = "MOVEJ"
            wire_mode = "MOVEJ_TCP"

        elif requested_mode in (
                "MOVEL",
                "CARTESIAN",
                "CARTESIAN_Z",
                "CARTESIAN_XY"):
            motion_type = "MOVEL"
            wire_mode = "MOVEL"

        else:
            raise ValueError(
                f"unsupported motion mode: "
                f"{path_mode!r}"
            )

        req.target_type = motion_type

        req.target_values = [
            target.xyz_mm[0],
            target.xyz_mm[1],
            target.xyz_mm[2],
            target.rpy_deg[0],
            target.rpy_deg[1],
            target.rpy_deg[2],
        ]

        req.path_mode = wire_mode
        req.speed_percent = speed_percent
        req.lock_orientation = True

        response = self._call(
            self.plan_client,
            req,
            timeout_s=45.0,
        )

        print(
            f"[PLAN] {request_id} "
            f"type={motion_type} "
            f"mode={wire_mode} "
            f"success={response.success} "
            f"message={response.message}",
            flush=True,
        )

        if not response.success:
            raise RuntimeError(
                f"PLAN failed: {request_id}: "
                f"{response.message}"
            )

        # Supervisor is authoritative:
        # successful MOVEL means fraction >= 0.995.
        # Require fraction reporting so MOVEL can never silently
        # become a joint-space plan.
        if (
                motion_type == "MOVEL"
                and "fraction=" not in str(response.message)):
            raise RuntimeError(
                "MOVEL success did not report "
                "Cartesian fraction: "
                f"{response.message}"
            )

    # DATN_V2_MOVEJ_JOINT_API_V1
    def plan_joint(
        self,
        *,
        request_id: str,
        step_name: str,
        joints_deg,
        speed_percent: float = 8.0,
    ) -> None:
        values = [
            float(v)
            for v in joints_deg
        ]

        if len(values) != 6:
            raise ValueError(
                "MOVEJ JOINT requires exactly 6 joint values"
            )

        req = MotionPlan.Request()

        req.request_id = request_id
        req.owner = "DATN_V2_SIM_PICK"
        req.step_name = step_name

        req.target_type = "MOVEJ"
        req.target_values = values
        req.path_mode = "JOINT"

        req.speed_percent = float(
            speed_percent
        )

        req.lock_orientation = False

        response = self._call(
            self.plan_client,
            req,
            timeout_s=45.0,
        )

        print(
            f"[PLAN] {request_id} "
            "type=MOVEJ mode=JOINT "
            f"success={response.success} "
            f"message={response.message}",
            flush=True,
        )

        if not response.success:
            raise RuntimeError(
                f"PLAN failed: {request_id}: "
                f"{response.message}"
            )

    def move_joint(
        self,
        *,
        request_id: str,
        step_name: str,
        joints_deg,
        speed_percent: float = 8.0,
    ) -> None:
        self.plan_joint(
            request_id=request_id,
            step_name=step_name,
            joints_deg=joints_deg,
            speed_percent=speed_percent,
        )

        self.execute(
            request_id
        )


    def execute(self, request_id: str) -> None:
        req = MotionExecute.Request()
        req.request_id = request_id
        req.owner = "DATN_V2_SIM_PICK"

        response = self._call(
            self.execute_client,
            req,
            timeout_s=30.0,
        )

        print(
            f"[EXECUTE] {request_id} "
            f"success={response.success} "
            f"message={response.message}",
            flush=True,
        )

        if not response.success:
            raise RuntimeError(
                f"EXECUTE failed: {request_id}: "
                f"{response.message}"
            )

    def move(
        self,
        *,
        request_id: str,
        step_name: str,
        target: PoseTarget,
        path_mode: str = "CARTESIAN_Z",
        speed_percent: float = 8.0,
    ) -> None:
        self.plan(
            request_id=request_id,
            step_name=step_name,
            target=target,
            path_mode=path_mode,
            speed_percent=speed_percent,
        )

        self.execute(request_id)

    def trigger(
        self,
        *,
        name: str,
        client,
    ) -> None:
        response = self._call(
            client,
            Trigger.Request(),
        )

        print(
            f"[{name}] "
            f"success={response.success} "
            f"message={response.message}",
            flush=True,
        )

        if not response.success:
            raise RuntimeError(
                f"{name} failed: {response.message}"
            )

    def gripper(self, position_rad: float) -> None:
        msg = Float64MultiArray()
        msg.data = [float(position_rad)]

        self.gripper_pub.publish(msg)

        print(
            f"[GRIPPER] command={position_rad:.3f} rad",
            flush=True,
        )

        # Existing simulation controller has already been validated
        # separately. Keep a deterministic settle delay here.
        time.sleep(2.0)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="DATN V2 fake-pick simulation executor"
    )

    parser.add_argument(
        "--execute-sim",
        action="store_true",
        help="REQUIRED to enable Gazebo robot execution",
    )

    return parser


def main(args=None) -> int:
    ns = _parser().parse_args(args)

    print("===== DATN V2 SIM PICK =====")
    print(
        "PRE mm = "
        f"[{PRE.xyz_mm[0]:.3f}, "
        f"{PRE.xyz_mm[1]:.3f}, "
        f"{PRE.xyz_mm[2]:.3f}]"
    )
    print(
        "GRASP mm = "
        f"[{GRASP.xyz_mm[0]:.3f}, "
        f"{GRASP.xyz_mm[1]:.3f}, "
        f"{GRASP.xyz_mm[2]:.3f}]"
    )

    if not ns.execute_sim:
        print()
        print("EXECUTION=DISABLED")
        print(
            "Use --execute-sim only when the OLD Gazebo/MoveIt "
            "simulation is running and state is prepared."
        )
        return 0

    print()
    print("EXECUTION=ENABLED_FOR_SIMULATION")

    rclpy.init()
    node = SimPickExecutor()

    try:
        node.wait_services()

        # Known starting condition for this smoke test:
        # robot at GRASP, gripper OPEN, object detached.

        node.move(
            request_id="V2_SIM_PRE_001",
            step_name="MOVE_GRASP_TO_PRE",
            target=PRE,
        )

        node.move(
            request_id="V2_SIM_APPROACH_001",
            step_name="MOVE_PRE_TO_GRASP",
            target=GRASP,
        )

        node.gripper(0.4)

        node.trigger(
            name="MOVEIT_ATTACH",
            client=node.moveit_attach_client,
        )

        node.trigger(
            name="GAZEBO_ATTACH",
            client=node.gazebo_attach_client,
        )

        node.move(
            request_id="V2_SIM_LIFT_001",
            step_name="LIFT_ATTACHED_OBJECT",
            target=PRE,
        )

        node.move(
            request_id="V2_SIM_RETURN_001",
            step_name="RETURN_ATTACHED_OBJECT",
            target=GRASP,
        )

        node.trigger(
            name="GAZEBO_DETACH",
            client=node.gazebo_detach_client,
        )

        node.gripper(0.0)

        node.trigger(
            name="MOVEIT_DETACH",
            client=node.moveit_detach_client,
        )

        print()
        print("===== RESULT =====")
        print("SIM_PICK_CYCLE=PASS")
        return 0

    except Exception as exc:
        print()
        print("===== RESULT =====")
        print(
            f"SIM_PICK_CYCLE=FAIL "
            f"{type(exc).__name__}: {exc}"
        )
        return 2

    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
