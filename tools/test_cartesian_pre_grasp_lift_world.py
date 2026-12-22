#!/usr/bin/env python3
"""
DATN V2 - Cartesian PRE <-> GRASP / LIFT validation, WORLD-FRAME FIXED.

Checks two things without executing the robot:

A) V2 supervisor service path:
   current GRASP -> 15 mm retreat using /clean_supervisor/plan_motion
   with path_mode=CARTESIAN_Z.
   This validates the newly patched motion_supervisor frame conversion.

B) Direct MoveIt Cartesian path:
   GRASP -> LIFT/PRE
   hypothetical PRE -> GRASP
   both in MoveIt's world frame, with Cartesian fraction + joint quality checks.

NO execute service/action is called.
"""

from __future__ import annotations

import math
import time

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Pose
from moveit_msgs.msg import RobotState
from moveit_msgs.srv import GetCartesianPath, GetPositionFK
from sensor_msgs.msg import JointState
from std_msgs.msg import Header
from robot_supervisor.srv import MotionPlan


BASE_LINK = "base_link"
TCP_LINK = "gripper_tcp"
GROUP_NAME = "manipulator"

JOINT_TOPIC = "/sim01/gz/joint_states"
FK_SERVICE = "/compute_fk"
CART_SERVICE = "/compute_cartesian_path"
PLAN_SERVICE = "/clean_supervisor/plan_motion"

ARM_NAMES = [f"joint_{i}" for i in range(1, 7)]

RETREAT_MM = 15.0
MOVEIT_SUCCESS = 1
FRACTION_MIN = 0.995
MAX_STEPS_M = (0.005, 0.0025, 0.001, 0.0005, 0.00025)

MAX_SEGMENT_DEG = 25.0
MAX_EXCURSION_DEG = 55.0
MAX_TOTAL_TRAVEL_DEG = 180.0


def quat_to_matrix(x, y, z, w):
    n = math.sqrt(x*x + y*y + z*z + w*w)
    if n <= 1e-12:
        raise RuntimeError("zero quaternion")
    x, y, z, w = x/n, y/n, z/n, w/n
    return [
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ]


def mat_t_vec(R, v):
    return [
        R[0][0]*v[0] + R[1][0]*v[1] + R[2][0]*v[2],
        R[0][1]*v[0] + R[1][1]*v[1] + R[2][1]*v[2],
        R[0][2]*v[0] + R[1][2]*v[1] + R[2][2]*v[2],
    ]


def mat_t_mat(A, B):
    return [
        [
            A[0][i]*B[0][j] + A[1][i]*B[1][j] + A[2][i]*B[2][j]
            for j in range(3)
        ]
        for i in range(3)
    ]


def matrix_to_rpy_deg(R):
    sy = max(-1.0, min(1.0, -R[2][0]))
    pitch = math.asin(sy)
    cp = math.cos(pitch)

    if abs(cp) > 1e-9:
        roll = math.atan2(R[2][1], R[2][2])
        yaw = math.atan2(R[1][0], R[0][0])
    else:
        roll = math.atan2(-R[1][2], R[1][1])
        yaw = 0.0

    return tuple(math.degrees(v) for v in (roll, pitch, yaw))


def joint_dict(names, positions):
    return {str(n): float(v) for n, v in zip(names, positions)}


def copy_pose(src):
    out = Pose()
    out.position.x = float(src.position.x)
    out.position.y = float(src.position.y)
    out.position.z = float(src.position.z)
    out.orientation.x = float(src.orientation.x)
    out.orientation.y = float(src.orientation.y)
    out.orientation.z = float(src.orientation.z)
    out.orientation.w = float(src.orientation.w)
    return out


def final_robot_state(trajectory):
    jt = trajectory.joint_trajectory
    if not jt.points:
        raise RuntimeError("cannot build endpoint state from empty trajectory")

    out = RobotState()
    out.joint_state.name = list(jt.joint_names)
    out.joint_state.position = [
        float(v) for v in jt.points[-1].positions
    ]
    out.joint_state.velocity = [0.0] * len(jt.joint_names)
    out.joint_state.effort = [0.0] * len(jt.joint_names)
    out.is_diff = False
    return out


def quality_metrics(start_state, trajectory):
    jt = trajectory.joint_trajectory
    names = list(jt.joint_names)
    points = list(jt.points)

    if not names or not points:
        raise RuntimeError("empty Cartesian trajectory")

    smap = joint_dict(
        start_state.joint_state.name,
        start_state.joint_state.position,
    )
    missing = [name for name in names if name not in smap]
    if missing:
        raise RuntimeError(f"start state missing joints: {missing}")

    start = [smap[name] for name in names]
    prev = list(start)

    cumulative = [0.0] * len(names)
    max_segment = [0.0] * len(names)
    max_excursion = [0.0] * len(names)

    for point in points:
        cur = [float(v) for v in point.positions]
        if len(cur) != len(names):
            raise RuntimeError("joint trajectory point size mismatch")

        for i, value in enumerate(cur):
            segment = abs(value - prev[i])
            excursion = abs(value - start[i])

            cumulative[i] += segment
            max_segment[i] = max(max_segment[i], segment)
            max_excursion[i] = max(max_excursion[i], excursion)

        prev = cur

    return {
        "points": len(points),
        "worst_segment_deg": math.degrees(max(max_segment)),
        "worst_excursion_deg": math.degrees(max(max_excursion)),
        "total_travel_deg": math.degrees(sum(cumulative)),
    }


def quality_ok(m):
    return (
        m["worst_segment_deg"] <= MAX_SEGMENT_DEG
        and m["worst_excursion_deg"] <= MAX_EXCURSION_DEG
        and m["total_travel_deg"] <= MAX_TOTAL_TRAVEL_DEG
    )


class TestNode(Node):
    def __init__(self):
        super().__init__("datn_v2_cartesian_world_plan_only_test")
        self.latest_state = None

        self.create_subscription(
            JointState,
            JOINT_TOPIC,
            self._joint_cb,
            20,
        )

        self.fk = self.create_client(GetPositionFK, FK_SERVICE)
        self.cart = self.create_client(GetCartesianPath, CART_SERVICE)
        self.plan = self.create_client(MotionPlan, PLAN_SERVICE)

    def _joint_cb(self, msg):
        d = joint_dict(msg.name, msg.position)
        if all(name in d for name in ARM_NAMES):
            state = RobotState()
            state.joint_state.name = list(ARM_NAMES)
            state.joint_state.position = [d[n] for n in ARM_NAMES]
            state.joint_state.velocity = [0.0] * 6
            state.joint_state.effort = [0.0] * 6
            state.is_diff = False
            self.latest_state = state

    def wait_future(self, future, timeout_s):
        deadline = time.monotonic() + float(timeout_s)
        while rclpy.ok() and not future.done():
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"ROS service timeout after {timeout_s:.1f}s"
                )
            rclpy.spin_once(self, timeout_sec=0.1)

        result = future.result()
        if result is None:
            raise RuntimeError("service returned no result")
        return result

    def get_current_state(self):
        deadline = time.monotonic() + 5.0
        while rclpy.ok() and time.monotonic() < deadline:
            if self.latest_state is not None:
                return self.latest_state
            rclpy.spin_once(self, timeout_sec=0.1)

        raise RuntimeError(f"no fresh state from {JOINT_TOPIC}")

    def fk_world(self, state):
        if not self.fk.wait_for_service(timeout_sec=5.0):
            raise RuntimeError(f"{FK_SERVICE} unavailable")

        req = GetPositionFK.Request()
        req.header = Header()
        req.header.stamp = self.get_clock().now().to_msg()
        req.header.frame_id = "world"
        req.fk_link_names = [BASE_LINK, TCP_LINK]
        req.robot_state = state

        res = self.wait_future(self.fk.call_async(req), 10.0)

        if (
            int(res.error_code.val) != MOVEIT_SUCCESS
            or len(res.pose_stamped) < 2
        ):
            raise RuntimeError(
                "FK failed: "
                f"code={int(res.error_code.val)}, "
                f"poses={len(res.pose_stamped)}"
            )

        return res.pose_stamped[0].pose, res.pose_stamped[1].pose

    def target_in_base(self, base_world, tcp_world, retreat_m):
        R_w_b = quat_to_matrix(
            base_world.orientation.x,
            base_world.orientation.y,
            base_world.orientation.z,
            base_world.orientation.w,
        )
        R_w_t = quat_to_matrix(
            tcp_world.orientation.x,
            tcp_world.orientation.y,
            tcp_world.orientation.z,
            tcp_world.orientation.w,
        )

        delta_world = [
            tcp_world.position.x - base_world.position.x,
            tcp_world.position.y - base_world.position.y,
            tcp_world.position.z - base_world.position.z,
        ]

        p_b_t = mat_t_vec(R_w_b, delta_world)
        R_b_t = mat_t_mat(R_w_b, R_w_t)

        # Project convention: approach axis is tool +Z.
        approach_b = [
            R_b_t[0][2],
            R_b_t[1][2],
            R_b_t[2][2],
        ]

        lift_b = [
            p_b_t[0] - approach_b[0] * retreat_m,
            p_b_t[1] - approach_b[1] * retreat_m,
            p_b_t[2] - approach_b[2] * retreat_m,
        ]

        rpy = matrix_to_rpy_deg(R_b_t)

        return p_b_t, approach_b, lift_b, rpy, R_w_t

    def direct_cartesian(
        self,
        label,
        start_state,
        waypoint_world,
    ):
        if not self.cart.wait_for_service(timeout_sec=5.0):
            raise RuntimeError(f"{CART_SERVICE} unavailable")

        attempts = []

        for max_step in MAX_STEPS_M:
            req = GetCartesianPath.Request()
            req.header = Header()
            req.header.stamp = self.get_clock().now().to_msg()
            req.header.frame_id = "world"
            req.start_state = start_state
            req.group_name = GROUP_NAME
            req.link_name = TCP_LINK
            req.waypoints = [copy_pose(waypoint_world)]
            req.max_step = float(max_step)
            req.jump_threshold = 0.0
            req.avoid_collisions = True

            res = self.wait_future(self.cart.call_async(req), 12.0)

            code = int(res.error_code.val)
            fraction = float(res.fraction)
            points = len(res.solution.joint_trajectory.points)

            attempts.append(
                f"{max_step*1000:.2f}mm:"
                f"code={code},fraction={fraction:.3f},points={points}"
            )

            print(
                f"[{label}] max_step={max_step*1000:.2f}mm "
                f"code={code} fraction={fraction:.3f} points={points}"
            )

            if (
                code == MOVEIT_SUCCESS
                and fraction >= FRACTION_MIN
                and points > 0
            ):
                m = quality_metrics(start_state, res.solution)
                print(
                    f"[{label}] QUALITY "
                    f"segment={m['worst_segment_deg']:.2f}deg "
                    f"excursion={m['worst_excursion_deg']:.2f}deg "
                    f"total={m['total_travel_deg']:.2f}deg"
                )
                return res.solution, fraction, m

        raise RuntimeError(
            f"{label}: incomplete: " + " | ".join(attempts)
        )

    def supervisor_plan(self, lift_b, rpy):
        if not self.plan.wait_for_service(timeout_sec=5.0):
            raise RuntimeError(f"{PLAN_SERVICE} unavailable")

        req = MotionPlan.Request()
        req.request_id = "V2-CART-GRASP-LIFT-15MM-PLAN-ONLY"
        req.owner = "TEST"
        req.step_name = "grasp_to_lift_15mm"
        req.target_type = "MOVEL"
        req.target_values = [
            lift_b[0] * 1000.0,
            lift_b[1] * 1000.0,
            lift_b[2] * 1000.0,
            rpy[0],
            rpy[1],
            rpy[2],
        ]
        req.path_mode = "CARTESIAN_Z"
        req.speed_percent = 5.0
        req.lock_orientation = True

        res = self.wait_future(self.plan.call_async(req), 45.0)

        print()
        print("===== V2 SUPERVISOR CARTESIAN PLAN =====")
        print("success    =", res.success)
        print("request_id =", res.request_id)
        print("message    =", res.message)

        return res

    def run(self):
        print("============================================================")
        print("DATN V2 - WORLD-FRAME CARTESIAN PLAN-ONLY TEST")
        print("NO EXECUTION SERVICE/ACTION WILL BE CALLED")
        print("============================================================")

        current_state = self.get_current_state()
        base_world, grasp_world = self.fk_world(current_state)

        (
            grasp_b,
            approach_b,
            lift_b,
            rpy_b,
            R_w_t,
        ) = self.target_in_base(
            base_world,
            grasp_world,
            RETREAT_MM / 1000.0,
        )

        print(
            "GRASP base xyz [mm] = "
            f"[{grasp_b[0]*1000:.3f}, "
            f"{grasp_b[1]*1000:.3f}, "
            f"{grasp_b[2]*1000:.3f}]"
        )
        print(
            "tool +Z in base = "
            f"[{approach_b[0]:.6f}, "
            f"{approach_b[1]:.6f}, "
            f"{approach_b[2]:.6f}]"
        )
        print(
            "LIFT/PRE base xyz [mm] = "
            f"[{lift_b[0]*1000:.3f}, "
            f"{lift_b[1]*1000:.3f}, "
            f"{lift_b[2]*1000:.3f}]"
        )
        print(
            "orientation base RPY [deg] = "
            f"[{rpy_b[0]:.3f}, {rpy_b[1]:.3f}, {rpy_b[2]:.3f}]"
        )
        print()

        # Build the same retreat target directly in world coordinates.
        tool_z_world = [
            R_w_t[0][2],
            R_w_t[1][2],
            R_w_t[2][2],
        ]

        lift_world = copy_pose(grasp_world)
        d = RETREAT_MM / 1000.0
        lift_world.position.x -= tool_z_world[0] * d
        lift_world.position.y -= tool_z_world[1] * d
        lift_world.position.z -= tool_z_world[2] * d

        # B1: direct world GRASP -> LIFT.
        traj_up, frac_up, m_up = self.direct_cartesian(
            "DIRECT_GRASP_TO_LIFT",
            current_state,
            lift_world,
        )

        # B2: hypothetical world PRE -> GRASP, using endpoint of B1.
        lift_state = final_robot_state(traj_up)
        traj_down, frac_down, m_down = self.direct_cartesian(
            "DIRECT_PRE_TO_GRASP",
            lift_state,
            grasp_world,
        )

        # A: actual V2 backend path from current state, still PLAN ONLY.
        supervisor = self.supervisor_plan(lift_b, rpy_b)

        direct_up_ok = (
            frac_up >= FRACTION_MIN and quality_ok(m_up)
        )
        direct_down_ok = (
            frac_down >= FRACTION_MIN and quality_ok(m_down)
        )

        print()
        print("============================================================")
        print("FINAL RESULT")
        print("============================================================")
        print(
            "DIRECT GRASP->LIFT : "
            + ("PASS" if direct_up_ok else "FAIL")
        )
        print(
            "DIRECT PRE->GRASP  : "
            + ("PASS" if direct_down_ok else "FAIL")
        )
        print(
            "V2 SUPERVISOR      : "
            + ("PASS" if supervisor.success else "FAIL")
        )
        print("EXECUTION           : DISABLED")

        if direct_up_ok and direct_down_ok and supervisor.success:
            print(
                "[PASS] PRE->GRASP and GRASP->LIFT Cartesian "
                "planning validated."
            )
            return 0

        print("[FAIL] At least one Cartesian validation failed.")
        return 2


def main():
    rclpy.init()
    node = TestNode()
    try:
        return node.run()
    except Exception as exc:
        print(f"[ERROR] {exc}")
        return 1
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
