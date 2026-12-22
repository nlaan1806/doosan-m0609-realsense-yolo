#!/usr/bin/env python3
"""
DATN V2 - PLAN-ONLY Cartesian validation.

Purpose:
  1) Read the current simulated robot state.
  2) Treat the current TCP pose as GRASP.
  3) Compute a 15 mm retreat along -tool-Z: GRASP -> LIFT/PRE.
  4) Use the planned endpoint as a hypothetical start state.
  5) Plan the reverse segment PRE -> GRASP.
  6) Validate Cartesian fraction and joint-motion quality for both segments.

IMPORTANT:
  - This script never calls execute_trajectory.
  - Robot/Gazebo state is not changed.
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


BASE_LINK = "base_link"
TCP_LINK = "gripper_tcp"
JOINT_TOPIC = "/sim01/gz/joint_states"
FK_SERVICE = "/compute_fk"
CART_SERVICE = "/compute_cartesian_path"
GROUP_NAME = "manipulator"
ARM_NAMES = [f"joint_{i}" for i in range(1, 7)]

RETREAT_MM = 15.0
MOVEIT_SUCCESS = 1
FRACTION_MIN = 0.995
MAX_STEPS_M = (0.005, 0.0025, 0.001, 0.0005, 0.00025)

# Same Cartesian motion-quality envelope used by V2 motion_supervisor.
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


def matrix_to_quat(R):
    trace = R[0][0] + R[1][1] + R[2][2]
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2][1] - R[1][2]) / s
        y = (R[0][2] - R[2][0]) / s
        z = (R[1][0] - R[0][1]) / s
    elif R[0][0] > R[1][1] and R[0][0] > R[2][2]:
        s = math.sqrt(1.0 + R[0][0] - R[1][1] - R[2][2]) * 2.0
        w = (R[2][1] - R[1][2]) / s
        x = 0.25 * s
        y = (R[0][1] + R[1][0]) / s
        z = (R[0][2] + R[2][0]) / s
    elif R[1][1] > R[2][2]:
        s = math.sqrt(1.0 + R[1][1] - R[0][0] - R[2][2]) * 2.0
        w = (R[0][2] - R[2][0]) / s
        x = (R[0][1] + R[1][0]) / s
        y = 0.25 * s
        z = (R[1][2] + R[2][1]) / s
    else:
        s = math.sqrt(1.0 + R[2][2] - R[0][0] - R[1][1]) * 2.0
        w = (R[1][0] - R[0][1]) / s
        x = (R[0][2] + R[2][0]) / s
        y = (R[1][2] + R[2][1]) / s
        z = 0.25 * s

    n = math.sqrt(x*x + y*y + z*z + w*w)
    return x/n, y/n, z/n, w/n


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


def pose_in_base(base_pose, tcp_pose):
    bp = base_pose.pose.position
    bq = base_pose.pose.orientation
    tp = tcp_pose.pose.position
    tq = tcp_pose.pose.orientation

    R_w_b = quat_to_matrix(bq.x, bq.y, bq.z, bq.w)
    R_w_t = quat_to_matrix(tq.x, tq.y, tq.z, tq.w)

    p_w = [tp.x - bp.x, tp.y - bp.y, tp.z - bp.z]
    p_b = mat_t_vec(R_w_b, p_w)
    R_b_t = mat_t_mat(R_w_b, R_w_t)
    qx, qy, qz, qw = matrix_to_quat(R_b_t)

    out = Pose()
    out.position.x = p_b[0]
    out.position.y = p_b[1]
    out.position.z = p_b[2]
    out.orientation.x = qx
    out.orientation.y = qy
    out.orientation.z = qz
    out.orientation.w = qw
    return out, R_b_t


def joint_map(names, values):
    return {str(n): float(v) for n, v in zip(names, values)}


def ordered_start_for_trajectory(start_state, trajectory_names):
    d = joint_map(start_state.joint_state.name, start_state.joint_state.position)
    missing = [n for n in trajectory_names if n not in d]
    if missing:
        raise RuntimeError(f"start state missing trajectory joints: {missing}")
    return [d[n] for n in trajectory_names]


def quality_metrics(start_state, trajectory):
    jt = trajectory.joint_trajectory
    names = list(jt.joint_names)
    points = list(jt.points)
    if not names or not points:
        raise RuntimeError("empty Cartesian trajectory")

    start = ordered_start_for_trajectory(start_state, names)
    prev = list(start)

    cumulative = [0.0] * len(names)
    max_segment = [0.0] * len(names)
    max_excursion = [0.0] * len(names)

    for point in points:
        cur = [float(v) for v in point.positions]
        if len(cur) != len(names):
            raise RuntimeError("trajectory point size mismatch")
        for i, value in enumerate(cur):
            segment = abs(value - prev[i])
            excursion = abs(value - start[i])
            cumulative[i] += segment
            max_segment[i] = max(max_segment[i], segment)
            max_excursion[i] = max(max_excursion[i], excursion)
        prev = cur

    worst_segment = max(max_segment)
    worst_excursion = max(max_excursion)
    total = sum(cumulative)

    return {
        "names": names,
        "points": len(points),
        "worst_segment_deg": math.degrees(worst_segment),
        "worst_excursion_deg": math.degrees(worst_excursion),
        "total_travel_deg": math.degrees(total),
    }


def quality_ok(m):
    return (
        m["worst_segment_deg"] <= MAX_SEGMENT_DEG
        and m["worst_excursion_deg"] <= MAX_EXCURSION_DEG
        and m["total_travel_deg"] <= MAX_TOTAL_TRAVEL_DEG
    )


def final_robot_state(start_state, trajectory):
    jt = trajectory.joint_trajectory
    names = list(jt.joint_names)
    final_positions = list(jt.points[-1].positions)

    out = RobotState()
    out.joint_state.name = list(names)
    out.joint_state.position = [float(v) for v in final_positions]
    out.joint_state.velocity = [0.0] * len(names)
    out.joint_state.effort = [0.0] * len(names)
    out.is_diff = False
    return out


class CartesianPlanOnlyTest(Node):
    def __init__(self):
        super().__init__("datn_v2_cartesian_pre_grasp_lift_plan_only")
        self.latest_joints = None

        self.create_subscription(
            JointState,
            JOINT_TOPIC,
            self._joint_cb,
            20,
        )

        self.fk = self.create_client(GetPositionFK, FK_SERVICE)
        self.cart = self.create_client(GetCartesianPath, CART_SERVICE)

    def _joint_cb(self, msg):
        d = joint_map(msg.name, msg.position)
        if all(n in d for n in ARM_NAMES):
            state = RobotState()
            state.joint_state.name = list(ARM_NAMES)
            state.joint_state.position = [d[n] for n in ARM_NAMES]
            state.joint_state.velocity = [0.0] * 6
            state.joint_state.effort = [0.0] * 6
            state.is_diff = False
            self.latest_joints = state

    def wait_future(self, future, timeout_s):
        deadline = time.monotonic() + timeout_s
        while rclpy.ok() and not future.done():
            if time.monotonic() >= deadline:
                raise TimeoutError(f"ROS service timeout after {timeout_s:.1f}s")
            rclpy.spin_once(self, timeout_sec=0.1)
        res = future.result()
        if res is None:
            raise RuntimeError("service returned no response")
        return res

    def current_state(self):
        deadline = time.monotonic() + 5.0
        while rclpy.ok() and time.monotonic() < deadline:
            if self.latest_joints is not None:
                return self.latest_joints
            rclpy.spin_once(self, timeout_sec=0.1)
        raise RuntimeError(f"no arm state from {JOINT_TOPIC}")

    def current_grasp_pose(self, state):
        if not self.fk.wait_for_service(timeout_sec=5.0):
            raise RuntimeError(f"{FK_SERVICE} unavailable")

        req = GetPositionFK.Request()
        req.header = Header()
        req.header.stamp = self.get_clock().now().to_msg()
        req.header.frame_id = "world"
        req.fk_link_names = [BASE_LINK, TCP_LINK]
        req.robot_state = state

        res = self.wait_future(self.fk.call_async(req), 10.0)
        if int(res.error_code.val) != MOVEIT_SUCCESS or len(res.pose_stamped) < 2:
            raise RuntimeError(
                f"FK failed code={int(res.error_code.val)} "
                f"poses={len(res.pose_stamped)}"
            )

        return pose_in_base(res.pose_stamped[0], res.pose_stamped[1])

    def cartesian(self, label, start_state, waypoint):
        if not self.cart.wait_for_service(timeout_sec=5.0):
            raise RuntimeError(f"{CART_SERVICE} unavailable")

        attempts = []

        for max_step in MAX_STEPS_M:
            req = GetCartesianPath.Request()
            req.header = Header()
            req.header.stamp = self.get_clock().now().to_msg()
            req.header.frame_id = BASE_LINK
            req.start_state = start_state
            req.group_name = GROUP_NAME
            req.link_name = TCP_LINK
            req.waypoints = [waypoint]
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
                f"[{label}] max_step={max_step*1000:.2f} mm "
                f"code={code} fraction={fraction:.3f} points={points}"
            )

            if code == MOVEIT_SUCCESS and fraction >= FRACTION_MIN and points > 0:
                m = quality_metrics(start_state, res.solution)
                print(
                    f"[{label}] QUALITY "
                    f"segment={m['worst_segment_deg']:.2f}deg "
                    f"excursion={m['worst_excursion_deg']:.2f}deg "
                    f"total={m['total_travel_deg']:.2f}deg"
                )
                return res.solution, fraction, m

        raise RuntimeError(
            f"{label}: incomplete Cartesian path: " + " | ".join(attempts)
        )

    def run(self):
        print("============================================================")
        print("DATN V2 - PRE <-> GRASP / LIFT CARTESIAN PLAN-ONLY")
        print("NO EXECUTION. ROBOT STATE WILL NOT CHANGE.")
        print("============================================================")

        grasp_state = self.current_state()
        grasp_pose, R_b_t = self.current_grasp_pose(grasp_state)

        # Project's grasp approach axis = tool +Z.
        approach = [
            R_b_t[0][2],
            R_b_t[1][2],
            R_b_t[2][2],
        ]

        d = RETREAT_MM / 1000.0

        lift_pose = Pose()
        lift_pose.position.x = grasp_pose.position.x - approach[0] * d
        lift_pose.position.y = grasp_pose.position.y - approach[1] * d
        lift_pose.position.z = grasp_pose.position.z - approach[2] * d
        lift_pose.orientation = grasp_pose.orientation

        print(
            "GRASP xyz [mm] = "
            f"[{grasp_pose.position.x*1000:.3f}, "
            f"{grasp_pose.position.y*1000:.3f}, "
            f"{grasp_pose.position.z*1000:.3f}]"
        )
        print(
            "tool +Z / approach = "
            f"[{approach[0]:.6f}, {approach[1]:.6f}, {approach[2]:.6f}]"
        )
        print(
            "PRE/LIFT xyz [mm] = "
            f"[{lift_pose.position.x*1000:.3f}, "
            f"{lift_pose.position.y*1000:.3f}, "
            f"{lift_pose.position.z*1000:.3f}]"
        )
        print(f"retreat distance = {RETREAT_MM:.1f} mm")
        print()

        # Segment A: actual current GRASP -> hypothetical LIFT/PRE.
        traj_up, frac_up, m_up = self.cartesian(
            "GRASP_TO_LIFT",
            grasp_state,
            lift_pose,
        )
        lift_state = final_robot_state(grasp_state, traj_up)

        # Segment B: hypothetical PRE/LIFT -> GRASP, using the endpoint state
        # from Segment A.  Still PLAN ONLY; nothing was executed.
        traj_down, frac_down, m_down = self.cartesian(
            "PRE_TO_GRASP",
            lift_state,
            grasp_pose,
        )

        pass_up = frac_up >= FRACTION_MIN and quality_ok(m_up)
        pass_down = frac_down >= FRACTION_MIN and quality_ok(m_down)

        print()
        print("============================================================")
        print("RESULT")
        print("============================================================")
        print(
            f"GRASP_TO_LIFT = {'PASS' if pass_up else 'FAIL'} "
            f"fraction={frac_up:.3f}"
        )
        print(
            f"PRE_TO_GRASP  = {'PASS' if pass_down else 'FAIL'} "
            f"fraction={frac_down:.3f}"
        )
        print("EXECUTION      = DISABLED")

        if pass_up and pass_down:
            print("[PASS] Cartesian PRE/GRASP/LIFT geometry is plan-valid.")
            return 0

        print("[FAIL] At least one Cartesian segment violates quality limits.")
        return 2


def main():
    rclpy.init()
    node = CartesianPlanOnlyTest()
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
