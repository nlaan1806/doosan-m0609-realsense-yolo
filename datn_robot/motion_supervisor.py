# DATN V2 NATIVE MOTION BACKEND
# Migrated from the previously validated legacy runtime.
# Service API intentionally preserved for V2 clients.
# Migration stamp: 20260906-115058

#!/usr/bin/env python3
"""
M0609 CLEAN MOVEIT SUPERVISOR V9 - SIMULATION ONLY

Uses the interfaces that are actually present in this project:
  /move_action               moveit_msgs/action/MoveGroup
  /compute_cartesian_path    moveit_msgs/srv/GetCartesianPath
  /execute_trajectory        moveit_msgs/action/ExecuteTrajectory

No dependency on /compute_ik or /plan_kinematic_path.

Motion policies:
  JOINT       -> MoveGroup action with joint goal
  FREE_TCP    -> MoveGroup action with TCP pose goal and CURRENT start state
  CARTESIAN_Z -> GetCartesianPath from CURRENT state to target TCP

This node intentionally has NO real-robot command path.
"""

import math
import threading
import time
from copy import deepcopy

from moveit_msgs.srv import GetPositionFK
from moveit_msgs.srv import GetPositionIK
from builtin_interfaces.msg import Duration as BuiltinDuration
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor

from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, String
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory

from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import (
    BoundingVolume,
    Constraints,
    JointConstraint,
    MoveItErrorCodes,
    OrientationConstraint,
    PositionConstraint,
    RobotState,
)
from moveit_msgs.srv import GetCartesianPath
from robot_supervisor.srv import MotionExecute, MotionPlan
from shape_msgs.msg import SolidPrimitive


ARM_NAMES = [f"joint_{i}" for i in range(1, 7)]
MOVEIT_SUCCESS = 1


class CleanMoveItSupervisor(Node):
    def __init__(self):
        super().__init__("datn_v2_motion_supervisor")
        self.cb = ReentrantCallbackGroup()
        self.lock = threading.RLock()
        self.motion_request_lock = threading.Lock()

        self.group_name = "manipulator"
        self.base_frame = "base_link"
        self.tip_link = "gripper_tcp"

        self.current_joints = None
        self.current_joint_stamp = 0.0

        self.target_pose = None
        self.target_joints = None
        self.target_kind = None
        self.path_mode = "FREE_TCP"
        self.speed_percent = 30.0

        self.cached_trajectory = None
        self.cached_plan_kind = None
        self.cached_target_version = -1
        self.cached_request_id = ""
        self.cached_owner = ""
        self.cached_step_name = ""
        self.cached_target_type = ""
        self.last_cartesian_fraction = None
        self.target_version = 0
        self.active_execute_goal = None

        self.status_pub = self.create_publisher(
            String, "/clean_supervisor/status", 10)
        self.planned_trajectory_pub = self.create_publisher(
            JointTrajectory, "/clean_supervisor/planned_trajectory", 10)

        self.create_subscription(
            JointState,
            "/sim01/gz/joint_states",
            self.on_joint_states,
            20,
            callback_group=self.cb,
        )
        self.create_subscription(
            PoseStamped,
            "/supervisor/target_pose",
            self.on_target_pose,
            10,
            callback_group=self.cb,
        )
        self.create_subscription(
            JointState,
            "/supervisor/target_joints",
            self.on_target_joints,
            10,
            callback_group=self.cb,
        )
        self.create_subscription(
            String,
            "/clean_supervisor/path_mode",
            self.on_path_mode,
            10,
            callback_group=self.cb,
        )
        self.create_subscription(
            Float64,
            "/supervisor/speed_percent",
            self.on_speed,
            10,
            callback_group=self.cb,
        )

        self.move_action = ActionClient(
            self, MoveGroup, "/move_action", callback_group=self.cb)
        self.cart_client = self.create_client(
            GetCartesianPath,
            "/compute_cartesian_path",
            callback_group=self.cb,
        )
        self.execute_action = ActionClient(
            self,
            ExecuteTrajectory,
            "/execute_trajectory",
            callback_group=self.cb,
        )

        self.create_service(
            Trigger,
            "/clean_supervisor/plan",
            self.on_plan_service,
            callback_group=self.cb,
        )
        self.create_service(
            MotionPlan,
            "/clean_supervisor/plan_motion",
            self.on_plan_motion_service,
            callback_group=self.cb,
        )
        self.create_service(
            Trigger,
            "/clean_supervisor/execute",
            self.on_execute_service,
            callback_group=self.cb,
        )
        self.create_service(
            MotionExecute,
            "/clean_supervisor/execute_motion",
            self.on_execute_motion_service,
            callback_group=self.cb,
        )
        self.create_service(
            Trigger,
            "/clean_supervisor/stop",
            self.on_stop_service,
            callback_group=self.cb,
        )

        self.create_timer(
            1.0, self.publish_health, callback_group=self.cb)

        self.get_logger().info(
            "V9 clean supervisor started (SIMULATION ONLY): "
            "/move_action + /compute_cartesian_path + /execute_trajectory")

    # ---------- state ----------
    def publish_cached_trajectory(self):
        with self.lock:
            trajectory = deepcopy(self.cached_trajectory)
            request_id = self.cached_request_id
        if trajectory is None:
            return
        msg = deepcopy(trajectory.joint_trajectory)
        self.planned_trajectory_pub.publish(msg)
        self.get_logger().info(
            "[PLAN TOPIC] "
            f"request_id={request_id} points={len(msg.points)} "
            "topic=/clean_supervisor/planned_trajectory")

    def on_joint_states(self, msg: JointState):
        mapping = dict(zip(msg.name, msg.position))
        if not all(name in mapping for name in ARM_NAMES):
            return
        with self.lock:
            self.current_joints = [float(mapping[n]) for n in ARM_NAMES]
            self.current_joint_stamp = time.monotonic()

    def on_target_pose(self, msg: PoseStamped):
        with self.lock:
            self.target_pose = deepcopy(msg)
            self.target_kind = "POSE"
            self.target_version += 1
            # Do not clear the cache here.  A target can arrive concurrently
            # with a plan callback.  Cache validity is checked by version.

    def on_target_joints(self, msg: JointState):
        mapping = dict(zip(msg.name, msg.position))
        if not all(name in mapping for name in ARM_NAMES):
            self.get_logger().error(
                "Target joints must contain joint_1..joint_6")
            return
        with self.lock:
            self.target_joints = [float(mapping[n]) for n in ARM_NAMES]
            self.target_kind = "JOINT"
            self.path_mode = "JOINT"
            self.target_version += 1
            # Cache validity is checked by target_version.

    def on_path_mode(self, msg: String):
        mode = str(msg.data).strip().upper()
        if mode in ("FREE", "FREE_TCP"):
            mode = "FREE_TCP"
        elif mode == "CARTESIAN_XY":
            mode = "CARTESIAN_XY"
        elif mode in ("CARTESIAN", "CARTESIAN_Z"):
            mode = "CARTESIAN_Z"
        elif mode != "JOINT":
            mode = "FREE_TCP"
        with self.lock:
            self.path_mode = mode

    def on_speed(self, msg: Float64):
        with self.lock:
            self.speed_percent = max(
                1.0, min(100.0, float(msg.data)))

    def publish_status(self, value: str):
        msg = String()
        msg.data = value
        self.status_pub.publish(msg)

    def publish_health(self):
        with self.lock:
            joints_fresh = (
                self.current_joints is not None
                and time.monotonic() - self.current_joint_stamp < 2.0
            )
        move_ready = self.move_action.server_is_ready()
        cart_ready = self.cart_client.service_is_ready()
        exec_ready = self.execute_action.server_is_ready()
        ready = joints_fresh and move_ready and cart_ready and exec_ready
        if ready:
            self.publish_status("READY")
        else:
            missing = []
            if not joints_fresh:
                missing.append("joint_states")
            if not move_ready:
                missing.append("move_action")
            if not cart_ready:
                missing.append("cartesian")
            if not exec_ready:
                missing.append("execute")
            self.publish_status("WAITING:" + ",".join(missing))

    def robot_state_from_current(self):
        with self.lock:
            if (
                self.current_joints is None
                or time.monotonic() - self.current_joint_stamp > 2.0
            ):
                raise RuntimeError(
                    "No fresh /sim01/gz/joint_states")
            joints = list(self.current_joints)

        state = RobotState()
        state.joint_state.name = list(ARM_NAMES)
        state.joint_state.position = joints
        state.joint_state.velocity = [0.0] * 6
        state.joint_state.effort = [0.0] * 6
        state.is_diff = False
        return state

    @staticmethod
    def wait_future(future, timeout=10.0):
        event = threading.Event()
        future.add_done_callback(lambda _: event.set())
        if not event.wait(timeout):
            raise TimeoutError(
                f"ROS request timeout after {timeout:.1f}s")
        exc = future.exception()
        if exc is not None:
            raise exc
        return future.result()

    # ---------- constraints ----------
    @staticmethod
    def joint_constraints(values):
        out = Constraints()
        out.name = "joint_goal"
        for name, value in zip(ARM_NAMES, values):
            c = JointConstraint()
            c.joint_name = name
            c.position = float(value)
            c.tolerance_above = 0.002
            c.tolerance_below = 0.002
            c.weight = 1.0
            out.joint_constraints.append(c)
        return out

    def pose_constraints(self, pose: PoseStamped):
        out = Constraints()
        out.name = "tcp_pose_goal"

        # Practical goal region for simulation.  The previous 2 mm / 1 deg
        # constraint was unnecessarily strict and could leave OMPL with no
        # valid goal samples even when the taught TCP pose was physically
        # reachable.
        pos = PositionConstraint()
        pos.header = deepcopy(pose.header)
        pos.link_name = self.tip_link
        pos.weight = 1.0

        primitive = SolidPrimitive()
        primitive.type = SolidPrimitive.SPHERE
        primitive.dimensions = [0.005]

        volume = BoundingVolume()
        volume.primitives = [primitive]
        volume.primitive_poses = [deepcopy(pose.pose)]
        # Primitive orientation is irrelevant for a sphere.
        volume.primitive_poses[0].orientation.w = 1.0
        volume.primitive_poses[0].orientation.x = 0.0
        volume.primitive_poses[0].orientation.y = 0.0
        volume.primitive_poses[0].orientation.z = 0.0
        pos.constraint_region = volume

        ori = OrientationConstraint()
        ori.header = deepcopy(pose.header)
        ori.link_name = self.tip_link
        ori.orientation = deepcopy(pose.pose.orientation)
        ori.absolute_x_axis_tolerance = math.radians(5.0)
        ori.absolute_y_axis_tolerance = math.radians(5.0)
        ori.absolute_z_axis_tolerance = math.radians(5.0)
        ori.weight = 1.0

        out.position_constraints.append(pos)
        out.orientation_constraints.append(ori)
        return out

    # ---------- FREE/JOIN MoveGroup action ----------
    def request_movegroup_plan(
            self, constraints, label, *,
            num_planning_attempts=8,
            allowed_planning_time=5.0,
            start_state=None):
        if not self.move_action.wait_for_server(timeout_sec=3.0):
            raise RuntimeError("/move_action unavailable")

        if start_state is None:
            start_state = self.robot_state_from_current()
        else:
            start_state = deepcopy(start_state)
        with self.lock:
            scale = max(
                0.02, min(1.0, self.speed_percent / 100.0))

        goal = MoveGroup.Goal()
        goal.request.group_name = self.group_name
        goal.request.start_state = start_state
        goal.request.goal_constraints = [constraints]

        # Explicit workspace prevents the planning request from depending on
        # MoveIt's fallback workspace defaults.
        goal.request.workspace_parameters.header.frame_id = self.base_frame
        goal.request.workspace_parameters.min_corner.x = -2.0
        goal.request.workspace_parameters.min_corner.y = -2.0
        goal.request.workspace_parameters.min_corner.z = -0.5
        goal.request.workspace_parameters.max_corner.x = 2.0
        goal.request.workspace_parameters.max_corner.y = 2.0
        goal.request.workspace_parameters.max_corner.z = 2.5
        goal.request.num_planning_attempts = max(
            1, int(num_planning_attempts))
        goal.request.allowed_planning_time = max(
            0.5, float(allowed_planning_time))
        goal.request.max_velocity_scaling_factor = scale
        goal.request.max_acceleration_scaling_factor = max(
            0.02, min(0.8, scale))

        # PLAN ONLY: execution happens later through /execute_trajectory.
        goal.planning_options.plan_only = True
        goal.planning_options.look_around = False
        goal.planning_options.replan = False

        # Treat the empty PlanningScene inside PlanningOptions as a DIFF of the
        # live monitored scene, never as a replacement scene.
        goal.planning_options.planning_scene_diff.is_diff = True
        goal.planning_options.planning_scene_diff.robot_state.is_diff = True

        self.get_logger().info(f"{label}: sending PLAN-ONLY goal to /move_action")
        try:
            sent = self.wait_future(
                self.move_action.send_goal_async(goal), timeout=15.0)
        except TimeoutError as exc:
            raise RuntimeError(
                f"{label}: /move_action did not acknowledge goal within 15 s") from exc
        if not sent.accepted:
            raise RuntimeError(f"{label}: /move_action goal rejected")

        self.get_logger().info(f"{label}: goal accepted; waiting for MoveIt planning result")
        try:
            wrapped = self.wait_future(
                sent.get_result_async(), timeout=30.0)
        except TimeoutError as exc:
            raise RuntimeError(
                f"{label}: MoveIt planning did not finish within 30 s") from exc
        result = wrapped.result
        code = int(result.error_code.val)
        if code != MOVEIT_SUCCESS:
            if code == 99999:
                raise RuntimeError(
                    f"{label}: MoveGroup generic FAILURE (99999). "
                    "Goal pose could not be sampled/planned from the current state.")
            raise RuntimeError(
                f"{label}: MoveGroup planning failed code={code}")

        trajectory = result.planned_trajectory
        points = trajectory.joint_trajectory.points
        if not points:
            raise RuntimeError(
                f"{label}: MoveGroup returned empty trajectory")

        # Report total joint travel for diagnosis.
        previous = list(start_state.joint_state.position)
        cost = 0.0
        for point in points:
            positions = list(point.positions)
            if len(positions) >= 6:
                cost += sum(
                    abs(b - a)
                    for a, b in zip(previous[:6], positions[:6])
                )
                previous = positions

        self.get_logger().info(
            f"{label}: points={len(points)}, "
            f"total joint travel≈{math.degrees(cost):.1f} deg")
        return trajectory

    # DATN_V2_CLOSEST_BRANCH_PLANNER_V1
    @staticmethod
    def _trajectory_joint_metrics(trajectory, start_joints):
        jt = trajectory.joint_trajectory
        names = list(jt.joint_names)
        points = list(jt.points)
        if not names or not points:
            raise RuntimeError(
                "Closest-branch scoring received empty trajectory")

        n = len(names)
        start = [float(v) for v in list(start_joints)[:n]]
        if len(start) != n:
            raise RuntimeError(
                "Closest-branch scoring start-state size mismatch")

        previous = list(start)
        total_travel = 0.0
        worst_segment = 0.0
        worst_excursion = 0.0

        for point_index, point in enumerate(points):
            current = [float(v) for v in point.positions]
            if len(current) != n:
                raise RuntimeError(
                    "Closest-branch scoring trajectory size mismatch "
                    f"at point {point_index}")

            for origin, before, value in zip(
                    start, previous, current):
                if not math.isfinite(value):
                    raise RuntimeError(
                        "Closest-branch scoring found non-finite joint")
                segment = abs(value - before)
                excursion = abs(value - origin)
                total_travel += segment
                worst_segment = max(worst_segment, segment)
                worst_excursion = max(worst_excursion, excursion)
            previous = current

        final = [float(v) for v in points[-1].positions]
        final_sum = sum(
            abs(value - origin)
            for origin, value in zip(start, final)
        )
        final_max = max(
            abs(value - origin)
            for origin, value in zip(start, final)
        )
        return {
            "total_travel": total_travel,
            "worst_segment": worst_segment,
            "worst_excursion": worst_excursion,
            "final_sum": final_sum,
            "final_max": final_max,
            "points": len(points),
        }


    # DATN_V2_CLEAN_MOVEIT_V1
    # DATN_V2_EXPLICIT_MOVEJ_MOVEL_V1
    def _exact_ik_joint_solution(
            self,
            pose,
            seed_state,
            label="MOVEJ_TCP_EXACT_IK"):
        """
        Solve the requested TCP pose exactly through /compute_ik.

        No custom angular/travel restriction is applied here.
        MoveIt/KDL joint limits and collision checking remain authoritative.
        """
        if not hasattr(self, "_movej_ik_client"):
            self._movej_ik_client = self.create_client(
                GetPositionIK,
                "/compute_ik",
                callback_group=self.cb,
            )

        client = self._movej_ik_client

        if not client.wait_for_service(timeout_sec=3.0):
            raise RuntimeError(
                f"{label}: /compute_ik unavailable"
            )

        request = GetPositionIK.Request()
        ik = request.ik_request

        ik.group_name = self.group_name
        ik.robot_state = deepcopy(seed_state)
        ik.ik_link_name = self.tip_link
        ik.pose_stamped = deepcopy(pose)
        ik.avoid_collisions = True

        ik.timeout.sec = 2
        ik.timeout.nanosec = 0

        if hasattr(ik, "attempts"):
            ik.attempts = 8

        response = self.wait_future(
            client.call_async(request),
            timeout=8.0,
        )

        code = int(response.error_code.val)

        if code != MOVEIT_SUCCESS:
            raise RuntimeError(
                f"{label}: exact IK failed code={code}"
            )

        mapping = dict(zip(
            response.solution.joint_state.name,
            response.solution.joint_state.position,
        ))

        missing = [
            name for name in ARM_NAMES
            if name not in mapping
        ]

        if missing:
            raise RuntimeError(
                f"{label}: IK solution missing joints {missing}"
            )

        solution = [
            float(mapping[name])
            for name in ARM_NAMES
        ]

        if not all(math.isfinite(v) for v in solution):
            raise RuntimeError(
                f"{label}: non-finite IK solution"
            )

        self.get_logger().info(
            "[MOVEJ EXACT IK] "
            + " ".join(
                f"{name}={math.degrees(value):.2f}deg"
                for name, value in zip(
                    ARM_NAMES,
                    solution,
                )
            )
        )

        return solution


    @staticmethod
    def _trajectory_end_as_robot_state(
            trajectory,
            template_state):
        jt = trajectory.joint_trajectory

        if not jt.joint_names or not jt.points:
            raise RuntimeError(
                "MOVEJ seed-search trajectory is empty"
            )

        mapping = dict(zip(
            jt.joint_names,
            jt.points[-1].positions,
        ))

        missing = [
            name for name in ARM_NAMES
            if name not in mapping
        ]

        if missing:
            raise RuntimeError(
                "MOVEJ seed-search trajectory missing joints: "
                + str(missing)
            )

        state = deepcopy(template_state)

        state.joint_state.name = list(ARM_NAMES)
        state.joint_state.position = [
            float(mapping[name])
            for name in ARM_NAMES
        ]
        state.joint_state.velocity = [0.0] * len(ARM_NAMES)
        state.joint_state.effort = [0.0] * len(ARM_NAMES)
        state.is_diff = False

        return state


    def plan_movej_tcp(self, pose):
        """
        Industrial MOVEJ to a TCP pose.

        1) Exact IK from current state.
        2) If KDL needs a better branch seed, use the old tolerant
           pose goal ONLY to discover a seed.
        3) Exact IK is mandatory after seed discovery.
        4) Final accepted trajectory is a JOINT-GOAL MoveIt plan.

        The 5 mm / 5 deg tolerant pose is never accepted as the
        final MOVEJ destination.
        """
        common_start = self.robot_state_from_current()

        try:
            solution = self._exact_ik_joint_solution(
                pose,
                common_start,
                "MOVEJ_TCP_CURRENT_SEED",
            )

        except Exception as first_exc:
            self.get_logger().warning(
                "[MOVEJ IK SEED SEARCH] "
                f"current-seed exact IK failed: "
                f"{type(first_exc).__name__}: {first_exc}"
            )

            # Existing 5 mm / 5 deg pose constraints are used here
            # strictly as an IK-branch seed search.
            seed_trajectory = self.request_movegroup_plan(
                self.pose_constraints(pose),
                "MOVEJ_TCP_SEED_SEARCH",
                num_planning_attempts=8,
                allowed_planning_time=5.0,
                start_state=common_start,
            )

            seed_state = self._trajectory_end_as_robot_state(
                seed_trajectory,
                common_start,
            )

            # Mandatory exact solve.  NO tolerant fallback.
            solution = self._exact_ik_joint_solution(
                pose,
                seed_state,
                "MOVEJ_TCP_REFINED_EXACT_IK",
            )

        trajectory = self.request_movegroup_plan(
            self.joint_constraints(solution),
            "MOVEJ",
            num_planning_attempts=8,
            allowed_planning_time=5.0,
            start_state=common_start,
        )

        return trajectory


    def plan_free_tcp(self, pose):
        """
        Legacy compatibility only.

        New DATN pick code must use:
            target_type=MOVEJ
            path_mode=MOVEJ_TCP

        This old function retains the previous tolerant pose-goal
        behavior for archived callers.
        """
        self.get_logger().warning(
            "[LEGACY FREE_TCP] tolerant pose-goal planner used"
        )

        return self.request_movegroup_plan(
            self.pose_constraints(pose),
            "FREE_TCP_LEGACY",
        )


    def plan_joint(self, values):
        return self.request_movegroup_plan(
            self.joint_constraints(values), "JOINT")

    # ---------- Cartesian ----------

    # DATN_V2_CARTESIAN_WORLD_FRAME_V1
    @staticmethod
    def _quat_multiply(q1, q2):
        x1, y1, z1, w1 = [float(v) for v in q1]
        x2, y2, z2, w2 = [float(v) for v in q2]
        return (
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2,
            w1*w2 - x1*x2 - y1*y2 - z1*z2,
        )

    @staticmethod
    def _quat_rotate(q, v):
        x, y, z, w = [float(a) for a in q]
        vx, vy, vz = [float(a) for a in v]

        norm = math.sqrt(x*x + y*y + z*z + w*w)
        if norm <= 1e-12:
            raise RuntimeError(
                "Cartesian frame conversion: zero quaternion"
            )

        x, y, z, w = x/norm, y/norm, z/norm, w/norm

        return (
            (1.0 - 2.0*(y*y + z*z))*vx
            + 2.0*(x*y - z*w)*vy
            + 2.0*(x*z + y*w)*vz,

            2.0*(x*y + z*w)*vx
            + (1.0 - 2.0*(x*x + z*z))*vy
            + 2.0*(y*z - x*w)*vz,

            2.0*(x*z - y*w)*vx
            + 2.0*(y*z + x*w)*vy
            + (1.0 - 2.0*(x*x + y*y))*vz,
        )

    def _cartesian_pose_in_world(self, pose, start_state):
        # Create lazily so this patch does not depend on __init__ formatting.
        if not hasattr(self, "_cartesian_fk_client"):
            self._cartesian_fk_client = self.create_client(
                GetPositionFK,
                "/compute_fk",
            )

        client = self._cartesian_fk_client

        if not client.wait_for_service(timeout_sec=3.0):
            raise RuntimeError(
                "/compute_fk unavailable for Cartesian frame conversion"
            )

        request = GetPositionFK.Request()
        request.header.frame_id = "world"
        request.header.stamp = self.get_clock().now().to_msg()
        request.fk_link_names = [self.base_frame]
        request.robot_state = deepcopy(start_state)

        response = self.wait_future(
            client.call_async(request),
            timeout=10.0,
        )

        code = int(response.error_code.val)
        poses = list(response.pose_stamped)

        if code != MOVEIT_SUCCESS or not poses:
            raise RuntimeError(
                "Cartesian frame conversion FK failed: "
                f"code={code}, poses={len(poses)}"
            )

        base_world = poses[0].pose

        qb = (
            base_world.orientation.x,
            base_world.orientation.y,
            base_world.orientation.z,
            base_world.orientation.w,
        )
        qt = (
            pose.pose.orientation.x,
            pose.pose.orientation.y,
            pose.pose.orientation.z,
            pose.pose.orientation.w,
        )

        rotated = self._quat_rotate(
            qb,
            (
                pose.pose.position.x,
                pose.pose.position.y,
                pose.pose.position.z,
            ),
        )
        q_world = self._quat_multiply(qb, qt)

        qn = math.sqrt(sum(v*v for v in q_world))
        if qn <= 1e-12:
            raise RuntimeError(
                "Cartesian frame conversion produced zero quaternion"
            )
        q_world = tuple(v / qn for v in q_world)

        out = deepcopy(pose)
        out.header.frame_id = "world"
        out.header.stamp = self.get_clock().now().to_msg()

        out.pose.position.x = base_world.position.x + rotated[0]
        out.pose.position.y = base_world.position.y + rotated[1]
        out.pose.position.z = base_world.position.z + rotated[2]

        out.pose.orientation.x = q_world[0]
        out.pose.orientation.y = q_world[1]
        out.pose.orientation.z = q_world[2]
        out.pose.orientation.w = q_world[3]

        self.get_logger().info(
            "[CARTESIAN FRAME] "
            "base_link target converted to world using /compute_fk"
        )

        return out

    def plan_cartesian(self, pose):
        if not self.cart_client.wait_for_service(timeout_sec=3.0):
            raise RuntimeError("/compute_cartesian_path unavailable")

        # Use one CURRENT robot state for all retries.  No motion occurs
        # during these planning attempts, so every candidate starts from
        # exactly the same robot configuration.
        start_state = self.robot_state_from_current()
        cartesian_pose = self._cartesian_pose_in_world(
            pose, start_state
        )

        # Adaptive Cartesian interpolation.
        #
        # Start with the original 5 mm resolution.  If MoveIt cannot reach
        # the complete target path, retry using finer interpolation rather
        # than executing an incomplete trajectory.
        max_steps = (0.005, 0.0025, 0.001, 0.0005, 0.00025)

        attempt_results = []

        for attempt_index, max_step in enumerate(max_steps, start=1):
            request = GetCartesianPath.Request()
            request.header.frame_id = cartesian_pose.header.frame_id
            request.header.stamp = self.get_clock().now().to_msg()
            request.start_state = deepcopy(start_state)
            request.group_name = self.group_name
            request.link_name = self.tip_link
            request.waypoints = [deepcopy(cartesian_pose.pose)]

            request.max_step = float(max_step)
            request.jump_threshold = 0.0

            # Never sacrifice collision safety just to improve fraction.
            request.avoid_collisions = True

            response = self.wait_future(
                self.cart_client.call_async(request),
                timeout=10.0
            )

            code = int(response.error_code.val)
            fraction = float(response.fraction)

            points = len(
                response.solution.joint_trajectory.points
            )

            attempt_results.append(
                f"{max_step * 1000.0:.1f}mm:"
                f"code={code},fraction={fraction:.3f},points={points}"
            )

            self.get_logger().info(
                f"{self.path_mode} Cartesian attempt "
                f"{attempt_index}/{len(max_steps)}: "
                f"max_step={max_step * 1000.0:.1f} mm, "
                f"code={code}, fraction={fraction:.3f}, "
                f"points={points}"
            )

            if (
                code == MOVEIT_SUCCESS
                and fraction >= 0.995
                and points > 0
            ):
                self.last_cartesian_fraction = fraction
                self.get_logger().info(
                    f"{self.path_mode} accepted: "
                    f"fraction={fraction:.3f}, "
                    f"max_step={max_step * 1000.0:.1f} mm, "
                    f"points={points}"
                )
                return response.solution

            self.get_logger().warning(
                f"{self.path_mode} retrying Cartesian path: "
                f"fraction={fraction:.3f}, "
                f"max_step={max_step * 1000.0:.1f} mm"
            )

        # IMPORTANT:
        # Never execute a partial Cartesian trajectory.
        raise RuntimeError(
            f"{self.path_mode} incomplete after Cartesian retries: "
            + " | ".join(attempt_results)
        )



    def _validate_motion_quality(
            self,
            trajectory,
            plan_kind,
            step_name):
        """
        Clean MoveIt validation.

        Deliberately NO custom joint-motion envelope.

        MoveIt is the authority for robot joint limits,
        collisions and path validity.

        This function only rejects malformed/non-finite
        trajectory data before it is cached.
        """

        if trajectory is None:
            raise RuntimeError(
                f"{step_name}: empty MoveIt trajectory"
            )

        jt = getattr(
            trajectory,
            "joint_trajectory",
            None,
        )

        if jt is None:
            raise RuntimeError(
                f"{step_name}: trajectory has no "
                "joint_trajectory"
            )

        names = list(
            getattr(jt, "joint_names", [])
        )

        points = list(
            getattr(jt, "points", [])
        )

        if not names or not points:
            raise RuntimeError(
                f"{step_name}: empty joint trajectory"
            )

        for point_index, point in enumerate(points):
            positions = list(point.positions)

            if len(positions) != len(names):
                raise RuntimeError(
                    f"{step_name}: joint size mismatch "
                    f"at trajectory point {point_index}"
                )

            for name, value in zip(
                    names,
                    positions):

                value = float(value)

                if not math.isfinite(value):
                    raise RuntimeError(
                        f"{step_name}: non-finite "
                        f"trajectory value on {name}"
                    )

        self.get_logger().info(
            "[CLEAN MOVEIT ACCEPT] "
            f"step={step_name} "
            f"kind={plan_kind} "
            f"points={len(points)} "
            "custom_joint_motion_limits=OFF"
        )

    @staticmethod
    def normalize_path_mode(mode, target_type):
        target_type = str(target_type).strip().upper()
        mode = str(mode).strip().upper()

        if target_type == "MOVEJ":
            # Joint target:
            #   values = [J1..J6] deg
            if mode in (
                    "",
                    "JOINT",
                    "MOVEJ_JOINT"):
                return "JOINT"

            # TCP pose target:
            #   values = [X,Y,Z,Rx,Ry,Rz]
            if mode in (
                    "TCP",
                    "TCP_POSE",
                    "POSE",
                    "MOVEJ_TCP",
                    "FREE",
                    "FREE_TCP"):
                return "MOVEJ_TCP"

            raise RuntimeError(
                f"MOVEJ does not support path_mode={mode!r}"
            )

        if target_type == "MOVEL":
            if mode in (
                    "",
                    "MOVEL",
                    "CARTESIAN",
                    "CARTESIAN_Z",
                    "CARTESIAN_XY"):
                return "MOVEL"

            # Keep old tools alive, but make the semantic mismatch visible.
            if mode in ("FREE", "FREE_TCP"):
                return "LEGACY_MOVEJ_TCP"

            raise RuntimeError(
                f"MOVEL does not support path_mode={mode!r}"
            )

        raise RuntimeError(
            f"unsupported target_type {target_type!r}; "
            "expected MOVEJ or MOVEL"
        )

    @staticmethod
    def pose_from_values(values):
        x, y, z, roll, pitch, yaw = [float(v) for v in values]
        cr = math.cos(math.radians(roll) / 2)
        sr = math.sin(math.radians(roll) / 2)
        cp = math.cos(math.radians(pitch) / 2)
        sp = math.sin(math.radians(pitch) / 2)
        cy = math.cos(math.radians(yaw) / 2)
        sy = math.sin(math.radians(yaw) / 2)
        msg = PoseStamped()
        msg.header.frame_id = "base_link"
        msg.pose.position.x = x / 1000.0
        msg.pose.position.y = y / 1000.0
        msg.pose.position.z = z / 1000.0
        msg.pose.orientation.w = cr * cp * cy + sr * sp * sy
        msg.pose.orientation.x = sr * cp * cy - cr * sp * sy
        msg.pose.orientation.y = cr * sp * cy + sr * cp * sy
        msg.pose.orientation.z = cr * cp * sy - sr * sp * cy
        return msg

    def plan_from_motion_request(self, request):
        with self.motion_request_lock:
            request_id = str(request.request_id)

            owner = str(
                getattr(request, "owner", "")
                or "UNKNOWN"
            ).strip().upper()

            step_name = str(request.step_name)
            target_type = str(
                request.target_type
            ).strip().upper()

            values = [
                float(v)
                for v in request.target_values
            ]

            if (
                    len(values) != 6
                    or not all(
                        math.isfinite(v)
                        for v in values)):
                raise RuntimeError(
                    f"{request_id}: {step_name}: "
                    "target_values must be finite[6]"
                )

            mode = self.normalize_path_mode(
                request.path_mode,
                target_type,
            )

            with self.lock:
                previous_mode = self.path_mode
                previous_speed = self.speed_percent

                self.path_mode = mode
                self.speed_percent = max(
                    1.0,
                    min(
                        100.0,
                        float(request.speed_percent),
                    ),
                )

            try:
                cartesian_fraction = None

                # ==================================================
                # MOVEJ
                # ==================================================
                if target_type == "MOVEJ":

                    if mode == "JOINT":
                        # q1..q6 in degrees.
                        trajectory = self.plan_joint([
                            math.radians(v)
                            for v in values
                        ])

                    elif mode == "MOVEJ_TCP":
                        # TCP pose [mm, deg].
                        pose = self.pose_from_values(values)
                        pose.header.stamp = (
                            self.get_clock().now().to_msg()
                        )

                        trajectory = self.plan_movej_tcp(
                            pose
                        )

                    else:
                        raise RuntimeError(
                            f"{request_id}: {step_name}: "
                            f"invalid MOVEJ mode {mode}"
                        )

                    plan_kind = "MOVEJ"

                # ==================================================
                # MOVEL
                # ==================================================
                elif target_type == "MOVEL":

                    pose = self.pose_from_values(values)
                    pose.header.stamp = (
                        self.get_clock().now().to_msg()
                    )

                    if mode == "LEGACY_MOVEJ_TCP":
                        # Backward compatibility for old probes only.
                        # Main pick code is patched away from this.
                        self.get_logger().warning(
                            "[LEGACY MOTION REQUEST] "
                            "MOVEL + FREE_TCP requested; "
                            "routing as MOVEJ_TCP. "
                            "Migrate caller to "
                            "target_type=MOVEJ, "
                            "path_mode=MOVEJ_TCP."
                        )

                        trajectory = self.plan_movej_tcp(
                            pose
                        )

                        plan_kind = "MOVEJ"

                    elif mode == "MOVEL":
                        # No fallback to MOVEJ is allowed.
                        self.last_cartesian_fraction = None

                        trajectory = self.plan_cartesian(
                            pose
                        )

                        cartesian_fraction = (
                            self.last_cartesian_fraction
                        )

                        # DATN_V2_CARTESIAN_FRACTION_GUARD_V1
                        if (
                                cartesian_fraction is None
                                or cartesian_fraction < 0.995):
                            raise RuntimeError(
                                f"{request_id}: {step_name}: "
                                "MOVEL_PARTIAL_REJECTED: "
                                f"fraction={cartesian_fraction}"
                            )

                        plan_kind = "MOVEL"

                    else:
                        raise RuntimeError(
                            f"{request_id}: {step_name}: "
                            f"invalid MOVEL mode {mode}"
                        )

                else:
                    raise RuntimeError(
                        f"{request_id}: unsupported "
                        f"target_type {target_type}"
                    )

            finally:
                with self.lock:
                    self.path_mode = previous_mode
                    self.speed_percent = previous_speed

            # Clean MoveIt sanity validator only.
            self._validate_motion_quality(
                trajectory=trajectory,
                plan_kind=plan_kind,
                step_name=step_name,
            )

            with self.lock:
                self.cached_trajectory = trajectory
                self.cached_plan_kind = plan_kind
                self.cached_target_version = -1
                self.cached_request_id = request_id
                self.cached_owner = owner
                self.cached_step_name = step_name
                self.cached_target_type = target_type

            self.get_logger().info(
                "[PLAN CACHE] "
                f"request_id={request_id} "
                f"owner={owner} "
                f"type={target_type} "
                f"mode={mode} "
                f"step={step_name}"
            )

            self.publish_cached_trajectory()

            return plan_kind, cartesian_fraction

    # ---------- services ----------
    def on_plan_motion_service(self, request, response):
        try:
            plan_kind, cartesian_fraction = self.plan_from_motion_request(request)
            response.success = True
            response.message = f"Plan OK: {plan_kind}; request_id={request.request_id}"
            if cartesian_fraction is not None:
                response.message += f"; fraction={cartesian_fraction:.3f}"
            response.request_id = str(request.request_id)
            self.publish_status("READY")
            return response
        except Exception as exc:
            self.get_logger().error(str(exc))
            with self.lock:
                self.cached_trajectory = None
                self.cached_plan_kind = None
                self.cached_target_version = -1
                self.cached_request_id = ""
                self.cached_owner = ""
                self.cached_step_name = ""
                self.cached_target_type = ""
            self.get_logger().warning("[PLAN CACHE CLEAR] reason=PLAN_FAIL")
            response.success = False
            response.message = str(exc)
            response.request_id = str(request.request_id)
            self.publish_status("READY")
            return response

    def on_plan_service(self, request, response):
        del request
        try:
            # Give the latest target topic a short window to arrive before
            # taking the planning snapshot.  Target topics and Trigger services
            # are independent ROS endpoints and can otherwise be reordered.
            time.sleep(0.10)
            with self.lock:
                kind = self.target_kind
                mode = self.path_mode
                pose = deepcopy(self.target_pose)
                joints = (
                    None if self.target_joints is None
                    else list(self.target_joints)
                )
                target_version = int(self.target_version)

            if kind == "JOINT":
                trajectory = self.plan_joint(joints)
                plan_kind = "JOINT"
            elif kind == "POSE":
                if pose is None:
                    raise RuntimeError("No pose target")
                if mode in ("CARTESIAN_XY", "CARTESIAN_Z"):
                    trajectory = self.plan_cartesian(pose)
                    plan_kind = mode
                else:
                    trajectory = self.plan_free_tcp(pose)
                    plan_kind = "FREE_TCP"
            else:
                raise RuntimeError("No target received")

            with self.lock:
                if self.target_version != target_version:
                    raise RuntimeError(
                        "Target changed during planning; retry PLAN")
                self.cached_trajectory = trajectory
                self.cached_plan_kind = plan_kind
                self.cached_target_version = target_version
                self.cached_request_id = f"LEGACY-{target_version}"
                self.cached_owner = "LEGACY"
                self.cached_step_name = "legacy_trigger_plan"
                self.cached_target_type = str(kind)
            self.get_logger().info(
                "[PLAN CACHE] "
                f"request_id=LEGACY-{target_version} owner=LEGACY "
                f"type={kind} step=legacy_trigger_plan")

            response.success = True
            response.message = (
                f"Plan OK: {plan_kind}; target_version={target_version}")
            self.publish_status("READY")
            return response

        except Exception as exc:
            self.get_logger().error(str(exc))
            with self.lock:
                self.cached_trajectory = None
                self.cached_plan_kind = None
                self.cached_target_version = -1
                self.cached_request_id = ""
                self.cached_owner = ""
                self.cached_step_name = ""
                self.cached_target_type = ""
            self.get_logger().warning("[PLAN CACHE CLEAR] reason=PLAN_FAIL")
            response.success = False
            response.message = str(exc)
            self.publish_status("READY")
            return response

    def clear_plan_cache(self, reason):
        with self.lock:
            self.cached_trajectory = None
            self.cached_plan_kind = None
            self.cached_target_version = -1
            self.cached_request_id = ""
            self.cached_owner = ""
            self.cached_step_name = ""
            self.cached_target_type = ""
        self.get_logger().warning(
            f"[PLAN CACHE CLEAR] reason={reason}")

    def execute_cached_trajectory(self, requested_id, requested_owner):
        requested_id = str(requested_id)
        requested_owner = str(requested_owner or "").strip().upper()
        try:
            with self.lock:
                trajectory = deepcopy(self.cached_trajectory)
                kind = self.cached_plan_kind
                cached_version = int(self.cached_target_version)
                current_version = int(self.target_version)
                cached_id = str(self.cached_request_id)
                cached_owner = str(self.cached_owner)

            self.get_logger().info(
                "[EXECUTE CHECK] "
                f"requested_id={requested_id} cached_id={cached_id} "
                f"owner={requested_owner or cached_owner}")

            if trajectory is None:
                raise RuntimeError("No cached trajectory; PLAN first")
            if requested_id != cached_id or requested_owner != cached_owner:
                self.get_logger().error(
                    "[EXECUTE REJECT] reason=STALE_CACHE")
                raise RuntimeError(
                    "STALE / WRONG CACHED TRAJECTORY: "
                    f"requested_id={requested_id}, cached_id={cached_id}, "
                    f"requested_owner={requested_owner}, cached_owner={cached_owner}")
            if cached_version >= 0 and cached_version != current_version:
                raise RuntimeError(
                    f"Target changed after PLAN "
                    f"(planned={cached_version}, current={current_version}); "
                    "retry PLAN")
            if not self.execute_action.wait_for_server(
                timeout_sec=3.0
            ):
                raise RuntimeError("/execute_trajectory unavailable")

            goal = ExecuteTrajectory.Goal()
            goal.trajectory = trajectory

            try:
                handle = self.wait_future(
                    self.execute_action.send_goal_async(goal), timeout=15.0)
            except TimeoutError as exc:
                raise RuntimeError(
                    "/execute_trajectory did not acknowledge goal within 15 s") from exc
            if not handle.accepted:
                raise RuntimeError(
                    "ExecuteTrajectory goal rejected")

            with self.lock:
                self.active_execute_goal = handle

            wrapped = self.wait_future(
                handle.get_result_async(), timeout=120.0)
            code = int(wrapped.result.error_code.val)
            if code != MOVEIT_SUCCESS:
                raise RuntimeError(
                    f"Execution failed code={code}")

            with self.lock:
                self.active_execute_goal = None
            self.clear_plan_cache("EXECUTED")
            self.publish_status("READY")
            return True, f"Execute OK: {kind}"

        except Exception as exc:
            self.get_logger().error(str(exc))
            with self.lock:
                self.active_execute_goal = None
            self.clear_plan_cache("EXEC_FAIL")
            self.publish_status("READY")
            return False, str(exc)

    def on_execute_motion_service(self, request, response):
        ok, detail = self.execute_cached_trajectory(
            request.request_id, request.owner)
        response.success = ok
        response.message = detail
        response.request_id = str(request.request_id)
        return response

    def on_execute_service(self, request, response):
        del request
        with self.lock:
            cached_id = str(self.cached_request_id)
            cached_owner = str(self.cached_owner)
        if cached_owner != "LEGACY":
            self.get_logger().error(
                "[EXECUTE REJECT] reason=STALE_CACHE")
            response.success = False
            response.message = (
                "STALE / WRONG CACHED TRAJECTORY: legacy Trigger execute "
                "cannot execute MotionPlan-owned cache")
            return response
        ok, detail = self.execute_cached_trajectory(cached_id, "LEGACY")
        response.success = ok
        response.message = detail
        return response

    def on_stop_service(self, request, response):
        del request
        try:
            with self.lock:
                handle = self.active_execute_goal
            if handle is None:
                self.clear_plan_cache("STOP")
                response.success = True
                response.message = "No active trajectory"
                return response

            cancel = self.wait_future(
                handle.cancel_goal_async(), timeout=3.0)
            response.success = bool(cancel.goals_canceling)
            response.message = (
                "Cancel requested"
                if response.success else "Cancel not accepted")
            self.clear_plan_cache("STOP")
            return response
        except Exception as exc:
            response.success = False
            response.message = str(exc)
            return response


def main():
    rclpy.init()
    node = CleanMoveItSupervisor()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
