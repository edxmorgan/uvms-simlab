import rclpy
import threading
from time import monotonic
from concurrent.futures import ThreadPoolExecutor
from rclpy.task import Future
import numpy as np
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.node import Node
from simlab.action import PlanVehicle
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import SingleThreadedExecutor
import tf2_ros
from simlab.dynamic_world import DynamicWorldModel
from simlab.fcl_checker import FCLWorld
from simlab.planner_world import PlannerWorld, DEFAULT_BOUNDARY_TRACKING_TOLERANCE_M
from simlab.shutdown import shutdown_node, spin_until_shutdown
from simlab.motion_planning.planners import DEFAULT_PLANNER_CLASSES
from simlab.motion_planning.result import MotionPlanResult
from simlab.planning_actions import PlanningActions, PlanningAdmission

class PlannerActionServer(Node):

    def __init__(self):
        super().__init__('planner_action_server')
        self._tag = "[PlannerServer]"
        self.get_logger().info(f"{self._tag} starting planner_action_server")

        self.declare_parameter('robot_description', '')
        self.declare_parameter('world_frame', 'world')
        self.start_bounds_tolerance = float(self.declare_parameter(
            'start_bounds_tolerance', DEFAULT_BOUNDARY_TRACKING_TOLERANCE_M).value)
        self.max_planning_time = float(self.declare_parameter('max_planning_time', 1.0).value)
        self.max_calculation_time = float(self.declare_parameter('max_calculation_time', 30.0).value)
        if not np.isfinite(self.max_calculation_time) or self.max_calculation_time <= 0:
            raise ValueError('max_calculation_time must be finite and positive')
        if not np.isfinite(self.max_planning_time) or self.max_planning_time <= 0:
            raise ValueError('max_planning_time must be finite and positive')
        urdf_string = self.get_parameter('robot_description').get_parameter_value().string_value
        self.world_frame = self.get_parameter('world_frame').get_parameter_value().string_value
        if not urdf_string:
            raise RuntimeError(
                "robot_description is empty on planner action server. "
                "Start server with robot description parameter."
            )

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.fcl_world = FCLWorld(urdf_string=urdf_string, world_frame=self.world_frame, vehicle_radius=0.4)
        self.dynamic_world = DynamicWorldModel(
            self,
            world_frame=self.world_frame,
            robot_radius_provider=lambda: self.fcl_world.vehicle_radius,
        )
        self.planner_world = PlannerWorld(
            fcl_world=self.fcl_world,
            dynamic_world=self.dynamic_world,
        )
        self._fcl_ok = False

        self.get_logger().info(
            f"{self._tag} default robot collision radius is {self.fcl_world.vehicle_radius:.3f} m "
            f"(overridden per action goal)."
        )

        self.safety_margin: float = 1e-2
        self.env_bounds = tuple(float(v) for v in self.fcl_world.env_xyz_bounds)
        self._planners = {
            planner_cls.registry_name: planner_cls(self)
            for planner_cls in DEFAULT_PLANNER_CLASSES
        }

        self._planning_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="planner")
        self._goal_cancellation = {}
        self._goal_lock = threading.Lock()
        self._scene_execution_lock = threading.Lock()
        self._planning_admission = PlanningAdmission()
        from ament_index_python.packages import get_package_share_directory
        from simlab.planning_engine import PlanningEngine
        self.planning_engine = PlanningEngine(
            get_package_share_directory('simlab'), urdf_string, self.fcl_world)
        from simlab.environment_scene import attach_planner
        attach_planner(self)
        self.calculation_actions = PlanningActions(self, self.planning_engine, self._planning_admission)
        self._action_server = ActionServer(
            self,
            PlanVehicle,
            'planner',
            execute_callback=self.execute_callback,
            goal_callback=self.goal_callback,
            handle_accepted_callback=self.handle_accepted_callback,
            cancel_callback=self.cancel_callback,
            callback_group=ReentrantCallbackGroup())
        self.get_logger().info('Planning server ready; source solvers and collision geometry prepared')

    def goal_callback(self, goal_request):
        if self.scene_participant.held:
            return GoalResponse.REJECT
        """Accept or reject a client request to begin an action."""
        valid = (
            goal_request.robot_prefix in self.fcl_world.robot_prefixes
            and len(goal_request.start_xyz) == 3
            and len(goal_request.start_quat_wxyz) == 4
            and len(goal_request.goal_xyz) == 3
            and len(goal_request.goal_quat_wxyz) == 4
            and goal_request.robot_collision_radius > 0.0
            and goal_request.dynamic_obstacle_prediction_speed >= 0.0
            and goal_request.planner_name in self._planners
            and np.all(np.isfinite([*goal_request.start_xyz, *goal_request.goal_xyz,
                                    *goal_request.start_quat_wxyz, *goal_request.goal_quat_wxyz,
                                    goal_request.robot_collision_radius,
                                    goal_request.dynamic_obstacle_prediction_speed, goal_request.time_limit]))
            and np.linalg.norm(goal_request.start_quat_wxyz) > 1e-12
            and np.linalg.norm(goal_request.goal_quat_wxyz) > 1e-12
            and 0 < goal_request.time_limit <= getattr(self, 'max_planning_time', 1.0)
        )
        if not valid:
            self.get_logger().warn(
                f"{self._tag} rejecting goal, invalid dimensions "
                f"start_xyz={len(goal_request.start_xyz)} "
                f"start_quat={len(goal_request.start_quat_wxyz)} "
                f"goal_xyz={len(goal_request.goal_xyz)} "
                f"goal_quat={len(goal_request.goal_quat_wxyz)} "
                f"radius={goal_request.robot_collision_radius:.4f} "
                f"dynamic_speed={goal_request.dynamic_obstacle_prediction_speed:.4f} "
                f"planner='{goal_request.planner_name}'"
            )
            return GoalResponse.REJECT

        self.get_logger().info(
            f"{self._tag} received goal "
            f"planner={goal_request.planner_name} "
            f"radius={goal_request.robot_collision_radius:.3f} "
            f"dynamic_speed={goal_request.dynamic_obstacle_prediction_speed:.3f} "
            f"start={list(goal_request.start_xyz)} goal={list(goal_request.goal_xyz)} "
            f"time_limit={goal_request.time_limit:.3f}s "
        )
        admission = getattr(self, '_planning_admission', None)
        if admission is not None and not admission.reserve(float(goal_request.time_limit)):
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def handle_accepted_callback(self, goal_handle):
        self._planning_admission.claim(goal_handle)
        with self._goal_lock:
            # Admission has already reserved the shared calculation slot.
            self._goal_cancellation[id(goal_handle)] = threading.Event()
            self.get_logger().info(f"{self._tag} accepted planner goal")

        try:
            goal_handle.execute()
        except Exception:
            self._goal_cancellation.pop(id(goal_handle), None)
            self._planning_admission.release(goal_handle)
            raise

    def cancel_callback(self, goal_handle):
        """Accept or reject a client request to cancel an action."""
        self.get_logger().info(f"{self._tag} received cancel request")
        return CancelResponse.ACCEPT

    def _fcl_update_callback(self):
        self._fcl_ok = self.fcl_world.update_from_tf(self.tf_buffer, rclpy.time.Time())

    def _interrupted(self, goal_handle):
        event = self._goal_cancellation.get(id(goal_handle))
        admission = getattr(self, '_planning_admission', None)
        expired = (admission is not None and admission.deadline is not None
                   and monotonic() >= admission.deadline)
        return (event is None or event.is_set() or goal_handle.is_cancel_requested or not goal_handle.is_active
                or self.scene_participant.held or expired)

    def _interrupted_result(self, goal_handle):
        result = PlanVehicle.Result()
        result.success = result.is_success = False
        result.message = 'Planning cancelled or superseded; result discarded'
        return result

    async def execute_callback(self, goal_handle):
        # Let the ROS executor service cancellation, TF and scene events during OMPL.
        completion = Future(executor=self.executor)
        dynamic_snapshot = self.dynamic_world.snapshot()
        def run():
            try:
                with self._scene_execution_lock:
                    result = (self._interrupted_result(goal_handle) if self._interrupted(goal_handle)
                              else self._execute_scene_unlocked(goal_handle, dynamic_snapshot))
                completion.set_result(result)
            except Exception as exc:
                result = PlanVehicle.Result()
                result.message = f'Planner execution failed: {exc}'
                completion.set_result(result)
        try:
            self._planning_pool.submit(run)
        except RuntimeError as error:
            result = PlanVehicle.Result()
            result.message = f'Planner executor unavailable: {error}'
            completion.set_result(result)
        try:
            result = await completion
            # Terminal state changes run on the ROS executor, after cancel callbacks.
            if self._interrupted(goal_handle):
                result = self._interrupted_result(goal_handle)
            if goal_handle.is_active:
                if goal_handle.is_cancel_requested:
                    goal_handle.canceled()
                elif result.success:
                    goal_handle.succeed()
                else:
                    goal_handle.abort()
            return result
        finally:
            self._goal_cancellation.pop(id(goal_handle), None)
            self._planning_admission.release(goal_handle)

    def _execute_scene_unlocked(self, goal_handle, dynamic_snapshot):
        req = goal_handle.request
        self.get_logger().info(f"{self._tag} executing planner goal")

        feedback_msg = PlanVehicle.Feedback()
        feedback_msg.stage = "accepted_request"
        goal_handle.publish_feedback(feedback_msg)

        feedback_msg.stage = "planner_input_received"
        goal_handle.publish_feedback(feedback_msg)

        # Search uses one obstacle snapshot; callbacks keep updating live telemetry.
        self.planner_world = PlannerWorld(
            fcl_world=self.fcl_world, dynamic_world=dynamic_snapshot,
            robot_prefix=req.robot_prefix)
        self._fcl_update_callback()
        self.fcl_world.set_robot_collision_radius(float(req.robot_collision_radius))
        if not self._fcl_ok:
            result = PlanVehicle.Result()
            result.success = False
            result.is_success = False
            result.xyz = []
            result.quat_wxyz = []
            result.count = 0
            result.path_length_cost = float("nan")
            result.geom_length = float("nan")
            result.message = "Planner blocked because TF/FCL state is not ready."
            self.get_logger().warn(f"{self._tag} {result.message}")
            return result
        

        self.get_logger().info(
            f"{self._tag} input summary "
            f"planner={req.planner_name} "
            f"radius={req.robot_collision_radius:.3f} "
            f"dynamic_speed={req.dynamic_obstacle_prediction_speed:.3f} "
            f"start_xyz={list(req.start_xyz)} goal_xyz={list(req.goal_xyz)} "
            f"env_bounds={list(self.env_bounds)} "
            f"dynamic_obstacles={len(dynamic_snapshot.obstacles)} "
            f"safety_margin={self.safety_margin:.4f}"
        )

        result = PlanVehicle.Result()
        result.success = False
        result.is_success = False
        result.xyz = []
        result.quat_wxyz = []
        result.count = 0
        result.path_length_cost = float("nan")
        result.geom_length = float("nan")
        result.message = "Planner did not run."
        planner = self._planners[req.planner_name]
        try:
            feedback_msg.stage = "planning"
            goal_handle.publish_feedback(feedback_msg)

            plan = planner.plan_vehicle(
                start_xyz=req.start_xyz,
                start_quat_wxyz=req.start_quat_wxyz,
                goal_xyz=req.goal_xyz,
                goal_quat_wxyz=req.goal_quat_wxyz,
                time_limit=float(req.time_limit),
                robot_collision_radius=float(req.robot_collision_radius),
                dynamic_obstacle_prediction_speed=float(req.dynamic_obstacle_prediction_speed),
                termination_requested=lambda: self._interrupted(goal_handle),
            )
        except Exception as ex:
            if self._interrupted(goal_handle):
                return self._interrupted_result(goal_handle)
            result.success = False
            result.is_success = False
            result.message = f"Planner exception, {ex}"
            self.get_logger().error(f"{self._tag} {result.message}")
            return result

        if self._interrupted(goal_handle):
            return self._interrupted_result(goal_handle)

        if not isinstance(plan, MotionPlanResult):
            result.success = False
            result.is_success = False
            result.message = (
                f"Planner returned {type(plan).__name__}; planners must return MotionPlanResult."
            )
            self.get_logger().error(f"{self._tag} {result.message}")
            return result

        motion_plan = plan
        try:
            payload = motion_plan.as_action_payload()
        except Exception as ex:
            result.success = False
            result.is_success = False
            result.message = f"Planner returned invalid MotionPlanResult, {ex}"
            self.get_logger().error(f"{self._tag} {result.message}")
            return result

        if not motion_plan.can_transport_over_plan_vehicle_action:
            result.success = False
            result.is_success = False
            result.message = (
                f"Planner returned kind='{motion_plan.kind}', but PlanVehicle currently transports "
                "geometric path results only."
            )
            self.get_logger().error(f"{self._tag} {result.message}")
            return result

        success = bool(payload["is_success"])
        message = str(payload.get("message", "Planner finished."))
        xyz_flat = np.asarray(payload.get("xyz", []), dtype=float).reshape(-1)
        quat_flat = np.asarray(payload.get("quat_wxyz", []), dtype=float).reshape(-1)
        if xyz_flat.size % 3 != 0:
            self.get_logger().warn(
                f"{self._tag} planner returned xyz of invalid size {xyz_flat.size}, expected multiple of 3"
            )
            xyz_flat = np.array([], dtype=float)
        if quat_flat.size % 4 != 0:
            self.get_logger().warn(
                f"{self._tag} planner returned quat of invalid size {quat_flat.size}, expected multiple of 4"
            )
            quat_flat = np.array([], dtype=float)

        max_xyz_count = int(xyz_flat.size // 3)
        max_quat_count = int(quat_flat.size // 4)
        count = int(payload.get("count", max_xyz_count))
        if count < 0:
            count = 0
        count = min(count, max_xyz_count, max_quat_count)

        result.success = success
        result.is_success = success
        result.xyz = xyz_flat[: count * 3].tolist()
        result.quat_wxyz = quat_flat[: count * 4].tolist()
        result.count = count
        result.path_length_cost = float(payload.get("path_length_cost", float("nan")))
        result.geom_length = float(payload.get("geom_length", float("nan")))
        result.message = message

        if success:
            feedback_msg.stage = "succeeded"
            goal_handle.publish_feedback(feedback_msg)
            self.get_logger().info(f"{self._tag} goal succeeded, {message}")
        else:
            feedback_msg.stage = "failed"
            goal_handle.publish_feedback(feedback_msg)
            self.get_logger().warn(f"{self._tag} goal failed, {message}")

        return result

    def destroy_node(self):
        for event in self._goal_cancellation.values():
            event.set()
        self.calculation_actions.stop()
        self._planning_pool.shutdown(wait=True, cancel_futures=True)
        self.calculation_actions.close()
        self._action_server.destroy()
        self.dynamic_world.close()
        self.tf_listener.unregister()
        return super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    # A single-thread executor avoids idle busy-spin seen with the action server
    # under rclpy while still matching the server's one-goal-at-a-time policy.
    executor = SingleThreadedExecutor()
    planner_action_server = None
    try:
        planner_action_server = PlannerActionServer()
        spin_until_shutdown(planner_action_server, executor=executor)
    finally:
        shutdown_node(planner_action_server, executor)

if __name__ == '__main__':
    main()
