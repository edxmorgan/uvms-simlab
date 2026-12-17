"""Action lifecycle around the backend's existing per-robot motion operations."""
from dataclasses import dataclass
from math import isfinite
from time import monotonic

from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.task import Future


@dataclass
class Execution:
    handle: object
    robot: object
    started: float
    revision: int
    reference_revision: int
    task_space: bool
    target: object
    future: object
    command: str = "plan_execute"
    accepted: bool = False


class MotionExecutionServer:
    def __init__(self, backend):
        from simlab.action import ExecuteMotion
        self.action_type = ExecuteMotion
        self.backend = backend
        self.node = backend.node
        self.active = {}
        self.reserved = set()
        self.server = ActionServer(
            self.node, ExecuteMotion, '/backend/execute_motion',
            execute_callback=self.execute, goal_callback=self.goal,
            cancel_callback=lambda handle: CancelResponse.ACCEPT,
            callback_group=ReentrantCallbackGroup())
        self.timer = self.node.create_timer(.05, self.poll)

    def goal(self, request):
        index = request.robot_index
        if (index < 0 or index >= len(self.backend.robots) or index in self.reserved
                or request.command not in ('plan_execute', 'waypoints')
                or not isfinite(request.timeout_sec) or not 0 < request.timeout_sec <= 3600
                or self.backend.scene_transition):
            return GoalResponse.REJECT
        self.reserved.add(index)
        return GoalResponse.ACCEPT

    async def execute(self, handle):
        request = handle.request
        try:
            robot = self.backend.robots[request.robot_index]
            targets = self.backend.get_robot_targets(robot)
            task_space = bool(robot.task_based_controller)
            command = request.command
            if command == 'plan_execute' and not task_space and self.backend.vehicle_waypoint_missions[robot.k_robot].waypoints:
                command = 'waypoints'
            target = self.task_target(robot, targets[2]) if task_space else targets[0]
            future = Future(executor=self.node.executor)
            before_reference = getattr(robot, 'motion_reference_revision', 0)
            if handle.is_cancel_requested:
                handle.canceled()
                result = self.action_type.Result()
                result.message = 'Motion cancelled before admission'
                return result
            admitted = (self.backend.plan_execute_robot(robot) if request.command == 'plan_execute'
                        else self.backend.execute_vehicle_waypoints_for_robot(robot))
            if not admitted:
                handle.abort()
                result = self.action_type.Result()
                result.message = 'Motion was not admitted; check feedback, controller and target'
                return result
            self.active[request.robot_index] = Execution(
                handle, robot, monotonic(), getattr(robot, 'motion_request_revision', 0),
                before_reference, task_space, target, future, command=command)
            return await future
        except Exception as exc:
            if handle.is_active:
                handle.abort()
            result = self.action_type.Result()
            result.message = f'Motion admission failed: {exc}'
            return result
        finally:
            self.active.pop(request.robot_index, None)
            self.reserved.discard(request.robot_index)

    @staticmethod
    def task_target(robot, pose):
        import numpy as np
        from scipy.spatial.transform import Rotation
        from simlab.utils.frames import PoseX
        from simlab.motion_planning.kinematics.inverse.whole_body import aligned_target_rotation
        xyz, quaternion = robot._pose_to_xyz_quat_wxyz(pose)
        converted = robot.world_nwu_to_map_ned(xyz, quaternion)
        if converted is None:
            raise ValueError('Task target frame transform unavailable')
        xyz, rpy = PoseX.from_pose(xyz=converted[0], rot=converted[1],
            rot_rep='euler_xyz', frame='NED').get_pose(frame='NWU', rot_rep='euler_xyz')
        return np.asarray(xyz), aligned_target_rotation(Rotation.from_euler('xyz', rpy).as_matrix(), robot.ik_tool_axis)

    @staticmethod
    def task_errors(robot, target):
        import numpy as np
        from scipy.spatial.transform import Rotation
        from simlab.controller_profiles import ARM_DEFAULTS
        from simlab.motion_planning.kinematics.forward import tool_pose_from_sample
        tool = tool_pose_from_sample(robot.get_state(), robot.fk_eval,
                                    ARM_DEFAULTS.base_T0_new, ARM_DEFAULTS.tipOffset)
        return (float(np.linalg.norm(tool[:3] - target[0])),
                float((Rotation.from_matrix(target[1]).inv() * Rotation.from_euler('xyz', tool[3:])).magnitude()))

    @staticmethod
    def releasing(robot):
        gate = getattr(robot, 'execution_gate', None)
        return (bool(gate is not None and gate.releasing)
                or getattr(robot, '_release_transaction', None) is not None)

    @staticmethod
    def pending(robot):
        whole_body = getattr(robot, '_whole_body_motion', None)
        return (robot.planner_action_client.busy
                or robot._planning_settle_timer is not None
                or robot._motion_calculation is not None
                or getattr(robot, '_pending_whole_body_reference', None) is not None
                or MotionExecutionServer.releasing(robot)
                or (whole_body is not None and not whole_body['finished']))

    def finish(self, execution, message, *, success=False, cancelled=False, stop=True):
        if execution.future.done():
            return
        if stop:
            try:
                self.backend.stop_robot_execution(execution.robot)
            except Exception as exc:
                success = False
                message += f'; stop failed: {exc}'
        result = self.action_type.Result()
        result.success = success
        result.message = message
        if execution.handle.is_active:
            if cancelled:
                execution.handle.canceled()
            elif success:
                execution.handle.succeed()
            else:
                execution.handle.abort()
        execution.future.set_result(result)

    def poll(self):
        for execution in list(self.active.values()):
            try:
                self.update(execution)
            except Exception as exc:
                self.finish(execution, f'Motion monitoring failed: {exc}')

    def update(self, execution):
        handle, robot = execution.handle, execution.robot
        elapsed = monotonic() - execution.started
        # A newer menu/service request owns the robot now; cancellation must not stop it.
        if getattr(robot, 'motion_request_revision', 0) != execution.revision:
            return self.finish(execution, 'Motion superseded by another robot command',
                               cancelled=handle.is_cancel_requested, stop=False)
        if handle.is_cancel_requested:
            return self.finish(execution, 'Motion cancelled', cancelled=True)
        if elapsed >= handle.request.timeout_sec:
            return self.finish(execution, 'Motion timed out before arrival')
        if self.backend.scene_transition or getattr(robot, '_feedback_fault', False):
            return self.finish(execution, 'Motion interrupted by scene transition or feedback fault')
        execution.accepted |= getattr(robot, 'motion_reference_revision', 0) != execution.reference_revision
        pending = self.pending(robot)
        feedback = self.action_type.Feedback()
        feedback.elapsed_sec = elapsed
        feedback.position_error_m = feedback.orientation_error_rad = float('nan')
        feedback.stage = 'planning' if not execution.accepted else 'executing'
        if execution.command == 'waypoints':
            mission = self.backend.vehicle_waypoint_missions[robot.k_robot]
            if not mission.executing:
                if not execution.accepted and self.releasing(robot):
                    feedback.stage = 'releasing'
                    handle.publish_feedback(feedback)
                    return
                complete = mission.current_index >= len(mission.waypoints) and execution.accepted
                return self.finish(execution, 'Waypoint mission completed' if complete else
                                   'Waypoint mission stopped before completion', success=complete, stop=not complete)
            goal = mission.active_waypoint()
            metrics = self.backend._robot_waypoint_tracking_metrics(robot, goal) if goal is not None else None
        elif execution.task_space:
            metrics = robot.get_controller_performance_metrics()
            if metrics.get('tool_valid'):
                feedback.position_error_m, feedback.orientation_error_rad = self.task_errors(robot, execution.target)
            if (execution.accepted and not pending and metrics.get('feedback_valid')
                    and metrics.get('tool_valid') and metrics.get('settled')
                    and feedback.position_error_m <= robot.ik_position_tolerance
                    and feedback.orientation_error_rad <= robot.ik_orientation_tolerance):
                return self.finish(execution, 'Task target reached', success=True, stop=False)
            metrics = None
        else:
            mission = self.backend.vehicle_waypoint_missions[robot.k_robot]
            reached, metrics = self.backend._has_robot_reached_vehicle_waypoint(
                robot, execution.target, position_tolerance_m=mission.position_tolerance_m,
                yaw_tolerance_rad=mission.yaw_tolerance_rad,
                speed_tolerance_mps=mission.speed_tolerance_mps)
            from ruckig import Result
            finished = robot.vehicle_cart_traj is not None and robot.vehicle_cart_traj.last_result == Result.Finished
            if execution.accepted and not pending and finished and reached:
                return self.finish(execution, 'Vehicle target reached', success=True, stop=False)
        if metrics is not None:
            feedback.position_error_m = float(metrics['distance_m'])
            feedback.orientation_error_rad = float(metrics['yaw_error_rad'])
        if not pending and not execution.accepted:
            return self.finish(execution, 'Planning or trajectory calculation ended without an accepted reference')
        gate = robot.execution_gate
        if execution.accepted and not gate.authorized and not gate.releasing:
            return self.finish(execution, 'Execution stopped before arrival')
        handle.publish_feedback(feedback)

    def close(self):
        for execution in list(self.active.values()):
            self.finish(execution, 'Execution server shutting down')
        self.node.destroy_timer(self.timer)
        self.server.destroy()
