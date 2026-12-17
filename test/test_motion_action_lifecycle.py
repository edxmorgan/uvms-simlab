"""Cancellation, admission and actual-arrival contracts for motion actions."""
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from simlab.motion_execution import Execution, MotionExecutionServer



def execution_fixture(*, cancelled=False, timeout=5., reference=0, pending=False):
    server = MotionExecutionServer.__new__(MotionExecutionServer)
    server.action_type = SimpleNamespace(Result=Mock, Feedback=Mock)
    server.backend = SimpleNamespace(scene_transition=False, stop_robot_execution=Mock(),
        _has_robot_reached_vehicle_waypoint=Mock(return_value=(True, {'distance_m':0., 'yaw_error_rad':0.})),
        vehicle_waypoint_missions=[SimpleNamespace(position_tolerance_m=.35,
            yaw_tolerance_rad=.1, speed_tolerance_mps=.02)])
    robot = SimpleNamespace(motion_request_revision=1, motion_reference_revision=reference,
        planner_action_client=SimpleNamespace(busy=pending), _planning_settle_timer=None,
        _motion_calculation=None, execution_gate=SimpleNamespace(authorized=True, releasing=False),
        k_robot=0, vehicle_cart_traj=SimpleNamespace(last_result=0))
    future = Mock()
    future.done.return_value = False
    handle = Mock(is_active=True, is_cancel_requested=cancelled,
        request=SimpleNamespace(timeout_sec=timeout, command='plan_execute'))
    execution = Execution(handle, robot, monotonic(), 1, 0, False, object(), future)
    return server, execution



@pytest.mark.parametrize('cancel', [False, True])
def test_execution_action_ros_transport_runs_async_and_cancels(cancel):
    import rclpy
    from action_msgs.msg import GoalStatus
    from rclpy.action import ActionClient
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from simlab.action import ExecuteMotion
    from ruckig import Result
    context = Context()
    rclpy.init(context=context, domain_id=199)
    node = Node('motion_action_contract_test', context=context)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(node)
    robot = SimpleNamespace(k_robot=0, task_based_controller=False,
        motion_request_revision=0, motion_reference_revision=0,
        planner_action_client=SimpleNamespace(busy=True), _planning_settle_timer=None,
        _motion_calculation=None, execution_gate=SimpleNamespace(authorized=True, releasing=False),
        vehicle_cart_traj=SimpleNamespace(last_result=Result.Working))
    mission = SimpleNamespace(waypoints=[], position_tolerance_m=.35,
                              yaw_tolerance_rad=.1, speed_tolerance_mps=.02)
    def start(robot):
        robot.motion_request_revision += 1
        return True
    backend = SimpleNamespace(node=node, robots=[robot], scene_transition=False,
        vehicle_waypoint_missions=[mission], get_robot_targets=lambda r:(object(),object(),object()),
        plan_execute_robot=start, stop_robot_execution=Mock(),
        _has_robot_reached_vehicle_waypoint=lambda *a, **kw:(True, {'distance_m':0., 'yaw_error_rad':0.}))
    server = MotionExecutionServer(backend)
    client = ActionClient(node, ExecuteMotion, '/backend/execute_motion')
    def wait(future):
        deadline = monotonic() + 3.
        while not future.done() and monotonic() < deadline:
            executor.spin_once(timeout_sec=.01)
        assert future.done(), 'Action transport did not complete within 3s'
        return future.result()
    try:
        assert client.wait_for_server(timeout_sec=1.)
        handle = wait(client.send_goal_async(ExecuteMotion.Goal(robot_index=0, timeout_sec=2.)))
        assert handle.accepted
        deadline = monotonic() + 2.
        while not server.active and monotonic() < deadline:
            executor.spin_once(timeout_sec=.01)
        assert server.active
        result_future = handle.get_result_async()
        if cancel:
            wait(handle.cancel_goal_async())
        else:
            robot.motion_reference_revision = 1
            robot.planner_action_client.busy = False
            robot.vehicle_cart_traj.last_result = Result.Finished
        result = wait(result_future)
        assert result.status == (GoalStatus.STATUS_CANCELED if cancel else GoalStatus.STATUS_SUCCEEDED)
        assert result.result.success == (not cancel)
        assert backend.stop_robot_execution.called == cancel
    finally:
        server.close()
        client.destroy()
        executor.remove_node(node)
        node.destroy_node()
        executor.shutdown()
        context.shutdown()



def test_cancelling_superseded_action_does_not_stop_new_motion():
    server, execution = execution_fixture(cancelled=True)
    execution.robot.motion_request_revision += 1
    server.update(execution)
    execution.handle.canceled.assert_called_once()
    server.backend.stop_robot_execution.assert_not_called()
