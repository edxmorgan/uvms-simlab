"""Cancellation, admission and actual-arrival contracts for motion actions."""
from threading import Event, Thread
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from rclpy.action import GoalResponse

from simlab.motion_execution import Execution, MotionExecutionServer
from simlab.motion_planning.planners.ompl import OmplPlanner
from simlab.planner_world import PlannerWorld


def test_ompl_cancellation_interrupts_search_and_allows_other_python_work():
    bounds = (-10., 10., -10., 10., -8., 0.)
    # A closed wall separates valid endpoints, so search cannot simply finish first.
    world = PlannerWorld(fcl_world=SimpleNamespace(
        env_xyz_bounds=np.array(bounds).reshape(3, 2), vehicle_radius=.4,
        planner_in_collision_at_xyz=lambda p: abs(p[0]) < .2,
        planner_collision_obstacle=lambda p: 'wall', min_distance_xyz=lambda p: float('inf')))
    planner = OmplPlanner(SimpleNamespace(planner_world=world, get_logger=lambda: Mock()),
                          env_bounds=bounds)
    cancel = Event()
    ticks = []
    def interrupt():
        sleep(.04)
        ticks.append(monotonic())
        cancel.set()
    worker = Thread(target=interrupt)
    started = monotonic()
    worker.start()
    result = planner.plan_se3_path([-1., 0., -1.], [1., 0., 0., 0.],
                                  [1., 0., -1.], [1., 0., 0., 0.],
                                  time_limit=1., termination_requested=cancel.is_set)
    worker.join()
    assert ticks and monotonic() - started < .5
    assert not result.is_success and 'cancelled' in result.message


@pytest.mark.parametrize('field,value', [('time_limit', 0.), ('time_limit', np.nan),
    ('time_limit', 1.01), ('goal_xyz', [np.inf, 0., -1.]),
    ('goal_quat_wxyz', [0., 0., 0., 0.]), ('robot_collision_radius', np.inf)])
def test_planner_rejects_invalid_or_unbounded_requests(field, value):
    from simlab.action import PlanVehicle
    from simlab.planner_action_server import PlannerActionServer
    request = PlanVehicle.Goal(robot_prefix='r_', start_xyz=[0., 0., -1.],
        goal_xyz=[1., 0., -1.], start_quat_wxyz=[1., 0., 0., 0.],
        goal_quat_wxyz=[1., 0., 0., 0.], planner_name='Bitstar',
        time_limit=.5, robot_collision_radius=.4)
    server = SimpleNamespace(scene_participant=SimpleNamespace(held=False),
        fcl_world=SimpleNamespace(robot_prefixes={'r_'}), _planners={'Bitstar':None},
        _tag='test', get_logger=lambda: Mock())
    setattr(request, field, value)
    assert PlannerActionServer.goal_callback(server, request) == GoalResponse.REJECT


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


def test_execution_waits_for_new_reference_and_finished_trajectory_even_at_target():
    server, execution = execution_fixture(pending=True)
    server.update(execution)
    execution.handle.succeed.assert_not_called()
    execution.robot.motion_reference_revision = 1
    execution.robot.planner_action_client.busy = False
    server.update(execution)
    execution.handle.succeed.assert_not_called()
    from ruckig import Result
    execution.robot.vehicle_cart_traj.last_result = Result.Finished
    server.update(execution)
    execution.handle.succeed.assert_called_once()
    server.backend.stop_robot_execution.assert_not_called()


@pytest.mark.parametrize('reason', ['cancel', 'timeout', 'failed_reference', 'superseded'])
def test_execution_terminates_and_stops_only_its_owned_motion(reason):
    server, execution = execution_fixture(cancelled=reason=='cancel', timeout=.001 if reason=='timeout' else 5.)
    if reason == 'timeout':
        execution.started -= 1.
    if reason == 'superseded':
        execution.robot.motion_request_revision = 2
    server.update(execution)
    execution.future.set_result.assert_called_once()
    if reason == 'cancel':
        execution.handle.canceled.assert_called_once()
    else:
        execution.handle.abort.assert_called_once()
    if reason == 'superseded':
        server.backend.stop_robot_execution.assert_not_called()
    else:
        server.backend.stop_robot_execution.assert_called_once_with(execution.robot)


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


def test_task_success_requires_captured_final_target_even_if_reference_tracking_is_settled():
    server, execution = execution_fixture(reference=1)
    execution.task_space = True
    execution.robot.ik_position_tolerance = .01
    execution.robot.ik_orientation_tolerance = .05
    execution.robot.get_controller_performance_metrics = lambda: dict(
        tool_valid=True, feedback_valid=True, settled=True,
        tool_position_error_m=0., tool_attitude_error_rad=0.)
    server.task_errors = Mock(return_value=(.2, 0.))
    server.update(execution)
    execution.handle.succeed.assert_not_called()
    server.task_errors.return_value = (0., 0.)
    server.update(execution)
    execution.handle.succeed.assert_called_once()


def test_admission_exception_releases_goal_reservation():
    server = MotionExecutionServer.__new__(MotionExecutionServer)
    server.action_type = SimpleNamespace(Result=Mock)
    server.reserved = {0}
    server.active = {}
    server.backend = SimpleNamespace(robots=[object()], get_robot_targets=Mock(side_effect=ValueError('bad target')))
    handle = Mock(request=SimpleNamespace(robot_index=0), is_active=True)
    coroutine = server.execute(handle)
    with pytest.raises(StopIteration):
        coroutine.send(None)
    handle.abort.assert_called_once()
    assert server.reserved == set()


def test_cancelling_superseded_action_does_not_stop_new_motion():
    server, execution = execution_fixture(cancelled=True)
    execution.robot.motion_request_revision += 1
    server.update(execution)
    execution.handle.canceled.assert_called_once()
    server.backend.stop_robot_execution.assert_not_called()


@pytest.mark.parametrize('release_owner', ['transaction', 'gate'])
def test_waypoint_action_waits_for_release_then_detects_failed_start(release_owner):
    server, execution = execution_fixture()
    execution.command = 'waypoints'
    mission = server.backend.vehicle_waypoint_missions[0]
    mission.executing = False
    mission.current_index = 0
    mission.waypoints = [object()]
    if release_owner == 'transaction':
        execution.robot._release_transaction = object()
    else:
        execution.robot.execution_gate.releasing = True
    server.update(execution)
    execution.handle.abort.assert_not_called()
    execution.future.set_result.assert_not_called()
    assert execution.handle.publish_feedback.call_args.args[0].stage == 'releasing'
    assert server.pending(execution.robot)
    # Native release failed (or its callback did not admit the mission).
    execution.robot._release_transaction = None
    execution.robot.execution_gate.releasing = False
    server.update(execution)
    execution.handle.abort.assert_called_once()
    server.backend.stop_robot_execution.assert_called_once_with(execution.robot)


def test_waypoint_action_release_ack_transitions_to_planning():
    server, execution = execution_fixture()
    execution.command = 'waypoints'
    mission = server.backend.vehicle_waypoint_missions[0]
    mission.executing = False
    mission.current_index = 0
    mission.waypoints = [object()]
    mission.active_waypoint = lambda: None
    execution.robot._release_transaction = object()
    server.update(execution)
    execution.robot._release_transaction = None
    mission.executing = True
    execution.robot.planner_action_client.busy = True
    server.update(execution)
    execution.handle.abort.assert_not_called()
    execution.future.set_result.assert_not_called()
    assert execution.handle.publish_feedback.call_args.args[0].stage == 'planning'


def test_prepared_whole_body_reference_is_pending_until_control_tick():
    server, execution = execution_fixture()
    execution.robot._pending_whole_body_reference = {'request_id': 'prepared'}
    assert server.pending(execution.robot)
