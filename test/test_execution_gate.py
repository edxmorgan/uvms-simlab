"""Execution permission is distinct from readiness and simulator release."""
import time
import pytest
from types import SimpleNamespace
from unittest.mock import Mock
from simlab.execution_gate import ExecutionGate


def gate(paused=True):
    g = ExecutionGate.__new__(ExecutionGate)
    g.startup_paused, g.releasing, g.authorized = paused, False, False
    g.controllers_ready, g.checked_at = True, time.monotonic()
    g.robot = SimpleNamespace(_last_state_received=time.monotonic(), sim_reset_hold=False,
        get_state=lambda: {'status': 'active'}, release_simulation=Mock(),
        node=SimpleNamespace(get_logger=lambda: Mock()))
    return g



@pytest.mark.parametrize('missing', ['imu_valid', 'pressure_valid', 'dvl_valid', 'estimator_valid'])
def test_navigation_metadata_does_not_cancel_authorized_vehicle_commands(missing):
    g = gate(False)
    g.robot.navigation_feedback = dict.fromkeys(
        ('imu_valid', 'pressure_valid', 'dvl_valid', 'estimator_valid'), True)
    g.robot.stop_on_control_fault = Mock()
    assert g.authorize(('vehicle',)) and g.allows_output('vehicle')
    # Reproduce the recorded DVL transition while transport stays live.
    g.robot.navigation_feedback[missing] = False
    for _ in range(100):
        assert g.allows_output('vehicle')
    assert g.authorized
    g.robot.stop_on_control_fault.assert_not_called()
    g.robot.navigation_feedback[missing] = True
    assert g.allows_output('vehicle')  # No new action needed after recovery.
    g.stop()
    assert not g.allows_output('vehicle')  # Explicit Stop still owns cancellation.


def test_missing_navigation_metadata_does_not_reject_hardware_vehicle_action():
    g = gate(False)
    g.robot.navigation_feedback = {}
    assert g.authorize(('vehicle',)) and g.allows_output('vehicle')


def test_start_requires_release_ack():
    g = gate()
    assert g.authorize() and not g.allows_output()
    g.robot.release_simulation.call_args.kwargs['on_success']()
    assert g.allows_output()



def test_stale_feedback_rejects_execution():
    g = gate(False)
    g.robot._last_state_received -= 1
    assert not g.authorize() and not g.allows_output()
    g.robot.release_simulation.assert_not_called()


def test_hardware_path_never_calls_sim_release():
    g = gate(False)
    assert g.authorize() and g.allows_output()
    g.stop()
    assert not g.allows_output()
    g.robot.release_simulation.assert_not_called()


def test_controller_liveness_is_required_after_authorization():
    g = gate(False)
    assert g.authorize()
    g.checked_at -= 3
    assert not g.allows_output()



def settling_robot(monkeypatch):
    from simlab.robot import Robot, ControlMode
    from geometry_msgs.msg import Pose
    clock = [0.0]
    monkeypatch.setattr('simlab.robot.time.monotonic', lambda: clock[0])
    robot = Robot.__new__(Robot)
    robot.node = Mock()
    robot.execution_gate = SimpleNamespace(authorized=True, ready=lambda: True)
    robot._navigation_epoch = 1
    robot.sim_reset_hold = False
    robot.task_based_controller = False
    robot.control_mode = ControlMode.PLANNER
    robot.planner_name = 'Bitstar'
    robot._replay_is_active = lambda: False
    state = {'body_vel': [0.1, 0, 0, 0, 0, 0]}
    robot.get_state = lambda: state
    robot._send_vehicle_plan_from_current_state = Mock(return_value=True)
    assert robot._wait_for_planning_settle(Pose(), 1., .574, 0.)
    callback = robot.node.create_timer.call_args.args[1]
    return robot, state, clock, callback


def test_planning_waits_for_continuous_fresh_low_speed(monkeypatch):
    robot, state, clock, tick = settling_robot(monkeypatch)
    tick()
    robot._send_vehicle_plan_from_current_state.assert_not_called()
    state['body_vel'] = [0.] * 6
    clock[0] = 1.; tick()
    clock[0] = 1.3; tick()
    robot._send_vehicle_plan_from_current_state.assert_not_called()
    robot.execution_gate.ready = lambda: False
    clock[0] = 1.4; tick()
    robot.execution_gate.ready = lambda: True
    clock[0] = 2.; tick()
    clock[0] = 2.5; tick()
    robot._send_vehicle_plan_from_current_state.assert_called_once()
    assert robot._planning_settle_timer is None


def test_planning_settle_timeout_retains_hold(monkeypatch):
    robot, state, clock, tick = settling_robot(monkeypatch)
    clock[0] = 10.; tick()
    robot._send_vehicle_plan_from_current_state.assert_not_called()
    assert robot.execution_gate.authorized
    assert robot._planning_settle_timer is None


def test_stop_or_superseding_request_cannot_dispatch_old_plan(monkeypatch):
    robot, state, clock, tick = settling_robot(monkeypatch)
    state['body_vel'] = [0.] * 6
    tick()
    robot._cancel_planning_settle()
    robot._navigation_epoch += 1
    clock[0] = 1.; tick()
    robot._send_vehicle_plan_from_current_state.assert_not_called()



def test_component_permission_masks_actual_published_commands():
    from builtin_interfaces.msg import Time
    from simlab.robot import Robot
    g = gate()
    g.simulated_components = frozenset({'vehicle'})
    g.startup_paused = True
    g.authorize({'manipulator'})
    r = Robot.__new__(Robot)
    r.execution_gate = g; r.prefix = 'robot_real_'; r.node = Mock()
    r.node.get_clock.return_value.now.return_value.to_msg.return_value = Time()
    r.vehicle_effort_command_publisher = Mock()
    r.manipulator_effort_command_publisher = Mock()
    r._publish_controller_performance_metrics = Mock()
    r._control_feedback_state = {}  # This masking-only fixture has no active reference.
    r.publish_vehicle_and_arm([10.]*6, [.1]*5)
    vehicle = r.vehicle_effort_command_publisher.publish.call_args.args[0]
    arm = r.manipulator_effort_command_publisher.publish.call_args.args[0]
    assert list(vehicle.interface_values[0].values) == [0.]*6
    assert list(arm.data) == [.1]*5
    g.stop()
    r.publish_vehicle_and_arm([10.]*6, [.1]*5)
    assert list(r.manipulator_effort_command_publisher.publish.call_args.args[0].data) == [0.]*5



def transition_robot():
    from simlab.robot import Robot
    r = Robot.__new__(Robot)
    r.node = Mock(); r.prefix = 'robot_1_'; r.sim_reset_hold = False
    r._last_state_received = time.monotonic()
    r.get_state = lambda: {'status': 'active'}
    r.execution_gate = gate()
    r.execution_gate.simulated_components = frozenset({'vehicle', 'manipulator'})
    r.execution_gate.robot = r
    r.release_sim_component_clients = {part: Mock() for part in ('vehicle', 'manipulator')}
    r.pause_sim_component_clients = {part: Mock() for part in ('vehicle', 'manipulator')}
    r._call_uvms_service = Mock()
    return r


def test_partial_release_failure_rolls_back_both_components():
    r = transition_robot(); g = r.execution_gate
    assert g.authorize()
    first = r._call_uvms_service.call_args.kwargs
    assert first['service_name'].endswith('release_sim_manipulator')
    first['on_success']()
    second = r._call_uvms_service.call_args.kwargs
    assert second['service_name'].endswith('release_sim_vehicle')
    second['on_failure']()
    pause = r._call_uvms_service.call_args_list[-2:]
    assert {call.kwargs['service_name'] for call in pause} == {
        '/robot_1_pause_sim_manipulator', '/robot_1_pause_sim_vehicle'}
    assert r.sim_reset_hold and not g.authorized
    pause[0].kwargs['on_success']()
    assert r.sim_reset_hold
    pause[1].kwargs['on_success']()
    assert not r.sim_reset_hold and g.startup_paused and not g.allows_output()


def test_stop_during_release_compensates_late_ack_without_releasing_next():
    r = transition_robot(); g = r.execution_gate
    assert g.authorize()
    release = r._call_uvms_service.call_args.kwargs
    g.stop()
    old_pause = r._call_uvms_service.call_args_list[-2:]
    release['on_success']()  # Service still executed despite local cancellation.
    current_pause = r._call_uvms_service.call_args_list[-2:]
    for call in old_pause:
        call.kwargs['on_success']()
    assert r.sim_reset_hold  # Old acknowledgements cannot clear the new barrier.
    assert not any(call.kwargs['service_name'].endswith('release_sim_vehicle')
                   for call in r._call_uvms_service.call_args_list)
    for call in current_pause:
        call.kwargs['on_success']()
    assert not g.authorized and g.startup_paused and not r.sim_reset_hold



def execution_robot(components=('vehicle', 'manipulator')):
    """Real gate and publication methods; only ROS endpoints are mocked."""
    import numpy as np
    from simlab.robot import Robot, ControlMode
    robot = Robot.__new__(Robot)
    robot.node = Mock()
    from builtin_interfaces.msg import Time
    robot.node.get_clock.return_value.now.return_value.to_msg.return_value = Time()
    robot.prefix = 'robot_1_'
    robot.world_frame = 'world'
    robot.control_mode = ControlMode.PLANNER
    robot.task_based_controller = False
    robot.ik_tool_axis = np.array([0., 0., 1.])
    robot._replay_is_active = lambda: False
    robot.sim_reset_hold = False
    robot._last_state_received = time.monotonic()
    state = {'status': 'active', 'pose': np.array([1., 2., -3., .2, -.3, .4]),
             'q': np.array([.4, .5, .6, .7])}
    robot.get_state = lambda: state
    robot.arm = SimpleNamespace()
    robot.planner = None
    robot.planner_action_client = Mock()
    robot.vehicle_cart_traj = SimpleNamespace(active=True)
    robot.active_controller_instance = Mock(return_value=None)
    robot.cancel_simulation_release = Mock()
    robot.release_simulation = Mock()
    robot.vehicle_effort_command_publisher = Mock()
    robot.manipulator_effort_command_publisher = Mock()
    robot._publish_controller_performance_metrics = Mock()
    g = gate(False)
    g.robot = robot
    robot.execution_gate = g
    if components:
        assert g.authorize(components)
    return robot, g, state



def handoff_robot(monkeypatch):
    import threading
    robot, gate, state = execution_robot()
    robot.controller_lock = threading.Lock()
    robot._pending_mode_toggle = False
    robot._joystick_disconnected = False
    robot.has_joystick_interface = True
    robot._control_interval = 1. / 150.
    robot.reset_vehicle_command_yaw_memory = Mock()
    robot.publish_commands = Mock()
    robot.arm.q_command = [9.] * 4
    robot.arm.dq_command = [8.] * 4
    robot.arm.ddq_command = [7.] * 4
    robot.arm.grasp_command = 6.
    state['grasper_q'] = [.2]
    robot._zero_teleop_commands()
    robot.on_control_mode_changed = Mock()
    return robot, gate, state



@pytest.mark.parametrize('mode', ['planner', 'teleop'])
def test_disconnected_joystick_only_stops_its_active_control_mode(monkeypatch, mode):
    from simlab.robot import ControlMode
    robot, gate, _ = handoff_robot(monkeypatch)
    robot.control_mode = ControlMode(mode)
    robot._joystick_disconnected = True
    robot.stop_execution = Mock()
    robot.joystick_read_callback()
    assert robot.stop_execution.called == (mode == 'teleop')
    assert not robot.has_joystick_interface
    assert gate.authorized # no background-thread gate mutation



def test_scene_transition_preserves_existing_output_but_blocks_new_authorization():
    g = gate(False)
    assert g.authorize()
    g.robot.scene_switch_hold = True
    assert g.ready()
    assert g.allows_output()
    assert not g.authorize()



def test_unrelated_controller_failure_does_not_cancel_vehicle_joystick():
    from concurrent.futures import Future
    g = gate(False)
    g.robot.prefix = 'robot_real_'
    g.robot.stop_on_control_fault = Mock(side_effect=lambda _: g.stop())
    assert g.authorize(('vehicle',))
    g.query = None; g.last_status = None; g.publisher = Mock()
    g.client = Mock(); g.client.service_is_ready.return_value = True
    future = Future(); g.client.call_async.return_value = future
    g.poll()
    future.set_result(SimpleNamespace(controller=[
        SimpleNamespace(name='vehicle_effort_controller_robot_real_', state='active'),
        SimpleNamespace(name='manipulation_effort_controller_robot_real_', state='inactive')]))
    assert not g.controllers_ready
    assert g.authorized and g.allows_output('vehicle')
    g.robot.stop_on_control_fault.assert_not_called()


def test_requested_controller_failure_still_cancels_combined_execution():
    from concurrent.futures import Future
    g = gate(False)
    g.robot.prefix = 'robot_real_'
    g.robot.stop_on_control_fault = Mock(side_effect=lambda _: g.stop())
    assert g.authorize(('vehicle', 'manipulator'))
    g.query = None; g.last_status = None; g.publisher = Mock()
    g.client = Mock(); g.client.service_is_ready.return_value = True
    future = Future(); g.client.call_async.return_value = future
    g.poll()
    future.set_result(SimpleNamespace(controller=[
        SimpleNamespace(name='vehicle_effort_controller_robot_real_', state='active')]))
    assert not g.authorized and not g.allows_output('vehicle')
    g.robot.stop_on_control_fault.assert_called_once_with('Command controllers became inactive')
