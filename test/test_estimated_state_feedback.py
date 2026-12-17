import time
"""Truth and posterior deliberately disagree: feedback must use the posterior."""
from types import SimpleNamespace
import numpy as np
import pytest
from control_msgs.msg import DynamicJointState, InterfaceValue
from simlab.robot import Robot, Manipulator, Axis_Interface_names


def control_node(stamp_ns=0):
    from unittest.mock import Mock
    from rclpy.time import Time
    node = Mock()
    node.get_clock().now.return_value = Time(nanoseconds=stamp_ns)
    return node


def make_feedback():
    arm = Manipulator.__new__(Manipulator)
    arm.joints = ['e', 'd', 'c', 'b']
    arm.grasper = ['a']
    arm.alpha_axis_e = 'e'
    robot = Robot.__new__(Robot)
    robot.arm = arm
    robot.floating_base_IOs = 'vehicle'
    robot.arm_IOs = 'arm'
    arm.arm_IOs = robot.arm_IOs
    robot.status = 'inactive'
    robot.prefix = 'robot_1_'
    robot.sim_time = 0.0
    robot.mocap_latest = None
    robot.vehicle_J = lambda _: SimpleNamespace(full=lambda: np.eye(6))
    msg = DynamicJointState()
    vehicle = {value: 0.0 for key, value in vars(Axis_Interface_names).items()
               if key.startswith('floating_')}
    vehicle.update({'sim_time': 1.0, 'sensor_noise_enabled': 1.0})
    for key in list(vehicle):
        if 'estimate' in key: vehicle[key] = .25
    # Truth exists and is very different; never select it or fall back to it.
    vehicle.update({k: 99.0 for k in ['position.x','position.y','position.z',
        'roll','pitch','yaw','velocity.x','velocity.y','velocity.z',
        'angular_velocity.x','angular_velocity.y','angular_velocity.z',
        'linear_acceleration.x','linear_acceleration.y','linear_acceleration.z',
        'angular_acceleration.x','angular_acceleration.y','angular_acceleration.z']})
    fields = {'vehicle': vehicle, 'arm': {'payload.mass': 0., 'gravity': 9.81,
        'control_power_abs': 0., 'control_energy_abs': 0.}}
    for joint in arm.joints + arm.grasper:
        fields[joint] = {'position':99., 'velocity':99., 'filtered_position':.4,
            'filtered_velocity':.2, 'estimated_acceleration':.1, 'effort':0., 'sim_period':.005}
    for name, values in fields.items():
        msg.joint_names.append(name)
        msg.interface_values.append(InterfaceValue(interface_names=list(values), values=list(values.values())))
    return robot, msg


def add_disturbance_feedback(msg, io_name, components, *, arm=False):
    row = msg.interface_values[msg.joint_names.index(io_name)]
    fields = dict(zip(row.interface_names, row.values))
    fields['estimator_valid'] = 1.
    for i, key in enumerate(components):
        fields['estimated_disturbance.' + key] = float(i+1)
    for i in range(len(components)):
        for j in range(len(components)):
            fields[f'estimated_disturbance.covariance.{i}.{j}'] = .2 if i == j else .01
    if arm:
        for axis in 'edcb':
            fields['estimator_disturbance_observable.' + axis] = 1.
            fields['estimator_joint_locked.' + axis] = 0.
            fields['estimator_joint_at_limit.' + axis] = 0.
        fields['estimator_joint_locked.d'] = 1.
        fields['estimator_joint_at_limit.c'] = 1.
    row.interface_names, row.values = list(fields), list(fields.values())


@pytest.mark.parametrize('missing', [None, 'imu_valid', 'pressure_valid', 'dvl_valid', 'estimator_valid'])
def test_navigation_status_remains_visible_as_telemetry(missing):
    robot, msg = make_feedback()
    row = msg.interface_values[msg.joint_names.index('vehicle')]
    for key in ('imu_valid', 'pressure_valid', 'dvl_valid', 'estimator_valid'):
        row.interface_names.append('navigation.' + key)
        row.values.append(0. if key == missing else 1.)
    robot.update_state(msg)
    for key in ('imu_valid', 'pressure_valid', 'dvl_valid', 'estimator_valid'):
        assert robot.navigation_feedback[key] == (key != missing)


def test_disturbances_available_in_normal_state_snapshot():
    robot, msg = make_feedback()
    msg.header.stamp.sec, msg.header.stamp.nanosec = 12, 345
    add_disturbance_feedback(msg, 'vehicle',
                             ('force.x', 'force.y', 'force.z', 'torque.x', 'torque.y', 'torque.z'))
    add_disturbance_feedback(msg, 'arm', tuple('torque.' + a for a in 'edcb'), arm=True)
    robot.update_state(msg)
    state = robot.get_state()
    vehicle, arm = state['vehicle_disturbance'], state['arm_disturbance']
    assert vehicle['valid'] and arm['valid']
    assert vehicle['mean'] == (1., 2., 3., 4., 5., 6.)
    assert arm['mean'] == (1., 2., 3., 4.)
    assert vehicle['covariance'][0][1] == .01  # Correlation is retained.
    assert vehicle['stamp_ns'] == arm['stamp_ns'] == 12_000_000_345
    assert vehicle['observable'] is None  # No per-axis guarantee exported.
    assert arm['observable'] == (True, False, False, True)
    # Snapshots cannot mutate the stored feedback or a different robot.
    vehicle['valid'] = False
    assert robot.get_state()['vehicle_disturbance']['valid']
    other, other_msg = make_feedback()
    other.update_state(other_msg)
    assert not other.get_state()['vehicle_disturbance']['valid']
    # Missing exports replace old data explicitly; never retain a prior load.
    _, missing = make_feedback()
    robot.update_state(missing)
    assert robot.get_state()['vehicle_disturbance']['mean'] is None
    assert robot.get_state()['arm_disturbance']['mean'] is None


@pytest.mark.parametrize('field,value', [
    ('estimator_valid', 0.),
    ('estimated_disturbance.force.x', float('nan')),
    ('estimated_disturbance.covariance.0.1', .9),
    ('estimated_disturbance.covariance.0.0', -1.),
])
def test_invalid_disturbance_does_not_break_motion_feedback(field, value):
    robot, msg = make_feedback()
    add_disturbance_feedback(msg, 'vehicle',
                             ('force.x', 'force.y', 'force.z', 'torque.x', 'torque.y', 'torque.z'))
    row = msg.interface_values[msg.joint_names.index('vehicle')]
    row.values[row.interface_names.index(field)] = value
    robot.update_state(msg)
    assert not robot.get_state()['vehicle_disturbance']['valid']
    assert robot.get_state()['body_vel'] == [.25]*6


def test_shared_disturbance_covariance_rejects_indefinite_and_accepts_singular():
    from builtin_interfaces.msg import Time
    from simlab.disturbance_feedback import disturbance_state, VEHICLE_COMPONENTS
    fields = {'estimator_valid': 1.}
    fields.update({'estimated_disturbance.'+key: 0. for key in VEHICLE_COMPONENTS})
    fields.update({f'estimated_disturbance.covariance.{i}.{j}': 0.
                   for i in range(6) for j in range(6)})
    # Zero covariance is positive semidefinite and must not be rejected by a
    # positive-definite Cholesky test in the transport decoder.
    assert disturbance_state(fields, Time())['valid']
    # Positive diagonals and symmetry do not establish a valid covariance.
    fields['estimated_disturbance.covariance.0.0'] = 1.
    fields['estimated_disturbance.covariance.1.1'] = 1.
    fields['estimated_disturbance.covariance.0.1'] = 2.
    fields['estimated_disturbance.covariance.1.0'] = 2.
    snapshot = disturbance_state(fields, Time())
    assert not snapshot['valid'] and snapshot['covariance'] is None
    assert snapshot['mean'] == (0.,)*6


def test_shared_feedback_uses_estimates_with_truth_present():
    robot, msg = make_feedback()
    robot.update_state(msg)
    np.testing.assert_array_equal(robot.ned_pose, [.25]*6)
    np.testing.assert_array_equal(robot.body_vel, [.25]*6)
    np.testing.assert_array_equal(robot.body_acc, [.25]*6)
    np.testing.assert_array_equal(robot.arm.q, [.4]*4)
    np.testing.assert_array_equal(robot.arm.dq, [.2]*4)
    assert robot.arm.grasper_q == [.4]
    assert robot.arm.grasper_q_dot == [.2]
    # This public snapshot is consumed by controllers, IK, hold and replay logic.
    state = robot.get_state()
    assert state['pose'] == [.25]*6
    assert state['body_vel'] == [.25]*6
    assert state['body_acc'] == [.25]*6
    assert state['q'] == [.4]*4
    assert state['dq'] == [.2]*4


def test_missing_estimate_never_falls_back_to_truth():
    robot, msg = make_feedback()
    values = msg.interface_values[0]
    i = values.interface_names.index('position_estimate.x')
    del values.interface_names[i]
    del values.values[i]
    with pytest.raises(ValueError):
        robot.update_state(msg)


@pytest.mark.parametrize('joint,field,bad', [
    ('vehicle', 'position_estimate.x', float('nan')),
    ('vehicle', 'angular_acceleration_estimate.z', float('inf')),
    ('a', 'estimated_acceleration', float('nan')),
    ('arm', 'gravity', float('nan')),
])
def test_invalid_sample_does_not_partially_commit(joint, field, bad):
    robot, msg = make_feedback()
    robot.update_state(msg)
    before = robot.get_state().copy()
    values = msg.interface_values[msg.joint_names.index('e')]
    values.values[values.interface_names.index('filtered_position')] = 12.0
    values = msg.interface_values[msg.joint_names.index(joint)]
    values.values[values.interface_names.index(field)] = bad
    with pytest.raises(ValueError):
        robot.update_state(msg)
    assert robot.get_state() == before


def test_missing_late_field_does_not_partially_commit():
    robot, msg = make_feedback()
    robot.update_state(msg)
    before = robot.get_state().copy()
    values = msg.interface_values[msg.joint_names.index('a')]
    i = values.interface_names.index('effort')
    del values.interface_names[i]
    del values.values[i]
    with pytest.raises(ValueError):
        robot.update_state(msg)
    assert robot.get_state() == before


def test_listener_rejects_sample_without_refreshing_age(monkeypatch):
    from unittest.mock import Mock
    robot, msg = make_feedback()
    robot.node = Mock()
    robot.listener_callback(msg)
    previous = robot._last_state_received
    values = msg.interface_values[0]
    values.values[values.interface_names.index('position_estimate.x')] = float('nan')
    robot.listener_callback(msg)
    assert robot._feedback_fault
    assert robot._last_state_received == previous
    values.values[values.interface_names.index('position_estimate.x')] = .25
    robot.listener_callback(msg)
    assert not robot._feedback_fault
    assert robot._last_state_received >= previous


@pytest.mark.parametrize('fault,last_received', [(True, 10.), (False, 9.)])
def test_feedback_failure_cancels_once_and_publishes_zero(monkeypatch, fault, last_received):
    from unittest.mock import Mock
    monkeypatch.setattr('simlab.robot.time.monotonic', lambda: 10.)
    robot = Robot.__new__(Robot)
    robot._feedback_fault = fault
    robot._last_state_received = last_received
    robot._feedback_stale_since = 9.0
    robot.prefix = 'robot_1_'
    robot.node = control_node()
    robot.abrupt_planner_stop = Mock()
    robot.cancel_replay_settle = Mock()
    robot._zero_teleop_commands = Mock()
    controller = Mock()
    robot.active_controller_instance = Mock(return_value=controller)
    robot.publish_commands = Mock()
    robot.get_state = Mock()
    robot._control_tick = time.monotonic() - .01
    robot.control_loop_callback()
    robot._control_tick = time.monotonic() - .01
    robot.control_loop_callback()
    robot.abrupt_planner_stop.assert_called_once()
    controller.mark_reset_failed.assert_called_once()
    robot.get_state.assert_not_called()
    assert robot.publish_commands.call_count == 2
    robot.publish_commands.assert_called_with([0.] * 6, [0.] * 5)


def test_executor_delay_suppresses_command_then_allows_feedback_to_drain(monkeypatch):
    from unittest.mock import Mock
    monkeypatch.setattr('simlab.robot.time.monotonic', lambda: 10.)
    robot = Robot.__new__(Robot)
    robot.node = control_node()
    robot._last_state_received = 9.
    robot.publish_vehicle_and_arm = Mock()
    robot.abrupt_planner_stop = Mock()
    robot._control_tick = time.monotonic() - .01
    robot.control_loop_callback()
    robot.publish_vehicle_and_arm.assert_called_once_with([0.] * 6, [0.] * 5)
    robot.abrupt_planner_stop.assert_not_called()
    # The queued valid update arrives before the next timer callback. No plan
    # cancellation or reference rewrite is allowed for this scheduling delay.
    robot._last_state_received = 10.
    robot.node = control_node(10_000_000_000)
    robot.get_state = Mock(return_value={'status': 'inactive'})
    robot._control_tick = time.monotonic() - .01
    robot.control_loop_callback()
    robot.abrupt_planner_stop.assert_not_called()
    assert robot._feedback_stale_since is None





def test_fresh_queued_feedback_does_not_admit_long_control_gap(monkeypatch):
    from unittest.mock import Mock
    monkeypatch.setattr('simlab.robot.time.monotonic', lambda: 10.)
    robot = Robot.__new__(Robot)
    robot._control_tick = 9.
    robot._last_state_received = 10.
    robot.node = control_node()
    robot.stop_execution = Mock()
    robot.get_state = Mock()
    robot.control_loop_callback()
    robot.stop_execution.assert_called_once()
    robot.get_state.assert_not_called()
    assert 'callback gap' in robot.node.get_logger().error.call_args.args[0]


def test_stop_exception_cannot_skip_simulation_fault_pause(monkeypatch):
    from unittest.mock import Mock
    robot = Robot.__new__(Robot)
    robot.node = Mock()
    robot.stop_execution = Mock(side_effect=RuntimeError('broken cleanup'))
    pause = Mock()
    monkeypatch.setattr(Robot, 'pause_simulation_on_fault', pause)
    robot.stop_on_control_fault('controller failure')
    pause.assert_called_once_with(robot)


def test_ros_time_control_uses_same_clock_as_timer(monkeypatch):
    from unittest.mock import Mock
    robot = Robot.__new__(Robot)
    robot.node = Mock()
    robot.node.get_clock().now().nanoseconds = 10_020_000_000
    robot._control_uses_ros_time = True
    robot._control_tick = 10.
    monkeypatch.setattr('simlab.robot.time.monotonic', lambda: 500.)
    run = Mock()
    monkeypatch.setattr(Robot, '_control_loop_impl', run)
    robot.control_loop_callback()
    assert robot._control_interval == pytest.approx(.02)
    run.assert_called_once_with(robot)


def test_first_callback_only_establishes_time_origin(monkeypatch):
    from unittest.mock import Mock
    robot = Robot.__new__(Robot)
    robot.node = control_node()
    robot._control_tick = None
    run = Mock()
    monkeypatch.setattr(Robot, '_control_loop_impl', run)
    monkeypatch.setattr('simlab.robot.time.monotonic', lambda: 100.)
    robot.control_loop_callback()
    run.assert_not_called()
    assert robot._control_tick == 100.


def test_real_ros_clock_timer_rates_pause_and_jumps():
    """Clock/timer integration coverage; this does not simulate a plant."""
    import json
    import numpy as np
    import rclpy
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rosgraph_msgs.msg import Clock as ClockMessage
    from unittest.mock import Mock
    from simlab.robot import Robot, ControlMode

    context = Context()
    rclpy.init(context=context, domain_id=94)
    node = Node('controller_clock_contract_test', context=context,
                parameter_overrides=[Parameter('use_sim_time', value=True)])
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(node)
    publisher = node.create_publisher(ClockMessage, '/clock', 10)
    r = Robot.__new__(Robot)
    r.node = node
    r._control_uses_ros_time = True
    r._control_tick = None
    r.sim_reset_hold = False
    r.control_mode = ControlMode.ARM_HOLD
    r.get_state = lambda: dict(status='active', dt=0.)
    r.stop_execution = Mock()
    samples = []
    r.publish_arm_hold = lambda state: samples.append(
        (node.get_clock().now().nanoseconds, state['dt']))
    timer = node.create_timer(1. / 150., r.control_loop_callback, clock=node.get_clock())
    matrix = []

    def advance(stamp):
        message = ClockMessage()
        message.clock.sec, message.clock.nanosec = divmod(stamp, 1_000_000_000)
        publisher.publish(message)
        deadline = time.monotonic() + 2.
        while node.get_clock().now().nanoseconds != stamp:
            assert time.monotonic() < deadline, '/clock delivery timed out'
            executor.spin_once(timeout_sec=.01)
        # Dispatch the timer awakened by the /clock subscription callback.
        for _ in range(3):
            executor.spin_once(timeout_sec=0.)

    try:
        deadline = time.monotonic() + 5.
        while publisher.get_subscription_count() == 0:
            assert time.monotonic() < deadline, '/clock discovery timed out'
            executor.spin_once(timeout_sec=.01)
        stamp = 1_000_000_000
        advance(stamp)
        for rate in [.5, 1., 2., 5.]:
            start = len(samples)
            wall_start = time.monotonic()
            ros_start = stamp
            while time.monotonic() - wall_start < .3 / rate:
                time.sleep(.001 / rate)
                stamp = ros_start + round((time.monotonic()-wall_start)*rate*1e9)
                advance(stamp)
            wall_elapsed = time.monotonic() - wall_start
            observed = samples[start:]
            assert len(observed) >= 35
            intervals = np.array([row[1] for row in observed])
            assert np.all((intervals > 0.) & (intervals <= .03))
            # Elapsed dt follows ROS timestamps even as wall delivery rate changes.
            for previous, current in zip(observed, observed[1:]):
                assert abs(current[1] - (current[0]-previous[0])*1e-9) < 1e-9
            matrix.append(dict(rate=rate, callbacks=len(observed),
                               ros_seconds=(stamp-ros_start)*1e-9, wall_seconds=wall_elapsed,
                               dt_min=float(intervals.min()), dt_max=float(intervals.max())))
        calls = len(samples)
        deadline = time.monotonic() + .1
        while time.monotonic() < deadline:
            executor.spin_once(timeout_sec=.005)
        assert len(samples) == calls
        assert r.stop_execution.call_count == 0
        matrix.append(dict(case='paused', callbacks=0, faults=0))

        before = len(samples)
        stamp -= 500_000_000
        advance(stamp)
        # Establish the new closed epoch before testing an independent gap.
        for _ in range(20):
            stamp += 2_000_000
            advance(stamp)
        assert r.stop_execution.call_count == 1
        # The negative interval must never reach the controller.
        assert all(dt > 0. for _, dt in samples[before:])
        matrix.append(dict(case='backwards_jump', faults=1))

        before = len(samples)
        stamp += 1_000_000_000
        advance(stamp)
        assert r.stop_execution.call_count == 2
        assert len(samples) == before
        matrix.append(dict(case='forward_gap', faults=1, controller_calls=0))
        print('CLOCK_MATRIX ' + json.dumps(matrix))
    finally:
        node.destroy_timer(timer)
        executor.remove_node(node)
        executor.shutdown()
        node.destroy_node()
        context.shutdown()


def test_scene_transaction_keeps_control_and_watchdog_running(monkeypatch):
    from unittest.mock import Mock
    robot = Robot.__new__(Robot)
    robot.node = control_node()
    robot._control_tick = 10.
    robot.scene_switch_hold = True
    run, fault = Mock(), Mock()
    monkeypatch.setattr(Robot, '_control_loop_impl', run)
    monkeypatch.setattr(Robot, 'stop_on_control_fault', fault)
    monkeypatch.setattr('simlab.robot.time.monotonic', lambda: 10.02)
    robot.control_loop_callback()
    run.assert_called_once_with(robot)
    fault.assert_not_called()
    monkeypatch.setattr('simlab.robot.time.monotonic', lambda: 11.)
    robot.control_loop_callback()
    fault.assert_called_once()


def state_frame(msg, step, stamp=101, generation=3, parts=('vehicle', 'arm')):
    msg.header.stamp.sec = 0
    msg.header.stamp.nanosec = stamp
    for part in parts:
        row = msg.interface_values[msg.joint_names.index(part)]
        fields = dict(zip(row.interface_names, row.values))
        fields.update(sim_generation=float(generation), estimator_step=float(step))
        row.interface_names, row.values = list(fields), list(fields.values())
    return msg


def releasing_robot():
    from unittest.mock import Mock
    robot, msg = make_feedback()
    robot.node = Mock()
    robot.node.get_clock().now().nanoseconds = 100
    robot.sim_reset_hold = True
    robot.simulated_components = {'vehicle', 'manipulator'}
    robot.release_sim_component_clients = {'vehicle': Mock(), 'manipulator': Mock()}
    robot.pause_sim_component_clients = {'vehicle': Mock(), 'manipulator': Mock()}
    robot._call_uvms_service = Mock()
    robot.listener_callback(state_frame(msg, 10, stamp=99))
    success = Mock()
    robot.release_simulation(on_success=success)
    robot._call_uvms_service.call_args.kwargs['on_success']()
    robot._call_uvms_service.call_args.kwargs['on_success']()
    return robot, success


@pytest.mark.parametrize('step,stamp,generation,parts', [
    (10, 101, 3, ('vehicle', 'arm')),  # A new header is not a new plant state.
    (11, 100, 3, ('vehicle', 'arm')),  # Predates the release acknowledgement.
    (11, 101, 4, ('vehicle', 'arm')),  # Unexpected reset generation.
    (11, 101, 3, ('vehicle',)),       # Both released components must advance.
])
def test_resume_waits_for_new_coherent_state_frame(step, stamp, generation, parts):
    robot, success = releasing_robot()
    _, msg = make_feedback()
    robot.listener_callback(state_frame(msg, step, stamp, generation, parts))
    success.assert_not_called()
    assert robot.sim_reset_hold
    _, msg = make_feedback()
    robot.listener_callback(state_frame(msg, 11))
    success.assert_called_once()
    assert not robot.sim_reset_hold
    assert robot._state_feedback_pending is None
    robot.listener_callback(state_frame(msg, 12, stamp=102))
    success.assert_called_once()


def test_invalid_motion_state_cannot_complete_resume():
    robot, success = releasing_robot()
    _, msg = make_feedback()
    state_frame(msg, 11)
    row = msg.interface_values[msg.joint_names.index('e')]
    row.values[row.interface_names.index('filtered_position')] = float('nan')
    robot.listener_callback(msg)
    success.assert_not_called()
    assert robot.sim_reset_hold and robot._feedback_fault


def test_cancel_during_state_wait_cannot_complete_release():
    robot, success = releasing_robot()
    robot.cancel_simulation_release()
    assert robot._state_feedback_pending is None
    _, msg = make_feedback()
    robot.listener_callback(state_frame(msg, 11))
    success.assert_not_called()
    assert robot.sim_reset_hold and robot._simulation_pause_pending


@pytest.mark.parametrize('invalid', [False, True])
def test_idle_feedback_failure_waits_without_cancelling_execution(invalid):
    from unittest.mock import Mock
    robot = Robot.__new__(Robot)
    robot.execution_gate = SimpleNamespace(authorized=False, releasing=False)
    robot._feedback_fault = invalid
    robot._last_state_received = time.monotonic() - 2.
    robot.publish_commands = Mock()
    robot.abrupt_planner_stop = Mock()
    robot.active_controller_instance = Mock()
    for _ in range(5):
        robot._control_loop_impl()
    robot.publish_commands.assert_called_with([0.] * 6, [0.] * 5)
    robot.abrupt_planner_stop.assert_not_called()
    robot.active_controller_instance.assert_not_called()
