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



def test_invalid_motion_state_cannot_complete_resume():
    robot, success = releasing_robot()
    _, msg = make_feedback()
    state_frame(msg, 11)
    row = msg.interface_values[msg.joint_names.index('e')]
    row.values[row.interface_names.index('filtered_position')] = float('nan')
    robot.listener_callback(msg)
    success.assert_not_called()
    assert robot.sim_reset_hold and robot._feedback_fault
