import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from geometry_msgs.msg import Pose
from builtin_interfaces.msg import Time
from rclpy.time import Time as RclpyTime

from simlab.robot import Robot, ControlMode, ControllerSpec
from simlab.reference_targets import ReferenceTargetPublisher
from simlab.performance_metrics import ControllerPerformanceMetrics


def publication_fixture(robot, stamp_ns=100_000_000_000):
    """Exercise actual post-command reference publication with no ROS outputs."""
    robot.node.get_clock().now.return_value = RclpyTime(nanoseconds=stamp_ns)
    robot.vehicle_effort_command_publisher = Mock()
    robot.manipulator_effort_command_publisher = Mock()
    robot._last_state_received = time.monotonic()
    robot._apply_menu_grasper_effort = lambda values: list(values)
    robot.publish_commands = Mock(wraps=robot.publish_commands)


def test_whole_body_control_publishes_executed_world_sample_without_frame_roundtrip():
    from simlab.motion_planning.trajectory_generators.whole_body import WholeBodyTrajectory
    robot = Robot.__new__(Robot)
    robot.node = Mock()
    robot.prefix, robot.map_frame, robot.world_frame = 'robot_1_', 'robot_1_map', 'world'
    robot.sim_reset_hold = False
    robot.control_mode = ControlMode.PLANNER
    robot._planner_output_enabled = True
    robot._control_interval = 1. / 150.
    robot.pose_command = [0.] * 6
    robot.arm = SimpleNamespace(grasp_command=.0004)
    state = dict(status='active', sim_time=1., pose=[0.] * 6, body_vel=[0.] * 6,
                 q=[3.1, .7, .4, 2.1], dq=[0.] * 4, grasper_q=[.0004], grasper_qdot=[0.])
    robot.get_state = lambda: state
    robot.active_controller_instance = lambda: None
    robot.vehicle_controller_fn = Mock(return_value=[0.] * 6)
    robot.arm_controller_fn = Mock(return_value=[0.] * 5)
    robot.world_nwu_to_map_ned = lambda xyz, quat: (np.asarray(xyz), np.zeros(3))
    robot.try_transform_pose = Mock(side_effect=AssertionError('redundant world-frame conversion'))
    robot.reference_pub = Mock()
    publication_fixture(robot)
    robot._execution_now = Mock(side_effect=[10., 10.5])
    sampler = WholeBodyTrajectory([
        [1., 2., -2., 1., 0., 0., 0., 3.1, .7, .4, 2.1],
        [1.2, 2.1, -2., 1., 0., 0., 0., 3.1, .8, .5, 2.1]], [1.])
    robot._whole_body_motion = dict(sampler=sampler, clock=None, previous=None,
        guard=lambda: None, grasper=np.array([.0004]), finished=False)
    robot._control_loop_impl()
    robot.node.get_clock().now.return_value = RclpyTime(nanoseconds=100_500_000_000)
    robot._control_loop_impl()
    used = robot._whole_body_motion['reference']
    published = robot.reference_pub.publish_issued.call_args.args[0]
    np.testing.assert_allclose(published.reference['world_pose'], used.vehicle_pose)
    np.testing.assert_allclose(published.reference['q'][:4], used.arm_position)
    np.testing.assert_allclose(published.reference['dq'][:4], used.arm_velocity)
    assert len(published.reference['q']) == 5
    assert published.reference_stamp_ns == 100_500_000_000
    assert published.command_stamp_ns == 100_500_000_000
    robot.reference_pub.publish_targets.assert_not_called()
    robot.try_transform_pose.assert_not_called()


def test_replay_message_is_fresh_and_transforms_body_derivatives():
    node = Mock()
    publisher = ReferenceTargetPublisher(node, 'robot_1_')
    publisher._last_msg = object()  # A stale planner cache must not be accessed.
    pose = Pose()
    pose.position.x = 10.
    pose.orientation.w = 1.
    publisher.publish_targets(
        stamp_msg=Time(sec=42), world_pose=pose,
        target_ned_pose=[1., 2., 3., 0., 0., 0.],
        target_body_vel=[2., 0., 0., 0., 0., 1.],
        target_body_acc=[1., 0., 0., 0., 0., 2.],
        q_ref=[1.] * 5, dq_ref=[2.] * 5, ddq_ref=[3.] * 5,
    )
    msg = publisher.pub_targets.publish.call_args.args[0]
    assert msg.header.frame_id == 'world'
    assert msg.header.stamp.sec == 42
    assert msg.world_pose.position.x == 10.
    assert list(msg.arm_position) == [1.] * 5
    assert list(msg.arm_velocity) == [2.] * 5
    assert list(msg.arm_acceleration) == [3.] * 5
    assert msg.world_twist.linear.x == 2.
    assert msg.world_twist.angular.z == -1.
    assert msg.world_accel.linear.x == 1.
    assert msg.world_accel.linear.y == -2.  # omega cross v, then FRD -> FLU
    assert msg.world_accel.angular.z == -2.


@pytest.mark.parametrize('vehicle_mode,arm_mode,tf_ready', [
    pytest.param('track_reference', 'track_reference', True, id='tracked-both'),
    pytest.param('hold_initial', 'hold_initial', True, id='held-both-prepared-controller'),
    pytest.param('track_reference', 'hold_initial', False, id='feedback-without-tf'),
    pytest.param('replay_command', 'zero_command', True, id='open-vehicle-zero-arm'),
    pytest.param('zero_command', 'replay_command', False, id='zero-vehicle-open-arm'),
    pytest.param('hold_initial', 'replay_command', True, id='held-vehicle-open-arm'),
    pytest.param('replay_command', 'track_reference', True, id='open-vehicle-tracked-arm'),
    pytest.param('zero_command', 'zero_command', True, id='zero-both'),
])
def test_replay_publishes_controller_inputs_without_changing_commands(vehicle_mode, arm_mode, tf_ready):
    robot = Robot.__new__(Robot)
    robot.node = Mock()
    robot.prefix, robot.map_frame, robot.world_frame = 'robot_1_', 'robot_1_map', 'world'
    robot.sim_reset_hold = False
    robot.control_mode = ControlMode.REPLAY
    state = dict(status='active', sim_time=1., pose=[0.] * 6,
                 body_vel=[0.] * 6, q=[0.] * 4, dq=[0.] * 4,
                 grasper_q=[0.], grasper_qdot=[0.], dt=.01)
    robot.get_state = lambda: state
    spec = ControllerSpec('PID', vehicle_fn=Mock(return_value=[11.] * 6),
                          arm_fn=Mock(return_value=[12.] * 5))
    robot._controllers = {'PID': spec}
    replay = SimpleNamespace(
        enabled=True, set_sim_time=Mock(), current_sample_index=lambda: 7,
        feedback_controller_name=lambda: 'PID',
        vehicle_subsystem_mode=lambda: vehicle_mode,
        manipulator_subsystem_mode=lambda: arm_mode,
        vehicle_reference_at=Mock(return_value=([1.] * 6, [2.] * 6, [3.] * 6)),
        arm_reference_at=Mock(return_value=([4.] * 5, [5.] * 5, [6.] * 5)),
        tool_reference_at=lambda _: (np.array([.25]*6),np.array([.15]*3)),
        initial_vehicle_pose=lambda: [7.] * 6,
        initial_manipulator_position=lambda: [8.] * 5,
        vehicle_command_at=lambda _: [9.] * 6, arm_command_at=lambda _: [10.] * 5,
    )
    robot.active_controller_instance = lambda: replay
    robot.continuous_vehicle_reference_pose = lambda pose, **_: np.asarray(pose)
    world_pose = Pose()
    world_pose.orientation.w = 1.
    robot.try_transform_pose = Mock(return_value=world_pose if tf_ready else None)
    robot.reference_pub = Mock()
    publication_fixture(robot)
    robot._control_tick = time.monotonic() - .01
    robot.control_loop_callback()
    supported = ('track_reference', 'hold_initial')
    if vehicle_mode in supported and arm_mode in supported:
        reference = robot._replay_tracking_reference
        if vehicle_mode == arm_mode == 'track_reference':
            np.testing.assert_array_equal(reference['tool_pose'],[.25]*6)
            np.testing.assert_array_equal(reference['tool_velocity'],[.15]*3)
        vehicle = spec.vehicle_fn.call_args.kwargs
        arm = spec.arm_fn.call_args.kwargs
        for metric, control in [('pose', 'target_pos'), ('body_vel', 'target_vel'), ('body_acc', 'target_acc')]:
            np.testing.assert_array_equal(reference[metric], vehicle[control])
        for metric, control in [('q', 'q_ref'), ('dq', 'dq_ref'), ('ddq', 'ddq_ref')]:
            np.testing.assert_array_equal(reference[metric], arm[control])
    else:
        assert robot._replay_tracking_reference is None
    if tf_ready and vehicle_mode in supported and arm_mode in supported:
        issued = robot.reference_pub.publish_issued.call_args.args[0]
        args = issued.reference
        vehicle = spec.vehicle_fn.call_args.kwargs
        arm = spec.arm_fn.call_args.kwargs
        for published, used in [('pose', 'target_pos'), ('body_vel', 'target_vel'), ('body_acc', 'target_acc')]:
            np.testing.assert_array_equal(args[published], vehicle[used])
        for published, used in [('q', 'q_ref'), ('dq', 'dq_ref'), ('ddq', 'ddq_ref')]:
            np.testing.assert_array_equal(args[published], arm[used])
        assert issued.command_stamp_ns is not None
        assert robot.try_transform_pose.call_args.kwargs['source_frame'] == 'robot_1_map'
    else:
        robot.reference_pub.publish_issued.assert_not_called()
    robot.reference_pub.publish_targets.assert_not_called()
    expected_vehicle = 11. if vehicle_mode in supported else (9. if vehicle_mode == 'replay_command' else 0.)
    expected_arm = 12. if arm_mode in supported else (10. if arm_mode == 'replay_command' else 0.)
    robot.publish_commands.assert_called_once_with([expected_vehicle] * 6, [expected_arm] * 5)


@pytest.mark.parametrize('reference', [None, dict(pose=[1.] * 6)])
def test_metrics_never_use_planner_cache_for_replay(reference):
    robot = Robot.__new__(Robot)
    robot.node = Mock()
    robot.node.get_clock().now.return_value = RclpyTime(nanoseconds=100_000_000_000)
    robot._last_state_received = time.monotonic()
    robot.get_state = lambda: dict(status='active', sim_time=1.,
        pose=[0.]*6, body_vel=[0.]*6, body_acc=[0.]*6, q=[0.]*4, dq=[0.]*4, ddq=[0.]*4)
    robot.sim_reset_hold = False
    robot.control_mode = ControlMode.REPLAY
    robot.pose_command = robot.body_vel_command = robot.body_acc_command = [999.] * 6
    robot.arm = SimpleNamespace(q_command=[999.] * 4, dq_command=[999.] * 4, ddq_command=[999.] * 4)
    robot._replay_tracking_reference = reference
    robot.performance_metrics = ControllerPerformanceMetrics()
    metrics = robot._update_controller_performance_metrics()
    assert metrics['active'] is (reference is not None)
    assert not metrics['valid'] and not metrics['tool_valid'] and not metrics['settled']
    issued = robot._issued_reference
    assert set(issued.reference) == set(reference or {})
    for key, values in (reference or {}).items():
        np.testing.assert_array_equal(issued.reference[key], values)


@pytest.mark.parametrize('available', [True, False])
def test_replay_pass_resets_selected_feedback_or_rejects_missing_controller(available):
    robot = Robot.__new__(Robot)
    robot.node = Mock()
    robot.control_mode = ControlMode.REPLAY
    robot.sim_reset_hold = False
    robot.get_state = lambda: dict(status='active', sim_time=1.)
    controller = SimpleNamespace(reset_controller_state=Mock()) if available else None
    robot.controller_instance = lambda name: controller
    robot.performance_metrics = Mock()
    robot.publish_commands = Mock()
    replay = SimpleNamespace(
        set_sim_time=Mock(), has_pending_auto_start=lambda: True,
        feedback_controller_name=lambda: 'OursQPOASES',
        vehicle_subsystem_mode=lambda: 'track_reference',
        manipulator_subsystem_mode=lambda: 'track_reference',
        start_playback=Mock(return_value=False), mark_reset_failed=Mock(), enabled=False)
    robot.active_controller_instance = lambda: replay
    robot._control_tick = time.monotonic() - .01
    robot.control_loop_callback()
    if available:
        controller.reset_controller_state.assert_called_once()
        robot.performance_metrics.reset.assert_called_once()
        replay.start_playback.assert_called_once_with(sim_time_sec=1.)
    else:
        replay.start_playback.assert_not_called()
        replay.mark_reset_failed.assert_called_once()
    robot.publish_commands.assert_called_once_with([0.] * 6, [0.] * 5)


def test_reset_waits_for_state_published_after_service_completion(monkeypatch):
    from simlab.robot import Robot
    from ros2_control_blue_reach_5.srv import ResetSimUvms
    from control_msgs.msg import DynamicJointState
    callbacks={};success=Mock();failure=Mock()
    robot=SimpleNamespace(sim_reset_hold=True,_reset_local_command_state=Mock(),prefix='robot_1_',
        node=Mock(),update_state=Mock(),_call_reset_state_service=lambda **kw:callbacks.update(kw))
    robot.node.get_clock.return_value.now.return_value.nanoseconds=100
    Robot.reset_simulation_with_state(robot,ResetSimUvms.Request(),success,failure)
    msg=DynamicJointState();msg.header.stamp.nanosec=99
    Robot.listener_callback(robot,msg)
    success.assert_not_called()
    callbacks['on_success']()
    Robot.listener_callback(robot,msg)
    success.assert_not_called()
    msg.header.stamp.nanosec=100
    Robot.listener_callback(robot,msg)
    success.assert_not_called()
    msg.header.stamp.nanosec=101
    Robot.listener_callback(robot,msg)
    success.assert_called_once();failure.assert_not_called()
    assert robot._state_feedback_pending is None
    Robot.listener_callback(robot,msg)
    success.assert_called_once()


def test_reset_feedback_timeout_holds_commands():
    from simlab.robot import Robot
    failure=Mock()
    robot=SimpleNamespace(_state_feedback_pending={'deadline':0.,'failure':failure},
        publish_commands=Mock(),node=Mock(),sim_reset_hold=False,get_state=Mock())
    robot._control_tick = time.monotonic() - .01
    Robot.control_loop_callback(robot)
    robot.publish_commands.assert_called_once_with([0.]*6,[0.]*5)
    robot.get_state.assert_not_called();failure.assert_called_once()
    assert robot.sim_reset_hold and robot._state_feedback_pending is None
