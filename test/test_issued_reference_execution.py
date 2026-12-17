"""Offline execution-boundary integration; no ROS node or actuator is created."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import time

import numpy as np
import pytest
from rclpy.time import Time

from simlab.robot import Robot, ControlMode
from simlab.reference_runtime import ExecutionClock, ObserverRegistry
from simlab.reference_targets import ReferenceTargetPublisher
from simlab.performance_metrics import ControllerPerformanceMetrics
from simlab.motion_planning.kinematics.forward import (
    load_forward_kinematics, load_tool_geometric_jacobian)
from simlab.motion_planning.trajectory_generators.whole_body import WholeBodyTrajectory
from simlab.utils.frames import PoseX


def robot_fixture():
    robot = Robot.__new__(Robot)
    robot.prefix, robot.map_frame, robot.world_frame = 'robot_1_', 'robot_1_map', 'world'
    robot.node = Mock()
    ros_clock = SimpleNamespace(value=1_795_888_550_000_000_003)
    robot.node.get_clock().now.side_effect = lambda: Time(nanoseconds=ros_clock.value)
    robot._control_uses_ros_time = False
    robot._control_tick = 50.
    robot.execution_clock = ExecutionClock(monotonic_now=lambda: 50.01)
    robot.reference_observers = ObserverRegistry()
    robot._issued_reference = None
    robot._state_stamp_ns = ros_clock.value-5_000_000
    robot._last_state_received = time.monotonic()
    robot.control_mode, robot.sim_reset_hold = ControlMode.PLANNER, False
    robot.motion_reference_revision = 4
    robot.task_based_controller = True
    robot.pose_command = [0., 0., 2., 0., 0., 0.]
    robot.body_vel_command = robot.body_acc_command = [0.]*6
    robot.arm = SimpleNamespace(q_command=[3.1, .7, .4, 2.1],
        dq_command=[0.]*4, ddq_command=[0.]*4, grasp_command=.0004)
    state = dict(status='active', sim_time=1., pose=np.array(robot.pose_command),
        body_vel=np.zeros(6), body_acc=np.zeros(6), q=np.array(robot.arm.q_command),
        dq=np.zeros(4), ddq=np.zeros(4), grasper_q=[.0004], grasper_qdot=[0.])
    robot.get_state = lambda: dict(state)
    robot.performance_metrics = ControllerPerformanceMetrics()
    resource = Path(__file__).parents[1]/'resource'
    robot.fk_eval = load_forward_kinematics(resource)
    robot.tool_jacobian = load_tool_geometric_jacobian(resource)
    robot.vehicle_effort_command_publisher = Mock()
    robot.manipulator_effort_command_publisher = Mock()
    robot.performance_publisher = Mock()
    robot.reference_pub = ReferenceTargetPublisher(Mock(), robot.prefix)
    robot.reference_markers = Mock()
    robot.controller_trace = Mock()
    robot.stop_execution = Mock()
    robot._reference_plan_id = 'audit-plan'
    robot._apply_menu_grasper_effort = lambda values: list(values)
    return robot, state, ros_clock


def issue_known_command(robot, state):
    robot._control_feedback_state = dict(state)
    robot._control_feedback_stamp_ns = robot._state_stamp_ns
    robot._reference_world_pose = np.array([0., 0., -2., 1., 0., 0., 0.])
    robot._pending_issued_reference = Robot._capture_issued_reference(robot)
    Robot.publish_vehicle_and_arm(robot, [.1]*6, [.2]*5)


@pytest.mark.parametrize('failed_consumer', [
    'metrics calculation', 'metrics publication', 'reference publication',
    'controller trace', 'reference markers',
])
def test_optional_consumer_failure_keeps_valid_control_and_records_failed_observer(
        monkeypatch, failed_consumer):
    robot, state, _ = robot_fixture()
    if failed_consumer == 'metrics calculation':
        # A formerly valid arrival result must be revoked on this failed cycle.
        robot.performance_metrics._last_snapshot = dict(valid=True, tool_valid=True, settled=True)
        robot.fk_eval = Mock(side_effect=ValueError('FK observation unavailable'))
    elif failed_consumer == 'metrics publication':
        robot.performance_publisher.publish.side_effect = RuntimeError('metrics transport unavailable')
    elif failed_consumer == 'reference publication':
        robot.reference_pub.pub_targets.publish.side_effect = RuntimeError('reference transport unavailable')
    elif failed_consumer == 'controller trace':
        robot.controller_trace.kinematics.side_effect = RuntimeError('trace transport unavailable')
    else:
        robot.reference_markers.clear.side_effect = RuntimeError('marker transport unavailable')
    monkeypatch.setattr(Robot, '_control_loop_impl', lambda self: issue_known_command(self, state))
    pause = Mock()
    monkeypatch.setattr(Robot, 'pause_simulation_on_fault', pause)
    robot.control_loop_callback()
    robot.stop_execution.assert_not_called()
    pause.assert_not_called()
    robot.vehicle_effort_command_publisher.publish.assert_called_once()
    robot.manipulator_effort_command_publisher.publish.assert_called_once()
    assert robot._issued_reference.command_stamp_ns is not None
    assert not robot.reference_observers.status(failed_consumer).healthy
    # Later independent consumers are still serviced after another one fails.
    robot.controller_trace.kinematics.assert_called_once()
    robot.reference_markers.clear.assert_called_once()
    if failed_consumer == 'metrics calculation':
        metrics = robot.performance_metrics.snapshot()
        assert not metrics['valid'] and not metrics['tool_valid'] and not metrics['settled']
    else:
        # A transport/display failure cannot invalidate a successful internal
        # tracking calculation used by arrival monitoring.
        metrics = robot.performance_metrics.snapshot()
        assert metrics['valid'] and metrics['tool_valid']


@pytest.mark.parametrize('failed_actuator', ['vehicle', 'arm'])
def test_actuator_publication_failure_remains_fail_closed_and_never_commits(monkeypatch, failed_actuator):
    robot, state, _ = robot_fixture()
    publisher = (robot.vehicle_effort_command_publisher if failed_actuator == 'vehicle'
                 else robot.manipulator_effort_command_publisher)
    publisher.publish.side_effect = RuntimeError('actuator publication unavailable')
    monkeypatch.setattr(Robot, '_control_loop_impl', lambda self: issue_known_command(self, state))
    pause = Mock()
    monkeypatch.setattr(Robot, 'pause_simulation_on_fault', pause)
    robot.control_loop_callback()
    robot.stop_execution.assert_called_once()
    pause.assert_called_once()
    assert robot._issued_reference is None
    robot.performance_publisher.publish.assert_not_called()
    robot.reference_pub.pub_targets.publish.assert_not_called()


def test_controller_calculation_failure_remains_fail_closed(monkeypatch):
    robot, _, _ = robot_fixture()
    monkeypatch.setattr(Robot, '_control_loop_impl', Mock(side_effect=ValueError('controller invalid output')))
    pause = Mock()
    monkeypatch.setattr(Robot, 'pause_simulation_on_fault', pause)
    robot.control_loop_callback()
    robot.stop_execution.assert_called_once()
    pause.assert_called_once()
    robot.vehicle_effort_command_publisher.publish.assert_not_called()
    robot.manipulator_effort_command_publisher.publish.assert_not_called()


def test_committed_observers_use_precalculation_reference_and_feedback_capture():
    robot, state, ros_clock = robot_fixture()
    robot._control_feedback_state = dict(state)
    robot._control_feedback_stamp_ns = robot._state_stamp_ns
    robot._reference_world_pose = np.array([0., 0., -2., 1., 0., 0., 0.])
    robot._reference_stamp_ns = ros_clock.value-1_000_000
    robot._pending_issued_reference = original = robot._capture_issued_reference()
    # A consumer/controller must not silently change the committed sample by
    # mutating source caches after the inputs were captured.
    robot.pose_command[0] = 90.
    robot.arm.q_command[0] = 4.4
    state['pose'][0] = 91.
    state['q'][0] = 4.5
    Robot.publish_vehicle_and_arm(robot, [.1]*6, [.2]*5)
    issued = robot._issued_reference
    assert issued.reference_stamp_ns == original.reference_stamp_ns
    assert issued.feedback_stamp_ns == original.feedback_stamp_ns
    assert issued.command_stamp_ns == ros_clock.value
    assert issued.plan_id == 'audit-plan' and issued.plan_revision == 4
    assert issued.reference['pose'][0] == 0. and issued.reference['q'][0] == 3.1
    assert issued.state['pose'][0] == 0. and issued.state['q'][0] == 3.1
    recorded = robot.reference_pub.pub_targets.publish.call_args.args[0]
    assert recorded.ned_pose[0] == 0. and recorded.arm_position[0] == 3.1
    trace = robot.controller_trace.kinematics.call_args
    assert trace.kwargs['issued'] is issued


def test_planner_captures_both_controller_inputs_before_either_controller_runs():
    robot, state, _ = robot_fixture()
    robot._planner_output_enabled = True
    robot.active_controller_instance = lambda: None
    sampler = WholeBodyTrajectory([
        [0., 0., -2., 1., 0., 0., 0., 3.1, .7, .4, 2.1],
        [.1, 0., -2., 1., 0., 0., 0., 3.1, .8, .5, 2.1]], [1.])
    robot._whole_body_motion = dict(sampler=sampler, clock=None, previous=None,
        guard=Mock(), grasper=np.array([.0004]), finished=False)
    robot.world_nwu_to_map_ned = lambda xyz, quat: PoseX.from_pose(
        xyz=xyz, rot=quat, rot_rep='quat_wxyz', frame='NWU').get_pose(frame='NED', rot_rep='euler_xyz')
    robot.try_transform_pose = Mock(side_effect=AssertionError('Do not recalculate a canonical world reference'))
    observed = []
    def vehicle(**inputs):
        observed.append(robot._pending_issued_reference)
        assert observed[-1] is not None
        # Simulate a plugin changing live command caches during computation.
        # The captured inputs and the other controller must retain ownership.
        robot.pose_command[0] = 90.
        robot.arm.q_command[0] = 4.4
        return [0.]*6
    robot.vehicle_controller_fn = Mock(side_effect=vehicle)
    robot.arm_controller_fn = Mock(return_value=[0.]*5)
    robot.control_loop_callback()
    robot.stop_execution.assert_not_called()
    assert len(observed) == 1
    issued = robot._issued_reference
    vehicle_inputs = robot.vehicle_controller_fn.call_args.kwargs
    arm_inputs = robot.arm_controller_fn.call_args.kwargs
    np.testing.assert_array_equal(issued.reference['pose'], vehicle_inputs['target_pos'])
    np.testing.assert_array_equal(issued.reference['body_vel'], vehicle_inputs['target_vel'])
    np.testing.assert_array_equal(issued.reference['q'], arm_inputs['q_ref'])
    np.testing.assert_array_equal(issued.reference['dq'], arm_inputs['dq_ref'])
    assert issued.reference['pose'][0] == 0. and issued.reference['q'][0] == 3.1
    assert issued.state['q'][0] == state['q'][0]
    robot.try_transform_pose.assert_not_called()


def test_whole_body_sampling_uses_control_execution_clock_across_system_time_jump(monkeypatch):
    from simlab.reference_execution import advance_reference as sample
    robot, state, ros_clock = robot_fixture()
    monotonic_values = iter([10., 10.25, 10.5])
    robot.execution_clock = ExecutionClock(monotonic_now=lambda: next(monotonic_values))
    robot._control_tick = 9.9
    sampler = WholeBodyTrajectory([
        [0., 0., -2., 1., 0., 0., 0., 3.1, .7, .4, 2.1],
        [.1, .02, -2.1, 1., 0., 0., 0., 3.1, .8, .5, 2.1]], [1.])
    guard = Mock()
    robot._whole_body_motion = dict(sampler=sampler, clock=None, previous=None,
        guard=guard, grasper=np.array([.0004]), finished=False)
    robot.world_nwu_to_map_ned = lambda xyz, quat: PoseX.from_pose(
        xyz=xyz, rot=quat, rot_rep='quat_wxyz', frame='NWU').get_pose(frame='NED', rot_rep='euler_xyz')
    def execute(self):
        self._control_feedback_state = dict(state)
        self._control_feedback_stamp_ns = self._state_stamp_ns
        sample(self, state)
        self._pending_issued_reference = self._capture_issued_reference()
        Robot.publish_vehicle_and_arm(self, [.1]*6, [.2]*5)
    monkeypatch.setattr(Robot, '_control_loop_impl', execute)
    pause = Mock()
    monkeypatch.setattr(Robot, 'pause_simulation_on_fault', pause)
    for header_ns, elapsed in zip((100_000_000_000, 20_000_000_000, 200_000_000_000), (0., .25, .5)):
        ros_clock.value = header_ns
        robot.control_loop_callback()
        expected = sampler.sample(elapsed)
        np.testing.assert_allclose(robot._whole_body_motion['reference'].vehicle_pose, expected.vehicle_pose)
        np.testing.assert_allclose(robot._issued_reference.reference['body_vel'], expected.body_velocity)
        assert robot._issued_reference.reference_stamp_ns == header_ns
    robot.stop_execution.assert_not_called()
    pause.assert_not_called()
    assert guard.call_count == 3


def test_ros_clock_rollback_revokes_old_motion_then_starts_a_closed_new_epoch(monkeypatch):
    robot, _, ros_clock = robot_fixture()
    robot.execution_clock = ExecutionClock(use_ros_time=True)
    robot._control_uses_ros_time = True
    robot._control_tick = None
    robot.execution_gate = SimpleNamespace(authorized=True)
    robot._whole_body_motion = {'old_plan': True}
    def stop():
        robot.execution_gate.authorized = False
        robot._whole_body_motion = None
    robot.stop_execution.side_effect = stop
    pause, run = Mock(), Mock()
    monkeypatch.setattr(Robot, 'pause_simulation_on_fault', pause)
    monkeypatch.setattr(Robot, '_control_loop_impl', run)
    for stamp in (100_000_000_000,100_010_000_000,20_000_000_000):
        ros_clock.value = stamp
        robot.control_loop_callback()
    assert robot._whole_body_motion is None and not robot.execution_gate.authorized
    assert robot._control_tick is None
    robot.stop_execution.assert_called_once()
    pause.assert_called_once()
    run.assert_called_once()
    for stamp in (20_010_000_000,20_020_000_000):
        ros_clock.value = stamp
        robot.control_loop_callback()
    assert run.call_count == 2
    assert not robot.execution_gate.authorized
    robot.stop_execution.assert_called_once()
    pause.assert_called_once()
