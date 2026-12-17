"""Issued-reference ownership and optional consumers protect control semantics."""
from dataclasses import FrozenInstanceError
from types import MappingProxyType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from simlab.reference_runtime import ExecutionClock, IssuedReference, ObserverRegistry, stamp_message
from simlab.performance_metrics import ControllerPerformanceMetrics
from simlab.reference_targets import ReferenceTargetPublisher


def captured(**kwargs):
    stamp = 1_795_888_549_768_802_875
    values = dict(state={'pose': np.arange(6.), 'q': [1., 2., 3., 4.], 'mocap': object()},
        reference={'pose': [0.]*6, 'q': [1., 2., 3., 4., .0004],
            'dq': [0.]*5, 'ddq': [0.]*5, 'body_vel': [0.]*6, 'body_acc': [0.]*6,
            'world_pose': [1., 2., -3., 1., 0., 0., 0.]},
        reference_stamp_ns=stamp, feedback_stamp_ns=stamp-5_000_000,
        command_stamp_ns=None, plan_id='plan-a', plan_revision=8,
        execution_time_sec=123.25, active=True)
    values.update(kwargs)
    return IssuedReference.capture(**values)


def test_issued_reference_copies_mutable_inputs_and_keeps_arrays_immutable():
    pose = np.arange(6.)
    covariance = np.eye(2)
    q = [1., 2., 3., 4.]
    snapshot = captured(state={'pose': pose, 'q': q,
        'vehicle_disturbance': {'covariance': covariance}, 'mocap': object()})
    pose[:] = 90.
    q[0] = 90.
    covariance[:] = 90.
    np.testing.assert_array_equal(snapshot.state['pose'], np.arange(6.))
    assert snapshot.state['q'][0] == 1.
    np.testing.assert_array_equal(snapshot.state['vehicle_disturbance']['covariance'], np.eye(2))
    assert 'mocap' not in snapshot.state
    with pytest.raises(TypeError):
        snapshot.state['q'] = [0.]*4
    with pytest.raises(ValueError):
        snapshot.state['pose'][0] = 0.
    with pytest.raises(ValueError):
        snapshot.state['pose'].setflags(write=True)
    with pytest.raises(FrozenInstanceError):
        snapshot.plan_revision = 9


def test_derived_and_committed_snapshots_share_original_sample_and_copy_new_values():
    source = captured()
    tool = np.arange(6.)
    derived = source.with_derived(reference={'tool_pose': tool})
    committed = derived.committed(source.reference_stamp_ns+100_000)
    assert committed.state is source.state
    assert committed.reference['q'] is source.reference['q']
    assert 'tool_pose' not in source.reference
    assert source.command_stamp_ns is None
    assert committed.command_stamp_ns == source.reference_stamp_ns+100_000
    tool[:] = 9.
    np.testing.assert_array_equal(committed.reference['tool_pose'], np.arange(6.))
    with pytest.raises(ValueError, match='Unknown issued-sample'):
        source.with_derived(reference={'controller': object()})


def test_read_only_input_mapping_does_not_retain_its_mutable_owner():
    raw = {'q': [1., 2., 3., 4.]}
    snapshot = captured(state=MappingProxyType(raw))
    raw['q'][0] = 90.
    raw['q'] = [91.]*4
    assert snapshot.state['q'] == (1., 2., 3., 4.)


@pytest.mark.parametrize('name,value', [
    ('reference_stamp_ns', -1), ('feedback_stamp_ns', 1.5), ('command_stamp_ns', True),
    ('plan_revision', -1), ('execution_time_sec', np.nan), ('plan_id', 4),
])
def test_invalid_reference_identity_is_rejected(name, value):
    with pytest.raises(ValueError):
        captured(**{name: value})


def test_monotonic_execution_clock_ignores_system_ros_clock_changes():
    values = iter([50., 50.125, 50.25])
    clock = ExecutionClock(monotonic_now=lambda: next(values))
    assert clock.now(100_000_000_000) == 50.
    assert clock.now(10_000_000_000) == 50.125
    assert clock.now(200_000_000_000) == 50.25


def test_default_clock_binds_runtime_monotonic_provider_at_construction(monkeypatch):
    monkeypatch.setattr('simlab.reference_runtime.time.monotonic', lambda: 40.)
    clock = ExecutionClock()
    assert clock.now(100_000_000_000) == 40.


def test_ros_execution_clock_pauses_and_requires_explicit_reset_after_rollback():
    clock = ExecutionClock(use_ros_time=True,
        monotonic_now=Mock(side_effect=AssertionError('Do not mix clock domains')))
    assert clock.now(5_000_000_000) == 5.
    assert clock.now(5_000_000_000) == 5.
    assert clock.now(5_250_000_000) == 5.25
    with pytest.raises(ValueError, match='backwards'):
        clock.now(4_000_000_000)
    clock.reset()
    assert clock.now(4_000_000_000) == 4.


def test_execution_clock_rejects_invalid_native_clock():
    clock = ExecutionClock(monotonic_now=lambda: np.nan)
    with pytest.raises(ValueError, match='finite'):
        clock.now()


def test_ros_stamp_and_reference_message_preserve_sample_time_exactly():
    issued = captured().committed(1_795_888_550_000_000_000)
    publisher = ReferenceTargetPublisher(Mock(), 'robot_1_')
    publisher.publish_issued(issued)
    message = publisher.pub_targets.publish.call_args.args[0]
    assert message.header.stamp == stamp_message(issued.reference_stamp_ns)
    assert message.header.stamp.sec*1_000_000_000+message.header.stamp.nanosec == issued.reference_stamp_ns
    assert message.header.stamp != stamp_message(issued.command_stamp_ns)
    assert list(message.arm_position) == [1., 2., 3., 4., .0004]
    np.testing.assert_array_equal([message.world_pose.position.x, message.world_pose.position.y,
                                  message.world_pose.position.z], [1., 2., -3.])


def test_reference_recording_does_not_claim_uncommitted_reference_was_issued():
    publisher = ReferenceTargetPublisher(Mock(), 'robot_1_')
    with pytest.raises(ValueError, match='not been committed'):
        publisher.publish_issued(captured())
    publisher.pub_targets.publish.assert_not_called()


def test_named_observers_isolate_publication_errors_report_transitions_and_recover():
    registry = ObserverRegistry()
    logger = Mock()
    broken = Mock(side_effect=RuntimeError('subscriber transport failed'))
    invalidated = Mock()
    for _ in range(3):
        assert not registry.run('reference-publication', broken, on_failure=invalidated, logger=logger)
    status = registry.status('reference-publication')
    assert not status.healthy and status.failures == status.consecutive_failures == 3
    assert invalidated.call_count == 3
    assert logger.warning.call_count == 1
    assert registry.run('reference-publication', Mock(), logger=logger)
    status = registry.status('reference-publication')
    assert status.healthy and status.failures == 3 and status.consecutive_failures == 0
    logger.info.assert_called_once()
    assert registry.run('markers', Mock(), logger=logger)
    assert registry.status('markers').failures == 0
    assert registry.status('reference-publication').failures == 3
    with pytest.raises(TypeError):
        registry.statuses['markers'] = None


def test_invalidating_metrics_revokes_arrival_until_fresh_calculation_recovers():
    metrics = ControllerPerformanceMetrics()
    state = dict(pose=np.zeros(6), body_vel=np.zeros(6), body_acc=np.zeros(6),
        q=np.zeros(4), dq=np.zeros(4), ddq=np.zeros(4), tool_pose=np.zeros(6),
        feedback_valid=True, feedback_age_sec=0.)
    for t in np.arange(0., 1.21, .1):
        good = metrics.update(current=state | {'sim_time': t}, reference=state, active=True)
    assert good['valid'] and good['tool_valid'] and good['settled']
    registry = ObserverRegistry()
    assert not registry.run('metrics-calculation', Mock(side_effect=ValueError('invalid FK')),
        on_failure=lambda error: metrics.invalidate(str(error)))
    bad = metrics.snapshot()
    assert bad['active'] and not bad['valid'] and not bad['tool_valid'] and not bad['settled']
    assert bad['within_tolerance_duration_sec'] == 0.
    recovered = metrics.update(current=state | {'sim_time': 1.3}, reference=state, active=True)
    assert recovered['valid'] and recovered['tool_valid'] and not recovered['settled']
    assert recovered['within_tolerance_duration_sec'] == 0.


def test_failure_to_repair_required_state_and_process_interrupts_are_not_suppressed():
    registry = ObserverRegistry()
    broken = Mock(side_effect=ValueError('observer'))
    with pytest.raises(RuntimeError, match='invalidation failed'):
        registry.run('metrics', broken, on_failure=Mock(side_effect=RuntimeError('invalidation failed')))
    with pytest.raises(KeyboardInterrupt):
        registry.run('metrics', Mock(side_effect=KeyboardInterrupt()))


def test_failed_optional_logger_does_not_turn_observer_failure_into_control_failure():
    registry = ObserverRegistry()
    logger = SimpleNamespace(warning=Mock(side_effect=RuntimeError('logging unavailable')))
    assert not registry.run('markers', Mock(side_effect=ValueError('bad marker')), logger=logger)
    assert not registry.status('markers').healthy
