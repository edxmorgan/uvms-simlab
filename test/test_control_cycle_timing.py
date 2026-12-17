"""Completed callback timing keeps real boundaries and prior-command identity."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from builtin_interfaces.msg import Time
from simlab.robot import Robot
from simlab.controller_trace import ControllerTrace
from simlab.reference_runtime import ExecutionClock, IssuedReference


class Counter:
    def __init__(self):self.ns=100_000_000
    def __call__(self):return self.ns
    def advance(self,ns):self.ns+=ns


def test_whole_callback_includes_observers_and_reports_previous_cycle(monkeypatch):
    import simlab.robot as module
    counter=Counter();monkeypatch.setattr(module.time,'perf_counter_ns',counter)
    trace=ControllerTrace(Mock(),'robot_1_');robot=SimpleNamespace(prefix='robot_1_',node=Mock())
    def pair(*args,**kwargs):counter.advance(3_000_000);return [0.]*6,[0.]*5
    monkeypatch.setattr(module,'paired_control',pair)
    def cycle(r):
        counter.advance(2_000_000)
        Robot._paired_control(r,lambda:None,lambda:None)
        sequence=r._control_cycle_sequence
        r._issued_reference=IssuedReference.capture(state={},reference={},active=True,
            feedback_stamp_ns=sequence*100-1,command_stamp_ns=sequence*100)
        r._control_cycle_ros_entry_stamp_ns=sequence*100-3
        r._control_cycle_snapshot_stamp_ns=sequence*100-2
        r._control_cycle_feedback_stamp_ns=sequence*100-1
        trace.kinematics(r,Time(sec=sequence),{},{},{})
        # Work after the trace observer still belongs to this completed callback.
        counter.advance(5_000_000)
    monkeypatch.setattr(Robot,'_run_control_cycle',cycle)
    Robot.control_loop_callback(robot)
    first=json.loads(trace.kinematics_pub.publish.call_args.args[0].data)
    assert first['previous_completed_control_cycle'] is None
    assert first['timing_emitting_control_cycle_sequence']==1
    completed=robot._completed_control_cycle_timing
    assert completed['callback_duration_sec']==pytest.approx(.010)
    assert completed['paired_model_selection_duration_sec']==pytest.approx(.003)
    assert completed['paired_model_selection_calls']==1
    assert completed['active'] and completed['callback_over_budget']
    assert completed['start_to_start_interval_sec'] is None
    counter.advance(10_000_000)
    Robot.control_loop_callback(robot)
    second=json.loads(trace.kinematics_pub.publish.call_args.args[0].data)
    previous=second['previous_completed_control_cycle']
    assert second['timing_emitting_control_cycle_sequence']==2
    assert previous['sequence']==1 and previous['command_stamp_ns']==100
    assert second['command_stamp_ns']==200
    assert previous['feedback_stamp_ns']==99
    assert previous['callback_ros_entry_stamp_ns']==97
    assert previous['control_snapshot_stamp_ns']==98
    assert previous['callback_duration_sec']==pytest.approx(.010)
    assert robot._completed_control_cycle_timing['start_to_start_interval_sec']==pytest.approx(.020)
    assert not robot._control_cycle_timing_in_progress


@pytest.mark.parametrize('new_stamp,issued_active,expected_new,expected_active',[
    (100,True,False,False),(200,False,True,False),(200,True,True,True)])
def test_active_requires_newly_issued_active_command(monkeypatch,new_stamp,issued_active,
                                                     expected_new,expected_active):
    import simlab.robot as module
    counter=Counter();monkeypatch.setattr(module.time,'perf_counter_ns',counter)
    robot=SimpleNamespace(_issued_reference=SimpleNamespace(command_stamp_ns=100,active=True))
    def cycle(r):
        r._issued_reference=SimpleNamespace(command_stamp_ns=new_stamp,active=issued_active)
        counter.advance(1_000_000)
    monkeypatch.setattr(Robot,'_run_control_cycle',cycle)
    Robot.control_loop_callback(robot)
    record=robot._completed_control_cycle_timing
    assert record['newly_issued_command'] is expected_new
    assert record['active'] is expected_active
    assert record['command_stamp_ns']==(new_stamp if expected_new else None)
    assert not record['callback_over_budget']


def test_warmup_early_return_records_without_inventing_snapshot_or_command(monkeypatch):
    import simlab.robot as module
    counter=Counter();monkeypatch.setattr(module.time,'perf_counter_ns',counter)
    node=Mock();node.get_clock.return_value.now.return_value.nanoseconds=1234
    robot=SimpleNamespace(node=node,execution_clock=ExecutionClock(monotonic_now=lambda:1.))
    impl=Mock();monkeypatch.setattr(Robot,'_control_loop_impl',impl)
    Robot.control_loop_callback(robot)
    impl.assert_not_called()
    record=robot._completed_control_cycle_timing
    assert record['callback_ros_entry_stamp_ns']==1234
    assert record['control_snapshot_stamp_ns'] is None
    assert record['feedback_stamp_ns'] is None and record['command_stamp_ns'] is None
    assert not record['active'] and record['paired_model_selection_calls']==0


def test_controller_fault_cleanup_is_included_and_core_cleanup_preserved(monkeypatch):
    import simlab.robot as module
    counter=Counter();monkeypatch.setattr(module.time,'perf_counter_ns',counter)
    node=Mock();node.get_clock.return_value.now.return_value.nanoseconds=1234
    robot=SimpleNamespace(node=node,execution_clock=ExecutionClock(monotonic_now=lambda:.01),
                          _control_tick=0.)
    def impl(r):counter.advance(2_000_000);raise ValueError('controller failed')
    def stop(r,reason):
        assert str(reason)=='controller failed'
        counter.advance(7_000_000)
        r._issued_reference=SimpleNamespace(command_stamp_ns=99,active=False)
    monkeypatch.setattr(Robot,'_control_loop_impl',impl)
    monkeypatch.setattr(Robot,'stop_on_control_fault',stop)
    Robot.control_loop_callback(robot)
    record=robot._completed_control_cycle_timing
    assert record['callback_duration_sec']==pytest.approx(.009)
    assert record['callback_over_budget'] and not record['active']
    assert not record['callback_raised']  # Existing core handled the controller error.
    assert not robot._in_control_cycle and not robot._control_cycle_timing_in_progress
    assert robot._pending_lyapunov is None and robot._pending_issued_reference is None


def test_paired_model_selection_failure_is_timed_without_suppressing_error(monkeypatch):
    import simlab.robot as module
    counter=Counter();monkeypatch.setattr(module.time,'perf_counter_ns',counter)
    def pair(*args,**kwargs):counter.advance(4_000_000);raise ValueError('failed solve')
    monkeypatch.setattr(module,'paired_control',pair)
    robot=SimpleNamespace()
    with pytest.raises(ValueError,match='failed solve'):
        Robot._paired_control(robot,lambda:None,lambda:None)
    assert robot._control_cycle_model_selection_duration_ns==4_000_000
    assert robot._control_cycle_model_selection_calls==1
    assert robot._pending_lyapunov is None


def test_unexpected_callback_exception_is_still_recorded_and_propagated(monkeypatch):
    def cycle(r):raise RuntimeError('clock service failed')
    monkeypatch.setattr(Robot,'_run_control_cycle',cycle)
    robot=SimpleNamespace()
    with pytest.raises(RuntimeError,match='clock service failed'):
        Robot.control_loop_callback(robot)
    assert robot._completed_control_cycle_timing['callback_raised']
    assert not robot._control_cycle_timing_in_progress


def test_off_cycle_telemetry_does_not_claim_previous_cycle_lag():
    trace=ControllerTrace(Mock(),'robot_1_')
    robot=SimpleNamespace(prefix='robot_1_',_control_cycle_sequence=9,
        _completed_control_cycle_timing={'sequence':9,'command_stamp_ns':123})
    trace.kinematics(robot,Time(sec=1),{},{},{})
    payload=json.loads(trace.kinematics_pub.publish.call_args.args[0].data)
    assert payload['previous_completed_control_cycle'] is None
    assert payload['timing_emitting_control_cycle_sequence'] is None
