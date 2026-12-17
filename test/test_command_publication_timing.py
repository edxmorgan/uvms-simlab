"""Publication phase measurements observe delays without changing command order."""
import json
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from rclpy.time import Time
from simlab.robot import Robot
from simlab.controller_trace import ControllerTrace
from simlab.reference_runtime import IssuedReference
from test_issued_reference_execution import robot_fixture


class Counter:
    def __init__(self):self.ns=10_000_000_000
    def __call__(self):return self.ns
    def advance(self,ns):self.ns+=ns


def measured_robot(monkeypatch, *, capture_ns=0, vehicle_ns=0, arm_ns=0):
    import simlab.robot as module
    counter=Counter();monkeypatch.setattr(module.time,'perf_counter_ns',counter)
    robot,state,_=robot_fixture()
    ros_origin=1_795_888_550_000_000_003
    robot.node.get_clock().now.side_effect=lambda:Time(nanoseconds=ros_origin+counter.ns)
    robot._control_feedback_state=dict(state)
    robot._control_feedback_stamp_ns=robot._state_stamp_ns
    trace=ControllerTrace(Mock(),robot.prefix);robot.controller_trace=trace
    events=[]
    original=IssuedReference.capture
    def capture(cls,**kwargs):
        events.append('capture');counter.advance(capture_ns)
        return original(**kwargs)
    monkeypatch.setattr(IssuedReference,'capture',classmethod(capture))
    def vehicle(message):events.append('vehicle');counter.advance(vehicle_ns)
    def arm(message):events.append('arm');counter.advance(arm_ns)
    robot.vehicle_effort_command_publisher.publish.side_effect=vehicle
    robot.manipulator_effort_command_publisher.publish.side_effect=arm
    return robot,trace,counter,events,ros_origin


@pytest.mark.parametrize('precomputed',[False,True])
def test_capture_and_publisher_delays_are_separated_and_identity_stays_exact(monkeypatch,precomputed):
    robot,trace,counter,events,ros_origin=measured_robot(monkeypatch,
        capture_ns=341_000_000,vehicle_ns=3_000_000,arm_ns=4_000_000)
    if precomputed:
        robot._pending_issued_reference=Robot._capture_issued_reference(robot)
    expected_stamp=ros_origin+counter.ns
    Robot.publish_vehicle_and_arm(robot,[.1]*6,[.2]*5)
    assert events==['capture','vehicle','arm']
    veh=robot.vehicle_effort_command_publisher.publish.call_args.args[0]
    arm=robot.manipulator_effort_command_publisher.publish.call_args.args[0]
    assert list(veh.interface_values[0].values)==[.1]*6
    assert list(arm.data)==[.2]*5
    command_stamp=veh.header.stamp.sec*1_000_000_000+veh.header.stamp.nanosec
    assert command_stamp==expected_stamp  # Existing ROS message stamp boundary unchanged.
    payload=json.loads(trace.kinematics_pub.publish.call_args.args[0].data)
    timing=payload['command_publication_timing']
    assert timing['command_stamp_ns']==payload['command_stamp_ns']==command_stamp
    assert timing['feedback_stamp_ns']==payload['feedback_stamp_ns']
    assert timing['reference_stamp_ns']==payload['reference_stamp_ns']
    assert timing['reference_capture']['duration_sec']==pytest.approx(.341)
    assert timing['reference_capture_location']==('precomputed' if precomputed else 'after_command_stamp')
    assert timing['post_stamp_reference_capture_sec']==pytest.approx(0. if precomputed else .341)
    assert timing['vehicle_publish_call_sec']==pytest.approx(.003)
    assert timing['arm_publish_call_sec']==pytest.approx(.004)
    assert timing['stamp_to_both_publish_return_sec']==pytest.approx(.007 if precomputed else .348)
    assert timing['prepublication_after_stamp_sec']==pytest.approx(0. if precomputed else .341)
    assert timing['inter_publish_gap_sec']==0.
    assert sum(timing[k] for k in ('prepublication_after_stamp_sec','vehicle_publish_call_sec',
        'inter_publish_gap_sec','arm_publish_call_sec'))==pytest.approx(timing['stamp_to_both_publish_return_sec'])
    assert timing['both_publish_return_perf_counter_ns']-timing['stamp_anchor_perf_counter_ns']==(
        7_000_000 if precomputed else 348_000_000)
    assert 'not DDS delivery or actuator' in timing['definition']
    assert not hasattr(robot,'_control_cycle_sequence')
    assert timing['control_cycle_sequence'] is None


def test_timing_is_not_attached_to_off_cycle_or_other_command(monkeypatch):
    robot,trace,_,_,_=measured_robot(monkeypatch)
    Robot.publish_vehicle_and_arm(robot,[.1]*6,[.2]*5)
    issued=robot._issued_reference
    phase=robot._command_publication_timing
    trace.kinematics(robot,Time(nanoseconds=issued.command_stamp_ns).to_msg(),{},{},{},issued=issued)
    payload=json.loads(trace.kinematics_pub.publish.call_args.args[0].data)
    assert payload['command_publication_timing'] is None  # No fallback to cached robot timing.
    for key in ('command_stamp_ns','feedback_stamp_ns','reference_stamp_ns'):
        other=dict(phase);other[key]+=1
        trace.kinematics(robot,Time(nanoseconds=issued.command_stamp_ns).to_msg(),{},{},{},
                         issued=issued,publication_timing=other)
        payload=json.loads(trace.kinematics_pub.publish.call_args.args[0].data)
        assert payload['command_publication_timing'] is None


def test_unrelated_capture_measurement_cannot_be_reused_for_pending_reference(monkeypatch):
    robot,trace,_,_,_=measured_robot(monkeypatch,capture_ns=20_000_000)
    original=Robot._capture_issued_reference(robot)
    other=Robot._capture_issued_reference(robot)
    assert other is not original
    robot._pending_issued_reference=original
    Robot.publish_vehicle_and_arm(robot,[.1]*6,[.2]*5)
    timing=json.loads(trace.kinematics_pub.publish.call_args.args[0].data)['command_publication_timing']
    assert timing['reference_capture'] is None
    assert timing['post_stamp_reference_capture_sec']==0.


@pytest.mark.parametrize('which',['vehicle','arm'])
def test_publisher_exception_does_not_create_successful_publication_timing(monkeypatch,which):
    robot,trace,_,_,_=measured_robot(monkeypatch)
    publisher=(robot.vehicle_effort_command_publisher if which=='vehicle'
               else robot.manipulator_effort_command_publisher)
    publisher.publish.side_effect=RuntimeError('publisher failed')
    with pytest.raises(RuntimeError,match='publisher failed'):
        Robot.publish_vehicle_and_arm(robot,[.1]*6,[.2]*5)
    assert robot._issued_reference is None
    assert getattr(robot,'_command_publication_timing',None) is None
    trace.kinematics_pub.publish.assert_not_called()
    if which=='vehicle':robot.manipulator_effort_command_publisher.publish.assert_not_called()


def test_trace_observer_failure_preserves_both_publications_and_phase_measurement(monkeypatch):
    robot,trace,_,events,_=measured_robot(monkeypatch,vehicle_ns=1_000_000,arm_ns=2_000_000)
    trace.kinematics_pub.publish.side_effect=RuntimeError('optional trace failed')
    Robot.publish_vehicle_and_arm(robot,[.1]*6,[.2]*5)
    assert events==['capture','vehicle','arm']
    assert robot._issued_reference.command_stamp_ns is not None
    assert robot._command_publication_timing['stamp_to_both_publish_return_sec']==pytest.approx(.003)
    assert not robot.reference_observers.status('controller trace').healthy
    robot.stop_execution.assert_not_called()
