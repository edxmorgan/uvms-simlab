import json
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest
from builtin_interfaces.msg import Time
from simlab.controller_trace import ControllerTrace


class Controller:
    registry_name='PID'
    def __init__(self):self.gain=1.
    def arm_controller(self):pass
    def vehicle_controller(self):pass
    def configuration_snapshot(self):return {'controller':self.registry_name,'parameters':{'gain':self.gain}}


def test_context_distinguishes_selected_and_executing_and_records_gain_changes():
    node=Mock();trace=ControllerTrace(node,'robot_1_');c=Controller()
    robot=SimpleNamespace(prefix='robot_1_',controller_name='PID',control_space='joint_space',
        control_mode='planner',arm_controller_fn=c.arm_controller,vehicle_controller_fn=c.vehicle_controller)
    stamp=Time(sec=12)
    a=trace.context(robot,stamp)
    assert trace.context(robot,stamp)==a
    assert trace.context_pub.publish.call_count==1
    robot.controller_name='CmdReplay'
    b=trace.context(robot,stamp)
    assert b['revision']==a['revision']+1
    payload=json.loads(trace.context_pub.publish.call_args.args[0].data)
    assert payload['selected_controller']=='CmdReplay'
    assert payload['components']['arm']['controller']=='PID'
    c.gain=2.;trace.context(robot,stamp,force=True)
    payload=json.loads(trace.context_pub.publish.call_args.args[0].data)
    assert payload['components']['arm']['parameters']['gain']==2.


def test_kinematics_preserves_inputs_validity_and_context_reference():
    trace=ControllerTrace(Mock(),'robot_1_');robot=SimpleNamespace(prefix='robot_1_')
    stamp=Time(sec=5,nanosec=3)
    trace.kinematics(robot,stamp,{'q':np.arange(4),'feedback_age_sec':np.nan},
                     {'q':np.ones(4)}, {'valid':False,'tool_position_error_m':np.nan})
    payload=json.loads(trace.kinematics_pub.publish.call_args.args[0].data)
    assert payload['stamp_ns']==5000000003
    assert payload['current']['q']==[0,1,2,3]
    assert payload['metrics']['tool_position_error_m'] is None
    assert not payload['metrics']['valid']
    assert payload['context']['revision']==1


def test_unchanged_control_ticks_do_not_reserialize_controller_configuration(monkeypatch):
    import simlab.controller_trace as module
    encode = Mock(wraps=module.encode)
    monkeypatch.setattr(module, 'encode', encode)
    trace = ControllerTrace(Mock(), 'robot_1_')
    c = Controller()
    robot = SimpleNamespace(prefix='robot_1_', controller_name='PID',
        control_space='task_space', control_mode='planner',
        arm_controller_fn=c.arm_controller, vehicle_controller_fn=c.vehicle_controller)
    stamp = Time(sec=1)
    initial = trace.context(robot, stamp)
    calls = encode.call_count
    for _ in range(100):
        assert trace.context(robot, stamp) == initial
    assert encode.call_count == calls
    c.gain = 2.
    assert trace.context(robot, stamp, force=True)['revision'] == initial['revision'] + 1


def test_no_kinematics_subscriber_skips_payload_but_keeps_latched_context():
    node = Mock()
    node.create_publisher.side_effect = [Mock(), Mock()]
    trace = ControllerTrace(node, 'robot_1_')
    trace.kinematics_pub.get_subscription_count.return_value = 0
    robot = SimpleNamespace(prefix='robot_1_', controller_name='PID')
    # No payload access or serialization is needed when nobody consumes it.
    trace.kinematics(robot, Time(sec=1), object(), object(), object())
    trace.kinematics_pub.publish.assert_not_called()
    trace.context_pub.publish.assert_called_once()


def test_issued_snapshot_separates_feedback_reference_and_command_timestamps():
    from simlab.reference_runtime import IssuedReference
    issued = IssuedReference.capture(state={'q': np.arange(4.)},
        reference={'q': np.arange(4.)+1., 'tool_geometry': {'ignored': True}},
        reference_stamp_ns=5_000_000_000, feedback_stamp_ns=4_995_000_000,
        command_stamp_ns=5_001_000_000, plan_id='plan-a', plan_revision=12,
        execution_time_sec=40., active=True)
    issued = issued.with_derived(state={'tool_geometry': {
        'mounting': np.arange(6.), 'tip': np.zeros(6)}})
    robot = SimpleNamespace(prefix='robot_1_', _issued_reference=issued)
    trace = ControllerTrace(Mock(), 'robot_1_')
    trace.kinematics(robot, Time(sec=5, nanosec=2_000_000),
                     {'q': [90.]*4}, {'q': [91.]*4}, {'valid': True})
    payload = json.loads(trace.kinematics_pub.publish.call_args.args[0].data)
    assert payload['stamp_ns'] == 5_002_000_000
    assert payload['feedback_stamp_ns'] == 4_995_000_000
    assert payload['reference_stamp_ns'] == 5_000_000_000
    assert payload['command_stamp_ns'] == 5_001_000_000
    assert payload['execution_clock'] == 'monotonic'
    assert payload['execution_time_sec'] == 40.
    assert payload['plan_id'] == 'plan-a' and payload['plan_revision'] == 12
    assert payload['current']['q'] == [0., 1., 2., 3.]
    assert payload['reference']['q'] == [1., 2., 3., 4.]
    assert payload['current']['tool_geometry'] == {
        'mounting': [0., 1., 2., 3., 4., 5.], 'tip': [0.]*6}


def test_legacy_trace_does_not_invent_reference_or_command_sample_times():
    trace = ControllerTrace(Mock(), 'robot_1_')
    robot = SimpleNamespace(prefix='robot_1_', _state_stamp_ns=4_990_000_000)
    trace.kinematics(robot, Time(sec=5), {}, {}, {})
    payload = json.loads(trace.kinematics_pub.publish.call_args.args[0].data)
    assert payload['feedback_stamp_ns'] == 4_990_000_000
    assert payload['reference_stamp_ns'] is None and payload['command_stamp_ns'] is None


def test_failed_context_publication_retries_without_claiming_unpublished_revision():
    trace = ControllerTrace(Mock(), 'robot_1_')
    controller = Controller()
    robot = SimpleNamespace(prefix='robot_1_', controller_name='PID',
        arm_controller_fn=controller.arm_controller, vehicle_controller_fn=controller.vehicle_controller)
    first = trace.context(robot, Time(sec=1))
    controller.gain = 2.
    trace.context_pub.publish.side_effect = [RuntimeError('transport unavailable'), None]
    with pytest.raises(RuntimeError, match='transport unavailable'):
        trace.context(robot, Time(sec=2), force=True)
    assert trace.revision == first['revision']
    # Retry on the next consumer call, without waiting for the configuration poll.
    recovered = trace.context(robot, Time(sec=2, nanosec=1))
    assert recovered['revision'] == first['revision']+1
    payload = json.loads(trace.context_pub.publish.call_args.args[0].data)
    assert payload['components']['arm']['parameters']['gain'] == 2.
    assert payload['revision'] == recovered['revision']


def unloaded_replay_controller():
    from simlab.controllers.cmd_replay import CmdReplayController
    node = Mock()
    parameters = {'cmd_replay_profile': '', 'cmd_replay_enabled': False,
                  'cmd_replay_max_sim_time_step_sec': 1.}
    node.get_parameter.side_effect = lambda name: SimpleNamespace(value=parameters[name])
    return CmdReplayController(node, robot_prefix='robot_1_')


def test_replay_context_records_effective_profile_routing_and_stays_stable_during_playback():
    replay = unloaded_replay_controller()
    replay.profile_name = 'reference_trial'
    replay.subsystem_mode = {'vehicle': 'track_reference', 'manipulator': 'hold_initial',
                             'feedback_controller': 'PID'}
    replay.recording_config['enabled'] = False  # Manual MCAP relies on controller context.
    trace = ControllerTrace(Mock(), 'robot_1_')
    robot = SimpleNamespace(prefix='robot_1_', controller_name='CmdReplay',
        control_mode='replay', arm_controller_fn=replay.arm_controller,
        vehicle_controller_fn=replay.vehicle_controller)
    first = trace.context(robot, Time(sec=1), force=True)
    payload = json.loads(trace.context_pub.publish.call_args.args[0].data)
    parameters = payload['components']['arm']['parameters']
    assert parameters['profile_name'] == 'reference_trial'
    assert parameters['subsystem_mode'] == replay.subsystem_mode
    assert parameters['recording_config']['enabled'] is False
    replay.enabled = True
    replay._sample_time_sec = 4.
    replay._current_pass = 1
    assert trace.context(robot, Time(sec=2), force=True) == first
    replay.profile_name = 'other_trial'
    replay.subsystem_mode['feedback_controller'] = 'InvDyn'
    second = trace.context(robot, Time(sec=3), force=True)
    assert second['revision'] == first['revision'] + 1
    payload = json.loads(trace.context_pub.publish.call_args.args[0].data)
    assert payload['components']['arm']['parameters']['profile_name'] == 'other_trial'
    assert payload['components']['arm']['parameters']['subsystem_mode']['feedback_controller'] == 'InvDyn'


def test_unloaded_replay_snapshot_is_safe_and_independent_of_future_mutations():
    replay = unloaded_replay_controller()
    snapshot = replay.configuration_snapshot()
    assert snapshot['parameters']['profile_name'] == ''
    replay.subsystem_mode['feedback_controller'] = 'InvDyn'
    assert snapshot['parameters']['subsystem_mode']['feedback_controller'] == 'PID'
