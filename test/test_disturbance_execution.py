"""Motion startup must use an acknowledged load and the same paused clock origin."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from simlab.disturbance_execution import (
    DisturbanceExecutionStart, DisturbanceAdmissionError, validate_configuration)

EXPECTED = dict(synchronized=True,space='task',wrench_frame='tool',
    dof=['fx','fy','fz','tx','ty','tz'],amplitude=[.5,.5,.5,.1,.1,.1],
    waveform='correlated_gaussian',correlation_time=2.,frequency=.1,cycles=12,seed=42)


def receivers(now=1.):
    return {c:(dict(paused=True,generation=g,dynamics_time=0.,lease_active=False,
                    lease_owner='',accepted_session='',accepted_sequence=0),now)
            for c,g in [('vehicle',3),('arm',7)]}


def status(now=1.,state='armed'):
    config=dict(execution_id='exec',execution_synchronized=True,baseline_dynamics_time=0.,
        generations=dict(vehicle=3,arm=7),initial_sequence=4,space='task',wrench_frame='tool',
        correlation_time_s=2.,frequency_hz=.1,cycles=12,seed=42,
        channels=[dict(dof=d,amplitude=a,waveform='correlated_gaussian',phase_deg=0.,delay_s=0.)
                  for d,a in zip(EXPECTED['dof'],EXPECTED['amplitude'])])
    return dict(session_id='session',state=state,configuration=config),now


def prime(rows,now=1.,paused=True):
    for component,(row,_) in list(rows.items()):
        row.update(lease_active=True,lease_owner='session',accepted_session='session',accepted_sequence=4,paused=paused)
        rows[component]=(row,now)


def begin():
    s=DisturbanceExecutionStart(expected=EXPECTED);r=receivers()
    assert s.begin('exec',0.,r,1.).origin_s==0.
    return s,r


def test_motion_stays_waiting_until_both_initial_commands_are_accepted():
    s,r=begin();assert not s.ready(None,r,1.)
    prime(r);r['arm'][0]['accepted_sequence']=3
    assert not s.ready(status(),r,1.)
    with pytest.raises(DisturbanceAdmissionError,match='before disturbance admission'):
        s.release()
    s,r=begin();prime(r);assert s.ready(status(),r,1.)
    assert s.release()==0.


def test_frozen_origin_survives_acknowledged_release_without_phase_shift():
    s,r=begin();prime(r);assert s.ready(status(),r,1.);s.release()
    prime(r,now=1.1,paused=False)
    assert s.begin('exec',.015,r,1.1).origin_s==0.
    assert s.ready(status(1.1,'starting'),r,1.1)
    assert s.ready(status(1.1,'running'),r,1.1)
    assert s.release()==0.


@pytest.mark.parametrize('change,reason',[
    (lambda d:d.update(baseline_dynamics_time=.01),'origin differs'),
    (lambda d:d['generations'].update(arm=8),'different reset generations'),
    (lambda d:d.update(execution_synchronized=False),'not execution-synchronized'),
    (lambda d:d.update(seed=43),'configuration mismatch: seed'),
    (lambda d:d['channels'][0].update(amplitude=1.),'configuration mismatch: amplitude'),
    (lambda d:d['channels'][0].update(delay_s=.1),'configuration mismatch: delay'),
])
def test_wrong_clock_generation_or_forcing_rejects_release(change,reason):
    s,r=begin();prime(r);m,t=status();change(m['configuration'])
    with pytest.raises(DisturbanceAdmissionError,match=reason):s.ready((m,t),r,1.)
    assert not s.armed


def test_stale_status_and_other_execution_never_authorize():
    s,r=begin();prime(r);assert not s.ready(status(now=0.),r,1.)
    m,t=status();m['configuration']['execution_id']='older'
    assert not s.ready((m,t),r,1.)
    with pytest.raises(DisturbanceAdmissionError,match='Timed out'):
        s.ready(None,r,17.)


def test_reset_or_lost_lease_during_release_is_a_fault():
    s,r=begin();prime(r);assert s.ready(status(),r,1.);s.release()
    r['vehicle'][0]['generation']=4
    with pytest.raises(DisturbanceAdmissionError,match='Simulator reset'):
        s.ready(status(),r,1.)
    s,r=begin();prime(r);assert s.ready(status(),r,1.);s.release()
    r['arm'][0]['lease_active']=False
    with pytest.raises(DisturbanceAdmissionError,match='lease lost'):
        s.ready(status(),r,1.)


def test_prearm_before_completed_reset_and_missing_receivers_are_not_admitted():
    s=DisturbanceExecutionStart();r=receivers();prime(r)
    with pytest.raises(DisturbanceAdmissionError,match='Previous disturbance lease'):
        s.begin('exec',0.,r,1.)
    s=DisturbanceExecutionStart(timeout_s=2.)
    assert s.begin('exec',0.,{},1.) is None
    with pytest.raises(DisturbanceAdmissionError,match='Timed out'):
        s.begin('exec',0.,{},4.)


def test_previous_accepted_sequence_from_other_session_is_not_sufficient():
    s,r=begin();prime(r);r['arm'][0]['accepted_session']='previous'
    assert not s.ready(status(),r,1.)


def test_robot_opt_in_gate_waits_after_recording_and_keeps_original_clock(monkeypatch):
    from simlab.robot import Robot
    s,r=begin()
    # A fake ROS adapter exercises the real pure admission state machine.
    adapter=SimpleNamespace(start=s,begin=lambda identity,origin,expected=None:s.begin(identity,origin,r,1.,expected),
        ready=lambda:s.ready(adapter.evidence,r,1.),release=s.release,close=Mock(),publish_request=Mock(),evidence=None)
    import simlab.robot as module
    factory=Mock(return_value=adapter)
    monkeypatch.setattr(module,'DisturbanceExecutionMonitor',factory)
    robot=SimpleNamespace(node=Mock(),prefix='robot_1_',simulated_components=('vehicle','manipulator'),
        _replay_record_ready=False,_publish_replay_record=Mock(),
        _execution_origin_before_release=lambda controller,state:0.)
    controller=SimpleNamespace(execution_disturbance=deepcopy(EXPECTED),execution_id='exec',profile_name='test',execution_clock='paused_reset')
    assert Robot._admit_execution_disturbance(robot,controller,{'sim_time':0.})==(False,None)
    factory.assert_not_called()
    # Clear the precreated pure context so the real hook emits its waiting event.
    adapter.start=s=DisturbanceExecutionStart(expected=EXPECTED)
    adapter.begin=lambda identity,origin,expected=None:s.begin(identity,origin,r,1.,expected)
    adapter.ready=lambda:s.ready(adapter.evidence,r,1.)
    adapter.release=s.release
    robot._replay_record_ready=True
    assert Robot._admit_execution_disturbance(robot,controller,{'sim_time':0.})==(False,None)
    assert robot._publish_replay_record.call_args.args[0]=='disturbance_waiting'
    prime(r);adapter.evidence=status()
    assert Robot._admit_execution_disturbance(robot,controller,{'sim_time':0.})==(True,0.)
    assert robot._publish_replay_record.call_args.args[0]=='disturbance_armed'
    prime(r,paused=False);adapter.evidence=status(state='running')
    assert Robot._admit_execution_disturbance(robot,controller,{'sim_time':.015})==(True,0.)
    assert robot._publish_replay_record.call_count==2
    adapter.publish_request.assert_called_once()
    request=adapter.publish_request.call_args.args[0]
    assert request['execution_id']=='exec' and request['profile']=='test' and request['origin_s']==0.
    assert request['generations']=={'vehicle':3,'arm':7}
    Robot._close_execution_disturbance(robot);adapter.close.assert_called_once()


def test_nominal_profiles_bypass_monitor_creation():
    from simlab.robot import Robot
    robot=SimpleNamespace(_execution_origin_before_release=lambda controller,state:float(state['sim_time']))
    controller=SimpleNamespace(execution_disturbance=None)
    assert Robot._admit_execution_disturbance(robot,controller,{'sim_time':.25})==(True,.25)
    assert not hasattr(robot,'_execution_disturbance_monitor')


def test_waiting_context_is_recorded_without_reserved_payload_collisions():
    from simlab.robot import Robot
    records=SimpleNamespace(record=Mock(return_value=True))
    node=Mock();node.get_clock.return_value.now.return_value.nanoseconds=123
    robot=SimpleNamespace(node=node,prefix='robot_1_',
        _replay_record_controller=SimpleNamespace(profile_name='profile'),
        _replay_record_session_id='recording',_replay_record_participant='participant',
        _replay_record_pass_index=1,recording_coordinator=SimpleNamespace(session_id='recording',records=records))
    Robot._publish_replay_record(robot,'disturbance_waiting',execution_id='exec',origin_s=0.,
        generations={'vehicle':3,'arm':7},expected_configuration=EXPECTED)
    payload=records.record.call_args.args[0]
    assert payload['schema']=='simlab.replay_session.v1'
    assert payload['execution_id']=='exec' and payload['event']=='disturbance_waiting'


def test_nominal_paused_reset_clock_is_observed_then_frozen_and_cleared():
    from simlab.robot import Robot
    robot=SimpleNamespace(simulated_components=('vehicle','manipulator'),
        execution_gate=SimpleNamespace(paused_components={'vehicle','manipulator'},releasing=False),
        _replay_record_ready=True,_state_stamp_ns=12345,start_time=0.,
        _state_epochs={'vehicle':(3,0),'manipulator':(7,0)},_publish_replay_record=Mock())
    controller=SimpleNamespace(execution_id='nominal',execution_clock='paused_reset')
    assert Robot._execution_origin_before_release(robot,controller,{'sim_time':100.,'execution_time':0.})==0.
    robot.execution_gate.paused_components.clear()
    assert Robot._execution_origin_before_release(robot,controller,{'sim_time':102.015,'execution_time':.015})==0.
    record=robot._publish_replay_record.call_args.kwargs
    assert record['reset_feedback_stamp_ns']==12345 and record['native_vehicle_origin_s']==0.
    assert record['wall_sim_time_sec']==100.
    robot._publish_replay_record.assert_called_once()
    robot._replay_paused_origin=None
    with pytest.raises(DisturbanceAdmissionError,match='before either component'):
        Robot._execution_origin_before_release(robot,controller,{'sim_time':102.015,'execution_time':.015})


def test_actual_reference_clock_advances_first_issue_from_paused_origin():
    import numpy as np
    from simlab.controllers.cmd_replay import CmdReplayController
    node=Mock();params={'cmd_replay_profile':'','cmd_replay_enabled':False,'cmd_replay_max_sim_time_step_sec':1.}
    node.get_parameter.side_effect=lambda key:SimpleNamespace(value=params[key])
    controller=CmdReplayController(node,robot_prefix='robot_1_')
    controller.has_valid_playback=lambda:True
    controller.times_sec=np.array([0.,.02,.04]);controller.duration_sec=.06
    assert controller.start_playback(sim_time_sec=0.)
    controller.set_sim_time(.015)
    assert controller._sample_time_sec==pytest.approx(.015)
    controller.set_sim_time(.02)
    assert controller._sample_time_sec==pytest.approx(.02)


def test_pre_reset_receiver_heartbeat_cannot_arm_new_execution():
    s=DisturbanceExecutionStart();r=receivers()
    assert s.begin('exec',0.,r,1.,{'vehicle':4,'arm':8}) is None
    r['vehicle'][0]['generation']=4;r['arm'][0]['generation']=8
    context=s.begin('exec',0.,r,1.,{'vehicle':4,'arm':8})
    assert context.vehicle_generation==4 and context.arm_generation==8


def test_execution_clock_uses_completed_dynamics_time_not_wall_clock():
    from simlab.robot import Robot
    opted=SimpleNamespace(execution_clock='paused_reset')
    legacy=SimpleNamespace()
    assert Robot._execution_clock_time(None,opted,{'sim_time':200.,'execution_time':.015})==.015
    assert Robot._execution_clock_time(None,legacy,{'sim_time':200.,'execution_time':.015})==200.
    for value in (None,float('nan'),-1.):
        with pytest.raises(DisturbanceAdmissionError,match='native accumulated dynamics-time'):
            Robot._execution_clock_time(None,opted,{'sim_time':200.,'execution_time':value})
