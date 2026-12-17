"""Endpoint counters require native completed-step brackets before finalization."""
from concurrent.futures import Future
from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from simlab.disturbance_terminal import COLUMNS, TerminalCounterDrain, TerminalCounterError, validate_snapshot


def snapshot(component='vehicle',generation=3,times=(.99,1.,1.01),power=-2.):
    return dict(schema='simlab.disturbance_terminal_snapshot.v1',component=component,
        generation=generation,latest_step=101,capacity=256,columns=list(COLUMNS),
        rows=[[t,.01,power,abs(power),power*t,abs(power)*t] for t in times])


def ready(data):
    f=Future();f.set_result(SimpleNamespace(success=True,message=json.dumps(data)));return f


def test_native_work_bracket_and_zero_nominal_counter_are_valid():
    assert validate_snapshot(snapshot(),'vehicle',3,1.005)
    assert validate_snapshot(snapshot(power=0.),'vehicle',3,1.005)
    assert not validate_snapshot(snapshot(times=(.97,.98)),'vehicle',3,1.005)


@pytest.mark.parametrize('change,reason',[
    (lambda d:d.update(generation=4),'generation mismatch'),
    (lambda d:d.update(component='arm'),'generation mismatch'),
    (lambda d:d['rows'][1].__setitem__(4,99.),'Signed injected work'),
    (lambda d:d['rows'][1].__setitem__(5,99.),'Absolute injected work'),
    (lambda d:d['rows'][1].__setitem__(0,1.002),'Non-contiguous'),
    (lambda d:d['rows'][0].__setitem__(2,float('nan')),'Invalid completed-step'),
    (lambda d:d.update(rows=[[1.01,.01,-2.,2.,-2.02,2.02]]),'left the native counter ring'),
])
def test_invalid_or_unbracketed_snapshot_cannot_finalize(change,reason):
    data=snapshot();change(data)
    with pytest.raises(TerminalCounterError,match=reason):validate_snapshot(data,'vehicle',3,1.005)


def test_asynchronous_drain_waits_for_both_and_retries_only_not_yet_reached_end():
    pending=Future();calls=[]
    def request(component):
        calls.append(component)
        if component=='vehicle':return ready(snapshot())
        return pending
    drain=TerminalCounterDrain({'vehicle':3,'arm':3},1.005,request,now=lambda:0.)
    assert not drain.poll() and calls==['vehicle','arm']
    assert not drain.poll() and calls==['vehicle','arm']  # Never issue duplicate in-flight RPCs.
    pending.set_result(SimpleNamespace(success=True,message=json.dumps(snapshot('arm',times=(.97,.98)))))
    assert not drain.poll()
    drain.request=lambda component:ready(snapshot(component))
    assert drain.poll() and set(drain.snapshots)=={'vehicle','arm'}
    assert drain.poll()


def test_missing_service_times_out_without_extrapolating_or_resetting():
    now=[0.]
    drain=TerminalCounterDrain({'vehicle':3,'arm':3},1.005,lambda c:None,now=lambda:now[0])
    assert not drain.poll()
    now[0]=3.
    with pytest.raises(TerminalCounterError,match='Timed out'):drain.poll()
    assert drain.snapshots=={}


def test_robot_records_both_snapshots_once_before_close(monkeypatch):
    from simlab.robot import Robot
    import simlab.robot as module
    evidence={'vehicle':snapshot(),'arm':snapshot('arm')}
    result=[False,True,True]
    drain=SimpleNamespace(poll=lambda:result.pop(0),recorded=False,snapshots=evidence,close=Mock())
    factory=Mock(return_value=drain);monkeypatch.setattr(module,'DisturbanceTerminalDrain',factory)
    robot=SimpleNamespace(prefix='robot_1_',node=Mock(),_replay_record_ready=True,
        _replay_paused_origin=dict(execution_id='exec',origin_s=0.,
            state_epochs={'vehicle':(3,0),'manipulator':(3,0)}),
        _state_epochs={'vehicle':(3,100),'manipulator':(3,100)},_publish_replay_record=Mock())
    controller=SimpleNamespace(execution_clock='paused_reset',execution_id='exec',duration_sec=1.005)
    assert not Robot._drain_replay_terminal_counters(robot,controller)
    robot._publish_replay_record.assert_not_called()
    assert Robot._drain_replay_terminal_counters(robot,controller)
    assert robot._publish_replay_record.call_count==2
    for call in robot._publish_replay_record.call_args_list:
        assert call.args==('disturbance_terminal_snapshot',)
        assert call.kwargs['data']==evidence[call.kwargs['component']]
        assert call.kwargs['assessed_duration_sec']==1.005 and call.kwargs['execution_id']=='exec'
    assert Robot._drain_replay_terminal_counters(robot,controller)
    assert robot._publish_replay_record.call_count==2
    Robot._close_replay_terminal_drain(robot);drain.close.assert_called_once()


@pytest.mark.parametrize('repeats',[1,2])
def test_disabled_completed_controller_keeps_polling_before_stop_or_repeat_reset(repeats):
    import time
    import numpy as np
    from simlab.robot import Robot,ControlMode
    from simlab.controllers.cmd_replay import CmdReplayController,CmdReplayState
    node=Mock();params={'cmd_replay_profile':'','cmd_replay_enabled':False,'cmd_replay_max_sim_time_step_sec':1.}
    node.get_parameter.side_effect=lambda key:SimpleNamespace(value=params[key])
    replay=CmdReplayController(node,robot_prefix='robot_1_')
    replay.enabled=True;replay.lifecycle_state=CmdReplayState.PLAYING
    replay.repeats=repeats;replay.times_sec=np.array([0.,.5]);replay.duration_sec=1.
    replay._sample_time_sec=1.;replay.set_sim_time=Mock()
    replay.subsystem_mode.update(vehicle='track_reference',manipulator='track_reference',feedback_controller='PID')
    robot=Robot.__new__(Robot);robot.node=node;robot.prefix='robot_1_'
    robot.control_mode=ControlMode.REPLAY;robot.sim_reset_hold=False
    robot.get_state=lambda:dict(status='active',sim_time=2.,pose=[0.]*6,body_vel=[0.]*6,
        q=[0.]*4,dq=[0.]*4,grasper_q=[0.],grasper_qdot=[0.],dt=.01)
    robot.active_controller_instance=lambda:replay
    robot._stop_replay_session_recording=Mock();robot.publish_commands=Mock()
    robot.reset_simulation_with_state=Mock();robot._control_tick=time.monotonic()-.01
    attempts=[]
    def drain(controller):
        attempts.append(controller)
        robot._replay_terminal_drain=SimpleNamespace()
        return len(attempts)>1
    robot._drain_replay_terminal_counters=drain
    robot.control_loop_callback()
    assert not replay.enabled and len(attempts)==1
    robot._stop_replay_session_recording.assert_not_called()
    robot.reset_simulation_with_state.assert_not_called()
    robot.control_loop_callback()
    assert len(attempts)==2
    robot._stop_replay_session_recording.assert_called_once_with('complete' if repeats==1 else 'pass_complete')
    assert robot.reset_simulation_with_state.call_count==(0 if repeats==1 else 1)
    for call in robot.publish_commands.call_args_list:
        assert call.args==([0.]*6,[0.]*5)
