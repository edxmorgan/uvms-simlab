from unittest.mock import Mock
import pytest
from test_replay_obstacle_recording import _robot, _controller


@pytest.mark.parametrize('phase',['recording','stopping_video','stopping_mcap','finalizing'])
def test_next_pass_waits_for_previous_recording_finalization(phase):
    robot,c=_robot(),_controller();owner=robot.recording_coordinator
    owner.snapshot.return_value=dict(state=phase,stop_requested=True,error='')
    owner.acquire_replay_recording.return_value=(None,False)
    assert not robot._start_replay_session_recording(c,{'sim_time':1.})
    c.mark_reset_failed.assert_not_called()
    owner.acquire_replay_recording.assert_not_called()
    assert robot._replay_record_session_id is None
    owner.snapshot.return_value=dict(state='idle',stop_requested=True,error='')
    owner.acquire_replay_recording.return_value=('next-session',True);owner.session_id='next-session'
    assert robot._start_replay_session_recording(c,{'sim_time':1.})
    assert robot._replay_record_session_id=='next-session'


def test_five_passes_use_distinct_sessions_after_each_finalize():
    robot,c=_robot(),_controller();owner=robot.recording_coordinator
    for index in range(5):
        c._current_pass=index
        if index:
            owner.snapshot.return_value=dict(state='finalizing',stop_requested=True,error='')
            assert not robot._start_replay_session_recording(c,{'sim_time':1.})
            c.mark_reset_failed.assert_not_called()
        owner.snapshot.return_value=dict(state='idle',stop_requested=False,error='')
        owner.session_id=f'pass-{index}'
        owner.acquire_replay_recording.return_value=(owner.session_id,True)
        assert robot._start_replay_session_recording(c,{'sim_time':1.})
        robot._stop_replay_session_recording('pass_complete' if index<4 else 'complete')
    assert owner.release_replay_recording.call_count==5
    assert owner.acquire_replay_recording.call_count==5
    c.mark_reset_failed.assert_not_called()


def test_stuck_finalization_expires_existing_admission_timeout(monkeypatch):
    robot,c=_robot(),_controller();owner=robot.recording_coordinator
    owner.snapshot.return_value=dict(state='finalizing',stop_requested=True,error='')
    now=[1.];monkeypatch.setattr('simlab.robot.time.monotonic',lambda:now[0])
    assert not robot._start_replay_session_recording(c,{'sim_time':1.})
    now[0]=14.
    assert not robot._start_replay_session_recording(c,{'sim_time':1.})
    c.mark_reset_failed.assert_called_once()


from test_recording_coordinator import owner, ack, finish_stop


def test_five_recorded_passes_through_real_coordinator(owner):
    robot,c=_robot(),_controller();robot.recording_coordinator=owner
    sessions=[]
    for index in range(5):
        c._current_pass=index
        if index:
            assert owner.active
            assert not robot._start_replay_session_recording(c,{'sim_time':1.})
            assert not c.mark_reset_failed.called, (owner.snapshot(),robot.node.get_logger().error.call_args_list)
            finish_stop(owner)
        assert not robot._start_replay_session_recording(c,{'sim_time':1.})
        sessions.append(owner.session_id)
        ack(owner)
        assert robot._start_replay_session_recording(c,{'sim_time':1.})
        robot._stop_replay_session_recording('pass_complete' if index<4 else 'complete')
    finish_stop(owner)
    assert len(set(sessions))==5
    assert sum(request.command=='start' for request,_ in owner.requests)==5
    assert sum(request.command=='stop' for request,_ in owner.requests)==5
    c.mark_reset_failed.assert_not_called()


@pytest.mark.parametrize('pass_index',[1,2,3,4,5])
def test_stop_event_keeps_pass_identity_after_replay_counter_advances(pass_index):
    robot,c=_robot(),_controller();owner=robot.recording_coordinator
    owner.snapshot.return_value=dict(state='recording',stop_requested=False,error='')
    c._current_pass=pass_index-1
    assert robot._start_replay_session_recording(c,{'sim_time':1.})
    c._current_pass=pass_index if pass_index<5 else 0
    robot._stop_replay_session_recording('pass_complete' if pass_index<5 else 'complete')
    stop=owner.records.record.call_args.args[0]
    assert stop['event']=='stop' and stop['pass_index']==pass_index


def test_recording_admission_reports_underlying_storage_error():
    robot, controller = _robot(), _controller()
    owner = robot.recording_coordinator
    owner.snapshot.return_value = dict(state='idle', stop_requested=True,
                                      error='Recording session failed: No space left on device')
    owner.acquire_replay_recording.return_value = (None, False)
    assert not robot._start_replay_session_recording(controller, {'sim_time': 1.})
    controller.mark_reset_failed.assert_called_once()
    messages = [str(call.args[0]) for call in robot.node.get_logger().error.call_args_list]
    assert any('No space left on device' in message for message in messages)
