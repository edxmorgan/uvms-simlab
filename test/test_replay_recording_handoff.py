from unittest.mock import Mock
from types import SimpleNamespace as NS
from simlab.robot import Robot


def _robot():
    robot = Robot.__new__(Robot)
    robot.node = Mock()
    robot.node.get_clock.return_value.now.return_value.nanoseconds = 1234567890
    robot.prefix = 'robot_1_'
    robot.sim_time = 4.2
    robot._replay_record_publisher = Mock()
    robot._replay_record_publisher.get_subscription_count.return_value = 1
    robot._replay_record_session_id = None
    robot._replay_record_controller = None
    robot._replay_record_participant = None
    robot._replay_record_ready = False
    robot._replay_record_wait_started = None
    robot._replay_last_recorded_sim_time = None
    robot.dynamic_obstacle_snapshot_provider = lambda: NS(obstacles=[NS(id='path_blocker')])
    robot.recording_coordinator = Mock(session_id='shared-session', recorder_recording=True)
    robot.recording_coordinator.acquire_replay_recording.return_value = ('shared-session', True)
    robot.recording_coordinator.records.record.return_value = True
    return robot


def _controller():
    from test_cmd_replay_columns import _controller as make_controller
    controller = make_controller(vehicle_mode='hold_initial', manipulator_mode='hold_initial')
    controller.profile_name = 'example'
    controller._current_pass = 0
    controller.reset_config = controller._default_reset_config()
    controller.reset_config['vehicle']['pose'] = [0, 0, 2, 0, 0, 0]
    controller.reset_config['manipulator']['position'] = [3.1, .7, .4, 2.1, 0]
    controller.current_sample_index = lambda: None
    controller.mark_reset_failed = Mock()
    return controller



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
