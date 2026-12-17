"""Optional replay recording shares the MCAP owner and never writes sidecars."""
import json
from types import SimpleNamespace as NS
from unittest.mock import Mock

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


def _messages(robot):
    return [json.loads(call.args[0].data) for call in robot._replay_record_publisher.publish.call_args_list]


def test_replay_obstacle_summary_uses_current_snapshot():
    assert _robot()._dynamic_obstacle_summary_for_recording() == (1, 'path_blocker')


def test_replay_waits_for_owned_bag_and_sample_subscriber_before_admission():
    robot, controller = _robot(), _controller()
    owner = robot.recording_coordinator
    owner.acquire_replay_recording.return_value = ('shared-session', False)
    assert not robot._start_replay_session_recording(controller, {'sim_time': 1.})
    assert not robot._replay_record_ready
    owner.acquire_replay_recording.return_value = ('shared-session', True)
    robot._replay_record_publisher.get_subscription_count.return_value = 0
    assert not robot._start_replay_session_recording(controller, {'sim_time': 1.})
    robot._replay_record_publisher.get_subscription_count.return_value = 1
    assert robot._start_replay_session_recording(controller, {'sim_time': 1.})
    assert robot._replay_record_ready
    assert owner.records.record.call_args.args[0]['event'] == 'start'
    robot._replay_record_publisher.publish.assert_not_called()
    owner.start.assert_not_called()


def test_failed_or_replaced_admission_does_not_leave_replay_armed():
    robot, controller = _robot(), _controller()
    owner = robot.recording_coordinator
    owner.acquire_replay_recording.return_value = ('original-session', False)
    assert not robot._start_replay_session_recording(controller, {'sim_time': 1.})
    owner.acquire_replay_recording.return_value = ('replacement-session', True)
    assert not robot._start_replay_session_recording(controller, {'sim_time': 1.})
    controller.mark_reset_failed.assert_called_once()
    assert robot._replay_record_participant is None
    owner.release_replay_recording.assert_called_once()
    owner.stop.assert_not_called()


def test_replay_admission_timeout_releases_participant(monkeypatch):
    robot, controller = _robot(), _controller()
    robot.recording_coordinator.acquire_replay_recording.return_value = ('shared-session', False)
    now = [1.]
    monkeypatch.setattr('simlab.robot.time.monotonic', lambda: now[0])
    assert not robot._start_replay_session_recording(controller, {'sim_time': 1.})
    now[0] = 14.
    assert not robot._start_replay_session_recording(controller, {'sim_time': 1.})
    controller.mark_reset_failed.assert_called_once()
    robot.recording_coordinator.release_replay_recording.assert_called_once()


def test_recording_preserves_rows_and_actual_hold_targets_without_files(tmp_path, monkeypatch):
    robot, controller = _robot(), _controller()
    state = {'sim_time': 1., 'q': [1, 2, 3, 4], 'grasper_q': [0]}
    monkeypatch.setattr('simlab.robot.time.time', lambda: 1234.5)
    assert robot._start_replay_session_recording(controller, state)
    robot._record_replay_sample(controller, state, [0]*6, [0]*5)
    row = _messages(robot)[0]['row']
    assert row['target_vehicle_z'] == 2.
    assert [row[f'ref_alpha_axis_{axis}'] for axis in 'edcb'] == [3.1, .7, .4, 2.1]
    assert row['wall_time_sec'] == 1234.5 and row['dynamic_obstacle_ids'] == 'path_blocker'
    robot._stop_replay_session_recording('done')
    assert list(tmp_path.iterdir()) == []
    contexts = [call.args[0] for call in robot.recording_coordinator.records.record.call_args_list]
    assert [context['event'] for context in contexts] == ['start', 'stop']
    assert all(context['session_id'] == 'shared-session' for context in contexts)
    assert all(context['schema'] == 'simlab.replay_session.v1' for context in contexts)
    robot.recording_coordinator.stop.assert_not_called()


def test_replay_samples_are_unique_per_advanced_simulation_time():
    robot, controller = _robot(), _controller()
    assert robot._start_replay_session_recording(controller, {'sim_time': 1.})
    for sim_time in (1., 1., .5, 2.):
        robot._record_replay_sample(controller, {'sim_time': sim_time}, [0]*6, [0]*5)
    assert [message['row']['sim_time_sec'] for message in _messages(robot)] == [1., 2.]


def test_replaced_session_is_never_stopped_or_labelled_with_old_rows():
    robot, controller = _robot(), _controller()
    assert robot._start_replay_session_recording(controller, {'sim_time': 1.})
    participant = robot._replay_record_participant
    robot.recording_coordinator.session_id = 'new-user-session'
    robot._record_replay_sample(controller, {'sim_time': 2.}, [0]*6, [0]*5)
    robot._replay_record_publisher.publish.assert_not_called()
    robot.recording_coordinator.release_replay_recording.assert_called_once_with(participant, 'shared-session')
    robot.recording_coordinator.stop.assert_not_called()
    assert robot._replay_record_controller is None


def test_missing_recording_owner_rejects_optional_recorded_replay():
    robot, controller = _robot(), _controller()
    robot.recording_coordinator = None
    assert not robot._start_replay_session_recording(controller, {'sim_time': 1.})
    controller.mark_reset_failed.assert_called_once()
