"""Exercise ownership races, cancellation and failure cleanup without a robot."""
from concurrent.futures import Future
from types import SimpleNamespace as NS
from unittest.mock import Mock
import time

import pytest
from rclpy.clock import ClockType
from simlab.srv import RecordingSession
from simlab.recording_coordinator import RecordingCoordinator, RecordingState as State
from simlab.recording_records import RecordingRecords


class Worker:
    def __init__(self, **kwargs):
        self.jobs = []
    def submit(self, function):
        future = Future()
        self.jobs.append((function, future))
        return future
    def finish(self):
        function, future = self.jobs.pop(0)
        try:
            future.set_result(function())
        except Exception as error:
            future.set_exception(error)
    def shutdown(self, **kwargs):
        pass


class Capture:
    def __init__(self, directory):
        self.directory = directory
        self.process = None
        self.video = None
        self.picture_path = None
        self.cancelled = False
        self.stop_calls = 0
        self.start_calls = 0
        self.picture_calls = 0
        self.pending_frames = []
    def prepare_session(self):
        if self.process is not None:
            raise RuntimeError('previous encoder still active')
        self.pending_frames.clear()
        self.video = self.picture_path = None
        self.cancelled = False
    def start(self):
        self.start_calls += 1
        if self.cancelled:
            self.cancelled = False
            raise RuntimeError('startup cancelled')
        self.process = object()
        self.video = 'current.mp4'
        return 'started'
    def cancel_start(self):
        self.cancelled = True
    def stop(self):
        self.stop_calls += 1
        self.process = None
        return 'saved'
    def poll(self):
        return None
    def picture(self):
        self.picture_calls += 1
        if self.cancelled:
            self.cancelled = False
            raise RuntimeError('picture cancelled')
        self.picture_path = self.directory/'current.png'
        return 'picture'
    def drain_frame_timestamps(self, limit=128):
        frames, self.pending_frames = self.pending_frames[:limit], self.pending_frames[limit:]
        return frames
    def timing_metadata(self):
        return {'first_frame_wall_time_ns': 123}


class MemoryRecords(RecordingRecords):
    def __init__(self, directory, session_id):
        super().__init__(directory, session_id)
        self.events = []
    def record(self, event):
        accepted = super().record(event)
        if accepted:
            self.events.append(event)
        return accepted


@pytest.fixture
def owner(monkeypatch, tmp_path):
    monkeypatch.setattr('simlab.recording_coordinator.ThreadPoolExecutor', Worker)
    monkeypatch.setattr('simlab.recording_coordinator.RVizCapture', Capture)
    monkeypatch.setattr('simlab.recording_coordinator.RecordingRecords', MemoryRecords)
    node = Mock()
    node.get_clock.return_value.clock_type = ClockType.ROS_TIME
    node.get_clock.return_value.now.return_value.nanoseconds = 123456
    node.get_parameter.side_effect = lambda key: NS(value=str(tmp_path) if key == 'recording_directory' else False)
    client = Mock()
    node.create_client.return_value = client
    client.service_is_ready.return_value = True
    requests = []
    def call(request):
        future = Future()
        requests.append((request, future))
        return future
    client.call_async.side_effect = call
    result = RecordingCoordinator(node)
    result.requests = requests
    return result


def ack(owner, operation='start', success=True, session_id=None, recorder_id='recorder', **kwargs):
    if operation in ('append', 'stop'):
        for _ in range(128):
            if any(r.command == operation and not f.done() for r, f in owner.requests):
                break
            if owner._append_future is not None and operation == 'stop':
                ack(owner, 'append')
            elif owner.worker.jobs:
                owner.worker.finish(); owner.update()
            else:
                owner.update()
    request, future = next((r, f) for r, f in reversed(owner.requests) if r.command == operation and not f.done())
    response = RecordingSession.Response(success=success, recording=operation in ('start', 'append'),
        session_id=(owner.session_id if operation in ('start', 'append') else '') if session_id is None else session_id,
        bag_dir=str(owner.session_directory/'mcap'), recorder_id=recorder_id, clock_type=int(ClockType.ROS_TIME),
        use_sim_time=False, monotonic_time_ns=time.monotonic_ns(), message='acknowledged')
    for key, value in kwargs.items():
        setattr(response, key, value)
    future.set_result(response)
    owner.update()


def start_both(owner):
    assert owner.start('both')
    ack(owner)
    owner.worker.finish()
    owner.update()
    assert owner.state == State.RECORDING


def finish_stop(owner):
    for _ in range(128):
        if not owner.active:
            return
        if owner._append_future is not None:
            ack(owner, 'append')
        elif owner.worker.jobs:
            owner.worker.finish(); owner.update()
        elif owner._bag_future is not None:
            ack(owner, 'stop')
        else:
            owner.update()
    raise AssertionError(owner.snapshot())


@pytest.mark.parametrize('mode', ['mcap', 'both', 'picture'])
def test_every_capture_mode_admits_mcap_before_capture(owner, mode):
    assert owner.start(mode)
    assert owner.state == State.STARTING_MCAP
    assert not owner.worker.jobs
    assert owner.capture.start_calls == owner.capture.picture_calls == 0
    ack(owner)
    if mode == 'mcap':
        assert owner.state == State.RECORDING
    else:
        assert owner.state == State.STARTING_VIDEO
        owner.worker.finish(); owner.update()
        assert owner.capture.start_calls == int(mode == 'both')
        assert owner.capture.picture_calls == int(mode == 'picture')
    if mode != 'picture':
        owner.stop()
    finish_stop(owner)
    assert owner.records.manifest['mode'] == mode
    assert owner.records.manifest['stored_in_mcap']
    if mode == 'picture':
        assert owner.records.manifest['picture_path'].endswith('current.png')


def test_video_without_mcap_mode_is_not_available(owner):
    assert not owner.start('video')
    assert owner.requests == []


def test_owned_bag_covers_video_and_stop_waits_for_worker(owner):
    assert owner.start('both')
    assert owner.worker.jobs == []
    ack(owner)
    assert owner.state == State.STARTING_VIDEO
    owner.worker.finish(); owner.update()
    owner.stop()
    assert not any(r.command == 'stop' for r, f in owner.requests)
    finish_stop(owner)
    assert owner.state == State.IDLE
    assert owner.capture.stop_calls == 1
    assert owner.records.manifest['bag_dir'] == str(owner.session_directory/'mcap')
    assert owner.records.manifest['stop_confirmed']


def test_stale_preflight_cannot_adopt_foreign_bag(owner):
    owner.start('both')
    ack(owner, success=False, session_id='someone-else', bag_dir='/tmp/foreign')
    owner.update()
    assert owner.state == State.IDLE
    assert owner.capture.process is None
    assert not any(r.command == 'stop' for r, f in owner.requests)


def test_stop_during_mcap_start_waits_for_ack_then_stops_without_video(owner):
    owner.start('both')
    assert owner.stop()
    ack(owner)
    assert owner.capture.start_calls == 0
    ack(owner, 'stop'); owner.update()
    assert owner.state == State.IDLE


def test_stop_during_video_start_cancels_worker_and_cleans_bag(owner):
    owner.start('both'); ack(owner)
    owner.stop()
    assert owner.capture.cancelled
    owner.worker.finish(); owner.update()
    ack(owner, 'stop'); owner.update()
    assert owner.state == State.IDLE
    assert 'cancelled' in owner.records.manifest['error']


def test_lost_start_ack_still_sends_owned_stop(owner):
    owner.start('both')
    owner._bag_deadline = 0
    owner.update()
    ack(owner, 'stop'); owner.update()
    assert [r.command for r, f in owner.requests] == ['start', 'stop']
    assert owner.requests[-1][0].session_id == owner.session_id
    assert owner.state == State.IDLE


@pytest.mark.parametrize('status', [
    dict(recording=False, session_id=''),
    dict(recording=True, session_id='foreign', recorder_id='replacement', bag_dir='/tmp/foreign')])
def test_external_stop_or_restart_stops_video_without_stopping_foreign_owner(owner, status):
    start_both(owner)
    changed = dict(owner.recorder_status, monotonic_time_ns=time.monotonic_ns())
    changed.update(status)
    owner.observe_status(changed)
    finish_stop(owner)
    assert owner.state == State.IDLE
    assert owner.capture.process is None
    assert owner.records.manifest['status'] == 'failed'
    assert owner.records.manifest['bag_dir'] == str(owner.session_directory/'mcap')
    assert not any(r.command == 'stop' for r, f in owner.requests)


def test_failed_writer_close_keeps_owner_for_retry(owner):
    start_both(owner)
    owner.observe_status(dict(owner.recorder_status, recording=False, error='flush failed',
                              monotonic_time_ns=time.monotonic_ns()))
    finish_stop(owner)
    assert any(r.command == 'stop' for r, f in owner.requests)
    assert owner.state == State.IDLE


def test_stop_rejection_retains_cleanup_state_until_owned_retry(owner):
    start_both(owner); owner.stop()
    while owner.worker.jobs:
        owner.worker.finish(); owner.update()
    ack(owner, 'stop', success=False, session_id=owner.session_id, recording=False)
    assert owner.state == State.RECOVERY
    owner.stop(); ack(owner, 'stop'); owner.update()
    assert owner.state == State.IDLE


def test_heartbeat_loss_stops_video_and_requires_owned_cleanup(owner):
    start_both(owner)
    owner._last_status = 0
    owner.update()
    finish_stop(owner)
    assert owner.records.manifest['status'] == 'failed'
    assert 'heartbeat' in owner.records.manifest['error']


def test_view_errors_cannot_interrupt_cleanup(owner):
    owner.on_change = Mock(side_effect=RuntimeError('view gone'))
    start_both(owner); owner.stop(); finish_stop(owner)
    assert owner.state == State.IDLE
    assert owner.records.manifest['stop_confirmed']


def test_clock_reset_creates_new_mapping_segment(owner):
    owner.start('mcap'); ack(owner)
    owner.node.get_parameter.side_effect = lambda key: NS(value=True)
    owner._clock_received(NS(clock=NS(sec=10, nanosec=0)))
    owner._clock_received(NS(clock=NS(sec=1, nanosec=0)))
    assert [e['event'] for e in owner.records.events][-2:] == ['clock_reset', 'clock_observation']
    assert owner.records.events[-1]['clock_segment'] == 1


def test_cancelled_start_never_calls_start_success_observer(owner):
    observer = Mock()
    owner.start('mcap', on_success=observer)
    owner.stop(); ack(owner); ack(owner, 'stop'); owner.update()
    observer.assert_not_called()


def test_exhausted_shutdown_budget_leaves_noncancellable_worker_finalizer(owner):
    start_both(owner)
    def confirm_cleanup(timeout):
        owner._bag_possible = False
    owner._fallback_stop = Mock(side_effect=confirm_cleanup)
    owner.prepare_shutdown(timeout=0)
    assert owner._closed
    # Existing poll and finalizer remain queued; no owner needs to spin ROS.
    while owner.worker.jobs:
        owner.worker.finish()
    assert owner.capture.process is None
    assert owner.capture.stop_calls == 1
    assert owner.records.manifest['stop_confirmed']
    assert owner.records.manifest['video_path'] == 'current.mp4'


def test_invalid_context_shutdown_finalizes_records_without_ros_publication(owner):
    start_both(owner)
    owner.node.context.ok.return_value = False
    owner._fallback_stop = Mock(side_effect=lambda _: setattr(owner, '_bag_possible', False))
    owner.prepare_shutdown(timeout=.01)
    while owner.worker.jobs:
        owner.worker.finish()
    assert owner.records.manifest['stop_confirmed']
    assert owner.capture.process is None


def test_changed_clock_configuration_cannot_silently_change_admitted_mapping(owner):
    start_both(owner)
    owner.node.get_parameter.side_effect = lambda key: NS(value=True)
    owner.observe_status(dict(owner.recorder_status, use_sim_time=True,
                              monotonic_time_ns=time.monotonic_ns()))
    assert owner._stop_requested
    assert owner._admitted_clock['use_sim_time'] is False
    finish_stop(owner)
    assert owner.records.manifest['status'] == 'failed'


def test_delayed_status_cannot_override_acknowledged_owner(owner):
    start_both(owner)
    owner.observe_status(dict(owner.recorder_status, recording=False, session_id='',
                              monotonic_time_ns=owner._remote_stamp-1))
    assert not owner._stop_requested
    assert owner.recorder_recording


@pytest.mark.parametrize('stop_signal', ['SIGINT', 'SIGTERM'])
def test_signal_shutdown_closes_owned_bag_and_video_with_real_ros(tmp_path, recording_ros_domain, stop_signal):
    """Signals must finalize one MCAP store containing metadata and every frame."""
    import json
    import os
    import selectors
    import shutil
    import signal
    import subprocess
    import sys
    import threading
    import rclpy
    from simlab.bag_recorder import BagRecorder
    if shutil.which('ffmpeg') is None:
        pytest.skip('FFmpeg not installed')
    rclpy.init()
    bag = BagRecorder([], bag_base_dir=str(tmp_path/'mcap'))
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(bag)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    script = r'''
from pathlib import Path
import sys
from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor
from simlab.shutdown import run_node
from simlab.recording_coordinator import RecordingCoordinator, RecordingState
class Demo(Node):
    def __init__(self):
        super().__init__('recording_signal_check')
        directory=Path(sys.argv[1]); directory.mkdir(parents=True,exist_ok=True)
        self.declare_parameter('recording_directory',str(directory))
        self.owner=RecordingCoordinator(self)
        self.owner.capture._input=lambda:['-use_wallclock_as_timestamps','1','-f','lavfi','-i','testsrc=size=320x240:rate=30']
        self.requested=False; self.printed=False
        self.timer=self.create_timer(.1,self.check)
    def check(self):
        if not self.requested and self.owner.client.service_is_ready():
            self.requested=self.owner.start('both')
        if self.owner.state==RecordingState.RECORDING and not self.printed:
            self.printed=True; print('READY',flush=True)
    def prepare_shutdown(self,executor=None):
        self.owner.prepare_shutdown(executor=executor)
run_node(Demo,executor_factory=SingleThreadedExecutor)
'''
    process = None
    output = b''
    try:
        process = subprocess.Popen([sys.executable, '-u', '-c', script, str(tmp_path/'video')],
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            deadline = time.monotonic()+15
            while b'READY\n' not in output and time.monotonic() < deadline:
                if selector.select(.2):
                    chunk = os.read(process.stdout.fileno(), 65536)
                    if not chunk:
                        break
                    output += chunk
        assert b'READY\n' in output, output.decode()
        process.send_signal(getattr(signal, stop_signal))
        tail, _ = process.communicate(timeout=12)
        output += tail
        assert process.returncode == 0, output.decode()
        assert b'Traceback' not in output, output.decode()
        assert not bag._recording and not bag._session_id
        import rosbag2_py
        from rclpy.serialization import deserialize_message
        from std_msgs.msg import String
        reader = rosbag2_py.SequentialReader()
        reader.open(rosbag2_py.StorageOptions(uri=bag.bag_dir, storage_id='mcap'),
                    rosbag2_py.ConverterOptions('cdr', 'cdr'))
        records = []
        while reader.has_next():
            topic, payload, _ = reader.read_next()
            if topic == '/recording/video_sync':
                batch = json.loads(deserialize_message(payload, String).data)
                records.extend(batch['records'])
        manifests = [record for record in records if record['event'] == 'session_metadata']
        assert len(manifests) == 1
        manifest = manifests[0]
        assert manifest['mcap_finalization'] == 'close requested after this record'
        assert manifest['video_path']
        from pathlib import Path
        session_folder = Path(manifest['bag_dir']).parent
        assert Path(bag.bag_dir) == Path(manifest['bag_dir'])
        assert Path(manifest['video_path']).parent == session_folder
        assert manifest['video_timing']['source_frame_count'] > 0
        frames = [frame for record in records if record['event'] == 'video_frames'
                  for frame in record['frames']]
        numbers = [frame['frame'] for frame in frames]
        assert len(numbers) == len(set(numbers)), 'MCAP frame records must not be duplicated by retry'
        assert len(numbers) == manifest['video_timing']['source_frame_count']
        assert set(numbers) == set(range(manifest['video_timing']['source_frame_count']))
        assert manifest['video_timing']['dropped_frame_timestamps'] == 0
        assert not [path for path in tmp_path.rglob('*')
                    if path.suffix in ('.json', '.jsonl', '.csv')]
        probe = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=start_time',
                                '-of', 'json', manifest['video_path']], capture_output=True, text=True, check=True)
        assert json.loads(probe.stdout)['streams'][0]['start_time'] == '0.000000'
    finally:
        if process is not None and process.poll() is None:
            process.kill(); process.communicate()
        executor.shutdown()
        thread.join(timeout=2)
        bag.destroy_node()
        rclpy.try_shutdown()


@pytest.fixture
def recording_ros_domain(monkeypatch):
    """Lease an isolated DDS domain across parallel test processes."""
    import fcntl
    from pathlib import Path
    leased = None
    for domain in range(130, 170):
        candidate = Path(f'/tmp/uvms_recording_test_domain_{domain}.lock').open('a')
        try:
            fcntl.flock(candidate.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            candidate.close()
            continue
        leased = candidate
        monkeypatch.setenv('ROS_DOMAIN_ID', str(domain))
        break
    if leased is None:
        pytest.skip('No isolated DDS test domain available')
    try:
        yield domain
    finally:
        leased.close()


def test_shutdown_preserves_failure_from_pending_worker_stop(owner):
    start_both(owner)
    # Complete the in-flight poll so Stop itself is queued.
    owner.worker.finish(); owner._consume_video()
    def failed_stop():
        owner.capture.process = None
        raise RuntimeError('encoder finalization failed')
    owner.capture.stop = failed_stop
    owner.stop()
    owner._fallback_stop = Mock(side_effect=lambda _: setattr(owner, '_bag_possible', False))
    owner.prepare_shutdown(timeout=0)
    while owner.worker.jobs:
        owner.worker.finish()
    assert owner.records.manifest['status'] == 'failed'
    assert 'encoder finalization failed' in owner.records.manifest['error']


def test_autostart_waits_for_recorder_and_uses_normal_session_owner(owner):
    owner._autostart_pending = True
    owner.client.service_is_ready.return_value = False
    owner.update()
    assert owner.state == State.IDLE and owner._autostart_pending
    owner.client.service_is_ready.return_value = True
    owner.update()
    assert owner.mode == 'mcap' and owner.state == State.STARTING_MCAP
    ack(owner)
    assert owner.state == State.RECORDING and not owner._autostart_pending
    owner.stop(); ack(owner, 'stop'); owner.update(); owner.update()
    assert owner.state == State.IDLE
    commands = [request.command for request, future in owner.requests]
    assert commands[0] == 'start' and commands[-1] == 'stop'
    assert all(command in ('start', 'append', 'stop') for command in commands)


def test_explicit_start_supersedes_pending_autostart(owner):
    owner._autostart_pending = True
    assert owner.start('both')
    assert not owner._autostart_pending


def test_lost_append_reply_is_recovered_in_owned_final_stop(owner):
    import json
    start_both(owner)
    request, future = next((request, future) for request, future in owner.requests
                           if request.command == 'append' and not future.done())
    batch_id = json.loads(request.record_json)['batch_id']
    future.set_exception(RuntimeError('reply lost'))
    owner.update()
    finish_stop(owner)
    final_request = next(request for request, future in reversed(owner.requests) if request.command == 'stop')
    final_batch = json.loads(final_request.record_json)
    assert final_batch['prior_batches'][0]['batch_id'] == batch_id
    assert final_batch['records'][-1]['event'] == 'session_metadata'
    assert owner.records.manifest['status'] == 'failed'
    assert owner.records.manifest['dropped_events'] == 0


def test_shutdown_keeps_an_already_prepared_final_batch(owner):
    import json
    start_both(owner)
    owner.stop()
    while owner._append_future is not None:
        ack(owner,'append')
    # Drain poll and stop, leaving final-payload preparation queued.
    for _ in range(20):
        if owner._final_payload_future is not None:
            break
        owner.worker.finish(); owner.update()
    assert owner._final_payload_future is not None
    owner.worker.finish()  # Payload is done, but its result has not reached the ROS timer.
    first=owner._final_payload_future.result()[0]
    owner._fallback_stop=Mock(side_effect=lambda _: setattr(owner,'_bag_possible',False))
    owner.prepare_shutdown(timeout=0)
    while owner.worker.jobs:
        owner.worker.finish()
    assert owner._final_payload==first
    assert json.loads(first)['records'][-1]['event']=='session_metadata'


def test_new_picture_session_does_not_reuse_previous_image(owner):
    owner.capture.picture_path='previous.png'
    owner.start('picture')
    assert owner.capture.picture_path is None
    assert owner.snapshot()['video_path']==''


def test_admission_discards_old_frames_before_waiting_for_mcap_ack(owner):
    owner.capture.pending_frames = [dict(frame=999, wall_time_ns=123)]
    assert owner.start('both')
    owner.update()
    assert owner.capture.pending_frames == []
    assert not any(event['event'] == 'video_frames' for event in owner.records.events)


def test_rejected_capture_reset_does_not_mutate_session_admission(owner):
    owner.capture.process = object()
    previous = (owner.session_id, owner.session_directory, owner.mode, owner.records)
    assert not owner.start('both')
    assert (owner.session_id, owner.session_directory, owner.mode, owner.records) == previous
    assert owner.requests == []
    assert owner.state == State.IDLE


def test_final_payload_worker_failure_still_closes_owned_mcap_with_failed_metadata(owner):
    import json
    start_both(owner)
    owner._prepare_final_payload = Mock(side_effect=ValueError('invalid final metadata'))
    owner.stop()
    finish_stop(owner)
    request = next(request for request, _ in reversed(owner.requests) if request.command == 'stop')
    metadata = json.loads(request.record_json)['records'][-1]
    assert request.session_id == owner.session_id
    assert metadata['event'] == 'session_metadata'
    assert metadata['status'] == 'failed' and not metadata['metadata_complete']
    assert 'invalid final metadata' in metadata['error']
    assert owner.records.manifest['stop_confirmed']
    assert owner.records.manifest['stored_in_mcap']
    assert not owner.records.manifest['metadata_complete']
    owner._prepare_final_payload.assert_called_once()


def test_timing_metadata_observer_failure_cannot_interrupt_stop_or_runtime_finalize(owner):
    import json
    start_both(owner)
    owner.capture.timing_metadata = Mock(side_effect=RuntimeError('timing observer unavailable'))
    owner.stop(); finish_stop(owner)
    assert owner.records.manifest['stop_confirmed']
    assert owner.records.manifest['stored_in_mcap']
    assert not owner.records.manifest['metadata_complete']
    assert 'timing observer unavailable' in owner.records.manifest['error']
    request = next(request for request, _ in reversed(owner.requests) if request.command == 'stop')
    assert json.loads(request.record_json)['records'][-1]['status'] == 'failed'


@pytest.mark.parametrize('prepared_future', [False, True])
def test_shutdown_payload_preparation_failure_cannot_skip_owned_stop(owner, prepared_future):
    import json
    start_both(owner)
    owner._prepare_final_payload = Mock(side_effect=ValueError('invalid shutdown metadata'))
    if prepared_future:
        future = Future()
        future.set_exception(ValueError('invalid shutdown metadata'))
        owner._final_payload_future = future
    def confirm_cleanup(_):
        metadata = json.loads(owner._final_payload)['records'][-1]
        assert metadata['status'] == 'failed' and not metadata['metadata_complete']
        owner._bag_possible = False
        owner._metadata_stored = True
    owner._fallback_stop = Mock(side_effect=confirm_cleanup)
    owner.node.context.ok.return_value = False
    owner.prepare_shutdown(timeout=0)
    while owner.worker.jobs:
        owner.worker.finish()
    owner._shutdown_future.result()
    owner._fallback_stop.assert_called_once()
    assert owner.records.manifest['stop_confirmed']
    assert owner.records.manifest['stored_in_mcap']
    assert not owner.records.manifest['metadata_complete']
    assert owner._prepare_final_payload.call_count == int(not prepared_future)


def test_total_metadata_encoding_failure_still_closes_without_claiming_persistence(owner, monkeypatch):
    start_both(owner)
    owner._prepare_final_payload = Mock(side_effect=ValueError('normal encoding failed'))
    owner.stop()
    while owner._append_future is not None:
        ack(owner, 'append')
    # Fail only the minimal fallback encoder after existing append submission.
    monkeypatch.setattr('simlab.recording_coordinator.json.dumps',
                        Mock(side_effect=TypeError('fallback encoding failed')))
    finish_stop(owner)
    request = next(request for request, _ in reversed(owner.requests) if request.command == 'stop')
    assert request.record_json == ''
    assert owner.records.manifest['status'] == 'failed'
    assert owner.records.manifest['stop_confirmed']
    assert not owner.records.manifest['stored_in_mcap']
    assert not owner.records.manifest['metadata_complete']


def test_shutdown_timing_observer_failure_still_closes_mcap_and_finalizes_runtime_outcome(owner):
    start_both(owner)
    owner.capture.timing_metadata = Mock(side_effect=RuntimeError('shutdown timing observer unavailable'))
    owner.node.context.ok.return_value = False
    owner._fallback_stop = Mock(side_effect=lambda _: setattr(owner, '_bag_possible', False))
    owner.prepare_shutdown(timeout=0)
    while owner.worker.jobs:
        owner.worker.finish()
    owner._shutdown_future.result()
    owner._fallback_stop.assert_called_once()
    assert owner.records.manifest['stop_confirmed']
    assert owner.records.manifest['status'] == 'failed'
    assert not owner.records.manifest['metadata_complete']


def test_replay_participants_share_one_owned_mcap_until_last_release(owner):
    session, ready = owner.acquire_replay_recording('robot_1:pass_1')
    assert session and not ready and owner.mode == 'mcap'
    other, ready = owner.acquire_replay_recording('robot_2:pass_1')
    assert other == session and not ready
    assert [request.command for request, _ in owner.requests] == ['start']
    ack(owner)
    assert owner.acquire_replay_recording('robot_1:pass_1') == (session, True)
    assert owner.release_replay_recording('robot_1:pass_1', session)
    assert not owner._stop_requested
    assert owner.release_replay_recording('robot_2:pass_1', session)
    assert owner._stop_requested
    finish_stop(owner)
    assert owner.state == State.IDLE


@pytest.mark.parametrize('mode', ['mcap', 'both'])
def test_replay_release_never_stops_a_user_created_session(owner, mode):
    owner.start(mode); ack(owner)
    if mode == 'both':
        owner.worker.finish(); owner.update()
    session, ready = owner.acquire_replay_recording('robot_1:pass_1')
    assert session == owner.session_id and ready
    assert owner.release_replay_recording('robot_1:pass_1', session)
    assert not owner._stop_requested
    assert not any(request.command == 'stop' for request, _ in owner.requests)


def test_last_replay_release_cancels_its_start_before_video_or_motion(owner):
    session, ready = owner.acquire_replay_recording('robot_1:pass_1')
    assert not ready
    assert owner.release_replay_recording('robot_1:pass_1', session)
    assert owner._startup_cancelled
    ack(owner); finish_stop(owner)
    assert owner.state == State.IDLE
    assert owner.capture.start_calls == 0


def test_stale_replay_release_cannot_stop_or_join_replacement_session(owner):
    session, _ = owner.acquire_replay_recording('robot_1:pass_1')
    ack(owner)
    owner.stop(); finish_stop(owner)
    assert owner.start('mcap')
    replacement = owner.session_id
    assert replacement != session
    ack(owner)
    assert owner.acquire_replay_recording('robot_1:pass_1') == (None, False)
    assert owner.release_replay_recording('robot_1:pass_1', session)
    assert not owner._stop_requested
    assert not owner.release_replay_recording('robot_1:pass_1', replacement)


def test_replay_acquisition_rejects_stopping_and_picture_sessions(owner):
    owner.start('picture')
    assert owner.acquire_replay_recording('robot_1:pass_1') == (None, False)
    owner.stop(); ack(owner); finish_stop(owner)
    owner.start('mcap'); ack(owner); owner.stop()
    assert owner.acquire_replay_recording('robot_1:pass_2') == (None, False)


def test_replay_acquisition_does_not_wait_on_a_failed_immediate_start(owner):
    owner.client.service_is_ready.return_value = False
    assert owner.acquire_replay_recording('robot_1:pass_1') == (None, False)
    assert not owner._replay_participants
