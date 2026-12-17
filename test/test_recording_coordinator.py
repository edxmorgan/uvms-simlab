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



def test_lost_start_ack_still_sends_owned_stop(owner):
    owner.start('both')
    owner._bag_deadline = 0
    owner.update()
    ack(owner, 'stop'); owner.update()
    assert [r.command for r, f in owner.requests] == ['start', 'stop']
    assert owner.requests[-1][0].session_id == owner.session_id
    assert owner.state == State.IDLE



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
