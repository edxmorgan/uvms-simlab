"""Backend-owned recording lifecycle; ROS callbacks never perform capture/file I/O."""
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from pathlib import Path
from datetime import datetime
import json
import time
import uuid

from rclpy.clock import Clock, ClockType
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from rosgraph_msgs.msg import Clock as ClockMessage
from std_msgs.msg import String
from simlab.srv import RecordingSession
from simlab.recording_records import RecordingRecords
from simlab.rviz_capture import RVizCapture


class RecordingState(str, Enum):
    IDLE = 'idle'
    STARTING_MCAP = 'starting_mcap'
    STARTING_VIDEO = 'starting_video'
    RECORDING = 'recording'
    STOPPING_VIDEO = 'stopping_video'
    STOPPING_MCAP = 'stopping_mcap'
    FINALIZING = 'finalizing'
    RECOVERY = 'cleanup_required'


class RecordingCoordinator:
    """One owner for menu/API recording, with owner-checked remote admission.

    Mutations run on the node's single ROS executor. The capture worker and
    capture worker returns results without calling back into the state machine.
    The recorder alone persists data; the coordinator only buffers transfer batches.
    Clock records describe observed clock correspondence, not rendering latency.
    """
    def __init__(self, node, on_change=None):
        self.node = node
        self.on_change = on_change
        if not node.has_parameter('recording_directory'):
            node.declare_parameter('recording_directory', str(Path.home()/'ros_ws'/'recordings'))
        self.directory = Path(node.get_parameter('recording_directory').value).expanduser().absolute()
        self.session_directory = None
        self.capture = RVizCapture(self.directory)
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='recording-capture')
        self.client = node.create_client(RecordingSession, '/bag_recorder_node/session')
        self.status_subscription = node.create_subscription(String, '/bag_recorder_node/status',
            self._status_received, QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.clock_subscription = node.create_subscription(ClockMessage, '/clock', self._clock_received,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.state = RecordingState.IDLE
        self.mode = None
        self.session_id = None
        self.recorder_status = {}
        self._remote_stamp = -1
        self._last_status = 0
        self._expected_recorder = None
        self._owned_bag_dir = ''
        self._bag_possible = False
        self._bag_future = None
        self._video_future = None
        self._append_future = None
        self._final_payload_future = None
        self.records = None
        self._stop_requested = False
        self._startup_cancelled = False
        self._closing = False
        self._closed = False
        self._error = ''
        self._last_clock = 0
        self._previous_sim_clock = None
        self._clock_segment = 0
        self._session_video_path = None
        self._metadata_stored = False
        self._metadata_complete = True
        self._final_payload_failed = False
        self._replay_participants = {}
        self._replay_created_session = None
        self._success_callback = None
        self._admitted_clock = self._clock_config()
        if not node.has_parameter('autostart_recording'):
            node.declare_parameter('autostart_recording', False)
        self._autostart_pending = bool(node.get_parameter('autostart_recording').value)
        self.timer = node.create_timer(.1, self.update, clock=Clock(clock_type=ClockType.STEADY_TIME))

    @property
    def active(self):
        return self.state != RecordingState.IDLE

    @property
    def recorder_recording(self):
        return bool(self.recorder_status.get('recording', False))

    def snapshot(self):
        return dict(state=self.state.value, mode=self.mode, session_id=self.session_id,
                    session_directory=str(self.session_directory) if self.session_directory else '',
                    bag_dir=self._owned_bag_dir or self.recorder_status.get('bag_dir', ''),
                    video_path=str(self._session_video_path) if self.mode == 'both' and self._session_video_path else '',
                    stop_requested=self._stop_requested, error=self._error)

    def _log(self, level, message):
        try:
            getattr(self.node.get_logger(), level)(message)
        except Exception:
            pass  # Observers cannot prevent resource cleanup, including teardown.

    def _notify(self):
        if self.on_change is not None:
            try:
                self.on_change()
            except Exception as error:
                self._log('warning', f'Recording view update failed: {error}')

    def _set_state(self, state):
        self.state = state
        self._notify()

    def _clock_config(self):
        return dict(clock_type=int(self.node.get_clock().clock_type),
                    use_sim_time=bool(self.node.get_parameter('use_sim_time').value))

    def _event(self, event, **data):
        before = time.time_ns()
        try:
            ros = self.node.get_clock().now().nanoseconds
        except Exception:
            ros = None
        after = time.time_ns()
        record = dict(schema='simlab.video_sync.v2', session_id=self.session_id, event=event,
                      wall_time_ns=(before+after)//2, ros_time_ns=ros,
                      clock_read_bracket_ns=after-before, monotonic_time_ns=time.monotonic_ns(),
                      clock_segment=self._clock_segment, **data)
        if self.records is not None:
            self.records.record(record)

    def _clock_received(self, message):
        if not self.active or not self._clock_config()['use_sim_time']:
            return
        stamp = message.clock.sec*1_000_000_000+message.clock.nanosec
        if self._previous_sim_clock is not None and stamp < self._previous_sim_clock:
            self._clock_segment += 1
            self._event('clock_reset', observed_clock_ns=stamp)
        self._previous_sim_clock = stamp
        self._event('clock_observation', observed_clock_ns=stamp)

    def _status_received(self, message):
        try:
            status = json.loads(message.data)
            if not isinstance(status['recording'], bool):
                raise ValueError('recording must be boolean')
            self.observe_status(status)
        except (ValueError, KeyError, TypeError) as error:
            self._log('warning', f'Ignoring invalid recorder status: {error}')

    def observe_status(self, status):
        same = status.get('recorder_id') == self.recorder_status.get('recorder_id')
        stamp = status.get('monotonic_time_ns', 0)
        if same and stamp < self._remote_stamp:
            return  # Ignore delayed status preceding an acknowledged transition.
        self.recorder_status = dict(status)
        self._remote_stamp = stamp
        self._last_status = time.monotonic()
        self._notify()
        if self._bag_possible and self._expected_recorder is not None:
            foreign = (status.get('recorder_id') != self._expected_recorder
                       or status.get('session_id') != self.session_id)
            lost = foreign or not status['recording'] or bool(status.get('error'))
            if lost and self.state not in (RecordingState.STOPPING_MCAP, RecordingState.FINALIZING):
                if foreign:
                    self._bag_possible = False  # Never stop a replacement/foreign bag.
                self._fail('Owned MCAP recording stopped or recorder identity changed.')
            elif not lost and any(status.get(k) != v for k, v in self._admitted_clock.items()):
                self._fail('Recorder clock configuration changed during recording.')

    def _request_bag(self, command):
        if not self.client.service_is_ready():
            raise RuntimeError(f'MCAP session {command} service is unavailable.')
        request = RecordingSession.Request(command=command, session_id=self.session_id,
                                            session_directory=str(self.session_directory),
                                            record_json=self._final_payload if command == 'stop' else '',
                                            **self._clock_config())
        self._bag_operation = command
        if command == 'start':
            self._bag_possible = True  # Even a transport exception can have an unknown remote outcome.
        self._bag_future = self.client.call_async(request)
        self._bag_deadline = time.monotonic()+5

    def start(self, mode='both', on_success=None):
        if self._closing or self.active or mode not in ('both', 'mcap', 'picture'):
            return False
        if self.recorder_recording:
            self._log('warning', 'Recorder is already active; its owner must stop it first.')
            return False
        try:
            self.capture.prepare_session()
        except Exception as error:
            self._log('warning', f'Recording admission rejected: {error}')
            return False
        self._autostart_pending = False
        self.session_id = uuid.uuid4().hex
        self._replay_created_session = None
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        self.session_directory = self.directory / f'{stamp}_{self.session_id[:8]}'
        self.capture.directory = self.session_directory
        self.mode = mode
        self._error = ''
        self._stop_requested = False
        self._startup_cancelled = False
        self._expected_recorder = None
        self._owned_bag_dir = ''
        self._bag_possible = False
        self._previous_sim_clock = None
        self._clock_segment = 0
        self._success_callback = on_success
        self._admitted_clock = self._clock_config()
        self._session_video_path = None
        self._previous_video_path = self.capture.video
        self.capture.picture_path = None
        self._final_payload = ''
        self._final_payload_count = 0
        self._metadata_stored = False
        self._metadata_complete = True
        self._final_payload_failed = False
        self._append_batch = None
        self._sync_failed = False
        self.records = RecordingRecords(self.session_directory, self.session_id)
        self._event('session_requested', mode=mode, **self._clock_config())
        self._set_state(RecordingState.STARTING_MCAP)
        try:
            self._request_bag('start')
        except Exception as error:
            self._fail(str(error))
        return True

    def _submit_video(self, operation):
        self._video_operation = operation
        self._video_future = self.worker.submit(getattr(self.capture, operation))

    def _start_video(self):
        self._set_state(RecordingState.STARTING_VIDEO)
        self._submit_video('picture' if self.mode == 'picture' else 'start')

    def _recording_ready(self):
        self._set_state(RecordingState.RECORDING)
        self._last_clock = time.monotonic()
        callback, self._success_callback = self._success_callback, None
        if callback is not None:
            try:
                callback()
            except Exception as error:
                self._log('warning', f'Recording completion observer failed: {error}')
        self._log('info', f'Recording active ({self.mode}); session={self.session_id}')

    def stop(self, on_success=None):
        if not self.active:
            return False
        # A cancelled start must never invoke its success observer after stop.
        self._success_callback = on_success
        if self.state in (RecordingState.STARTING_MCAP, RecordingState.STARTING_VIDEO):
            self._startup_cancelled = True
        self._stop_requested = True
        if self._video_future is not None and self._video_operation in ('start', 'picture'):
            self.capture.cancel_start()
        self._event('stop_requested')
        self._drive_cleanup()
        self._notify()
        return True

    def acquire_replay_recording(self, participant_id):
        """Join a live session, or create MCAP for the first replay participant.

        A participant retains the returned token until release. Repeated calls
        report readiness without rebinding a stale participant to a replacement
        session. User-created sessions are observed but never owned by replay.
        """
        if not isinstance(participant_id, str) or not participant_id or self._closing:
            return None, False
        held_session = self._replay_participants.get(participant_id)
        if held_session is not None and held_session != self.session_id:
            return None, False
        if not self.active:
            if held_session is not None or not self.start('mcap'):
                return None, False
            self._replay_created_session = self.session_id
        if (self.mode not in ('mcap', 'both') or self._stop_requested or self._error
                or self.state not in (RecordingState.STARTING_MCAP,
                                      RecordingState.STARTING_VIDEO, RecordingState.RECORDING)):
            return None, False
        self._replay_participants[participant_id] = self.session_id
        return self.session_id, self.state == RecordingState.RECORDING

    def release_replay_recording(self, participant_id, session_id):
        """Release only this participant's lease; stop the last replay owner."""
        if self._replay_participants.get(participant_id) != session_id or session_id is None:
            return False
        del self._replay_participants[participant_id]
        if (self.active and self.session_id == session_id and self._replay_created_session == session_id
                and not any(held == session_id for held in self._replay_participants.values())):
            self.stop()
        return True

    def _fail(self, reason):
        self._success_callback = None
        if not self._error:
            self._error = reason
            self._event('recording_failed', reason=reason)
            self._log('error', f'Recording: {reason}')
        self._stop_requested = True
        if self._video_future is not None and self._video_operation in ('start', 'picture'):
            self.capture.cancel_start()
        self._drive_cleanup()

    def _drive_cleanup(self):
        if (self._video_future is not None or self._bag_future is not None
                or self._append_future is not None):
            return
        if self.capture.process is not None:
            self._set_state(RecordingState.STOPPING_VIDEO)
            self._submit_video('stop')
        elif self._bag_possible:
            if self.records is not None and not self._final_payload and not self._final_payload_failed:
                self._collect_frames(drain_all=True)
                if self._final_payload_future is None:
                    self._final_payload_future = self.worker.submit(self._prepare_final_payload)
                    return
                if not self._final_payload_future.done():
                    return
                try:
                    self._final_payload, self._final_payload_count = self._final_payload_future.result()
                except Exception as error:
                    self._recover_final_payload(error)
                finally:
                    self._final_payload_future = None
            self._set_state(RecordingState.STOPPING_MCAP)
            try:
                self._request_bag('stop')
            except Exception as error:
                self._error = self._error or str(error)
                self._log('error', f'{error} Retry the recording stop action to confirm cleanup.')
                self._set_state(RecordingState.RECOVERY)
        else:
            self._finalize()

    def _finalize(self):
        self._set_state(RecordingState.FINALIZING)
        if self.records is not None:
            result = self.records.finalize(self._safe_manifest())
            if result['dropped_events']:
                self._log('warning', 'Recording transfer buffer overflowed; MCAP metadata reports dropped events.')
            self._log('info', f'Recording session finished: {self.session_directory}')
        self._set_state(RecordingState.IDLE)
        callback, self._success_callback = self._success_callback, None
        if callback is not None and not self._error:
            try:
                callback()
            except Exception as error:
                self._log('warning', f'Recording completion observer failed: {error}')

    def _manifest(self):
        status = 'failed' if self._error else 'completed'
        if self._startup_cancelled and (not self._error or 'cancelled' in self._error.lower()):
            status = 'cancelled'
        manifest = dict(status=status, error=self._error,
                        session_directory=str(self.session_directory),
                        mode=self.mode, bag_dir=self._owned_bag_dir,
                        recorder_id=self._expected_recorder, stop_confirmed=not self._bag_possible,
                        alignment='acquisition timestamps and observed ROS clock correspondence; rendering latency unmeasured',
                        **self._admitted_clock)
        if self.mode == 'both':
            manifest['video_path'] = str(self._session_video_path) if self._session_video_path else None
            manifest['video_timing'] = self.capture.timing_metadata() if self._session_video_path else None
        elif self.mode == 'picture':
            manifest['picture_path'] = str(self.capture.picture_path) if self.capture.picture_path else None
        return manifest

    def _note_metadata_failure(self, error):
        reason = f'Final recording metadata preparation failed: {error}'
        if reason not in self._error:
            self._error = f'{self._error}; {reason}' if self._error else reason
        self._metadata_complete = False
        self._success_callback = None
        self._log('error', reason)

    def _minimal_manifest(self):
        """Primitive-only outcome independent of capture metadata observers."""
        return dict(status='failed', error=self._error, mode=self.mode,
                    session_directory=str(self.session_directory), bag_dir=self._owned_bag_dir,
                    recorder_id=self._expected_recorder, stop_confirmed=not self._bag_possible,
                    video_path=str(self._session_video_path) if self._session_video_path else None,
                    metadata_complete=False, stored_in_mcap=self._metadata_stored)

    def _safe_manifest(self):
        try:
            manifest = self._manifest()
        except Exception as error:
            self._note_metadata_failure(error)
            return self._minimal_manifest()
        manifest.update(metadata_complete=self._metadata_complete, stored_in_mcap=self._metadata_stored)
        return manifest

    def _recover_final_payload(self, error):
        """Metadata loss must not suppress owner-checked recorder shutdown."""
        self._final_payload_failed = True
        self._note_metadata_failure(error)
        self._final_payload, self._final_payload_count = '', 0
        try:
            metadata = self._minimal_manifest()
            metadata.pop('stop_confirmed', None)
            metadata.pop('stored_in_mcap', None)
            metadata['mcap_finalization'] = 'close requested after this record'
            record = dict(event='session_metadata', session_id=self.session_id, **metadata)
            batch = dict(schema='simlab.recording_batch.v1', session_id=self.session_id,
                         batch_id=uuid.uuid4().hex, records=[record])
            self._final_payload = json.dumps(batch, allow_nan=False, separators=(',', ':'))
            self._final_payload_count = 1
        except Exception as fallback_error:
            # Even if allocation/encoding fails again, an empty payload still
            # permits token-checked close. Never claim metadata was persisted.
            self._log('error', f'Could not encode failure metadata; closing MCAP without it: {fallback_error}')

    def _prepare_final_payload(self):
        # Return observer/encoding failures through the worker Future. Normal
        # worker execution must not mutate the coordinator's failure state.
        metadata = self._manifest()
        metadata.pop('stop_confirmed', None)
        metadata.pop('stored_in_mcap', None)
        metadata['mcap_finalization'] = 'close requested after this record'
        payload, count = self.records.final_batch(metadata)
        if self._append_batch is not None:
            batch = json.loads(payload)
            batch['prior_batches'] = [self._append_batch]
            payload = json.dumps(batch, allow_nan=False, separators=(',', ':'))
        return payload, count

    def _consume_bag(self):
        future = self._bag_future
        if future is None or (not future.done() and time.monotonic() < self._bag_deadline):
            return
        operation, self._bag_future = self._bag_operation, None
        try:
            if not future.done():
                future.cancel()  # Local cancellation only; cleanup still sends owner-checked stop.
                raise RuntimeError(f'MCAP {operation} acknowledgement timed out.')
            response = future.result()
            if not response.success:
                # A foreign owner is authoritative evidence our bag is absent.
                if response.session_id != self.session_id:
                    self._bag_possible = False
                raise RuntimeError(response.message)
            if operation == 'start':
                if not response.recording or response.session_id != self.session_id:
                    raise RuntimeError('Recorder did not acknowledge requested session ownership.')
                self._expected_recorder = response.recorder_id
                self._owned_bag_dir = response.bag_dir
                if Path(response.bag_dir) != self.session_directory/'mcap':
                    raise RuntimeError('Recorder did not use the requested session directory.')
                self.observe_status({key: getattr(response, key) for key in (
                    'recording', 'session_id', 'bag_dir', 'recorder_id', 'clock_type', 'use_sim_time',
                    'ros_time_ns', 'wall_time_ns', 'monotonic_time_ns')})
                self._event('mcap_started', bag_dir=response.bag_dir, recorder_id=response.recorder_id)
                if not self._stop_requested:
                    if self.mode in ('both', 'picture'):
                        self._start_video()
                    else:
                        self._recording_ready()
            else:
                if response.recording and response.session_id == self.session_id:
                    raise RuntimeError('Recorder is still recording the owned session.')
                self._bag_possible = False
                self._metadata_stored = bool(self._final_payload)
                if self.records is not None:
                    self.records.acknowledged(self._final_payload_count)
                self.observe_status({key: getattr(response, key) for key in (
                    'recording', 'session_id', 'bag_dir', 'recorder_id', 'clock_type', 'use_sim_time',
                    'ros_time_ns', 'wall_time_ns', 'monotonic_time_ns')})
                self._event('mcap_stopped', bag_dir=response.bag_dir)
        except Exception as error:
            if operation == 'stop':
                self._error = self._error or str(error)
                self._log('error', f'MCAP stop not confirmed: {error}')
                if self._bag_possible:
                    self._set_state(RecordingState.RECOVERY)
                    return
            self._fail(str(error))

    def _consume_video(self):
        future = self._video_future
        if future is None or not future.done():
            return
        operation, self._video_future = self._video_operation, None
        try:
            message = future.result()
            if message:
                self._log('info', message)
            if operation == 'start':
                self._session_video_path = self.capture.video
                self._event('video_started', video_path=str(self.capture.video), **self.capture.timing_metadata())
                if not self._stop_requested:
                    self._recording_ready()
            elif operation in ('stop', 'picture'):
                self._event('video_stopped' if operation == 'stop' else 'picture_saved')
                self._stop_requested = True
            elif operation == 'poll' and message is not None:
                self._fail('Video encoder ended before Stop was requested.')
        except Exception as error:
            if operation == 'start' and self.capture.video != self._previous_video_path:
                self._session_video_path = self.capture.video
            self._fail(str(error))

    def _collect_frames(self, drain_all=False):
        if self.records is None or self.mode != 'both' or (self._sync_failed and not drain_all):
            return
        # A final drain happens after the timestamp-reader thread has finished.
        for _ in range(32 if drain_all else 1):
            frames = self.capture.drain_frame_timestamps(128)
            if not frames:
                break
            self._event('video_frames', frames=frames)

    def _flush_sync_records(self):
        if self.records is None or self._sync_failed:
            return
        if self._append_future is not None:
            future = self._append_future
            if not future.done() and time.monotonic() < self._append_deadline:
                return
            self._append_future = None
            try:
                if not future.done():
                    future.cancel()
                    raise RuntimeError('MCAP synchronization write acknowledgement timed out.')
                response = future.result()
                if not response.success:
                    raise RuntimeError(response.message)
                self.records.acknowledged(self._append_count)
                self._append_batch = None
            except Exception as error:
                self._sync_failed = True
                self._fail(f'MCAP synchronization write failed: {error}')
                return
        if (not self._bag_possible or self._expected_recorder is None or self._bag_future is not None
                or self._stop_requested or self.state == RecordingState.IDLE):
            return
        batch = self.records.batch()
        if not batch['records']:
            return
        self._append_count = len(batch['records'])
        self._append_batch = batch
        try:
            request = RecordingSession.Request(command='append', session_id=self.session_id,
                record_json=json.dumps(batch, allow_nan=False, separators=(',', ':')))
            self._append_future = self.client.call_async(request)
            self._append_deadline = time.monotonic()+5
        except Exception as error:
            self._sync_failed = True
            self._fail(f'MCAP synchronization transport failed: {error}')

    def update(self):
        if self._closed:
            return
        if self._autostart_pending and not self.active and not self._closing and self.client.service_is_ready():
            self._autostart_pending = False
            self.start('mcap')
        self._consume_bag()
        self._consume_video()
        self._collect_frames()
        self._flush_sync_records()
        if self.active and self._clock_config() != self._admitted_clock and not self._stop_requested:
            self._fail('Controller clock configuration changed during recording.')
        if self.state == RecordingState.RECORDING and not self._stop_requested:
            if self._bag_possible and time.monotonic()-self._last_status > 3.5:
                self._fail('Recorder heartbeat was lost; stopping video and confirming bag cleanup.')
            elif time.monotonic()-self._last_clock >= 1:
                self._last_clock = time.monotonic()
                self._event('clock_sample', **self._clock_config())
            if self.mode == 'both' and self._video_future is None:
                self._submit_video('poll')  # Process reaping and file access stay off the ROS executor.
        if self._stop_requested and self.state not in (RecordingState.IDLE, RecordingState.RECOVERY):
            self._drive_cleanup()

    def prepare_shutdown(self, executor=None, timeout=25.):
        """Drain live ROS acknowledgements, then leave a noncancellable finalizer.

        The caller's wait is bounded. If its context is already invalid or its
        budget expires, the same serialized worker still owns encoder cleanup
        and a fresh-context, owner-checked MCAP stop. Unknown remote outcomes
        are persisted as unconfirmed, never reported as successful cleanup.
        """
        if self._closed:
            return
        self._closing = True
        if self.active:
            if self.node.context.ok():
                self.stop()
            else:
                self._stop_requested = True
                self.capture.cancel_start()
        deadline = time.monotonic()+timeout
        while self.active and time.monotonic() < deadline:
            try:
                if not self.node.context.ok():
                    break
                self.update()
                if executor is not None:
                    executor.spin_once(timeout_sec=.05)
                else:
                    import rclpy
                    rclpy.spin_once(self.node, timeout_sec=.05)
            except Exception:
                break
        self._closed = True
        self.timer.cancel()
        if self.active:
            self.capture.cancel_start()
            # Do not cancel queued cleanup when the synchronous wait expires.
            # This runs after any outstanding start/poll/stop on the same owner.
            self._shutdown_future = self.worker.submit(self._shutdown_worker_cleanup)
        self.worker.shutdown(wait=False, cancel_futures=False)

    def _shutdown_worker_cleanup(self):
        if self._final_payload_future is not None and self._final_payload_future.done():
            try:
                self._final_payload, self._final_payload_count = self._final_payload_future.result()
            except Exception as error:
                self._recover_final_payload(error)
            self._final_payload_future = None
        # A queued stop may already have released the process and then failed.
        # Preserve that outcome before process=None could look like success.
        if self._video_future is not None and self._video_future.done():
            try:
                self._video_future.result()
            except Exception as error:
                self._error = self._error or f'Video shutdown operation failed: {error}'
            self._video_future = None
        try:
            if self.capture.process is not None:
                self.capture.stop()
        except Exception as error:
            self._error = self._error or f'Video shutdown failed: {error}'
        if self.mode == 'both' and self.capture.video != self._previous_video_path:
            self._session_video_path = self.capture.video
        self._collect_frames(drain_all=True)
        if self.records is not None and not self._final_payload and not self._final_payload_failed:
            try:
                self._final_payload, self._final_payload_count = self._prepare_final_payload()
            except Exception as error:
                self._recover_final_payload(error)
        if self._bag_possible:
            self._fallback_stop(2.)
        if self._bag_possible:
            self._error = self._error or 'MCAP shutdown stop could not be confirmed.'
        self._event('controller_shutdown', stop_confirmed=not self._bag_possible)
        if self.records is not None:
            self.records.finalize(self._safe_manifest())

    def _fallback_stop(self, timeout):
        """Fresh context permits owned cleanup after the controller context dies."""
        if timeout <= 0:
            return
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.signals import SignalHandlerOptions
        context = Context()
        cleanup = None
        executor = None
        try:
            rclpy.init(context=context, signal_handler_options=SignalHandlerOptions.NO)
            cleanup = rclpy.create_node('recording_cleanup_'+uuid.uuid4().hex[:8], context=context)
            executor = SingleThreadedExecutor(context=context)
            executor.add_node(cleanup)
            client = cleanup.create_client(RecordingSession, '/bag_recorder_node/session')
            deadline = time.monotonic()+timeout
            if client.wait_for_service(timeout_sec=min(.5, timeout)):
                future = client.call_async(RecordingSession.Request(command='stop', session_id=self.session_id,
                                                                     record_json=self._final_payload))
                executor.spin_until_future_complete(future, timeout_sec=max(0., deadline-time.monotonic()))
                if future.done() and future.result().success:
                    self._bag_possible = False
                    self._metadata_stored = bool(self._final_payload)
        except Exception as error:
            self._log('warning', f'Recording shutdown cleanup unavailable: {error}')
        finally:
            if executor is not None:
                executor.shutdown()
            if cleanup is not None:
                cleanup.destroy_node()
            rclpy.try_shutdown(context=context)

    def close(self):
        self.prepare_shutdown()
