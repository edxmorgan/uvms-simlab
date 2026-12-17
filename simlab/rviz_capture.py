"""Capture the local RViz X11 window without blocking ROS control callbacks."""

from collections import deque
from contextlib import contextmanager
from datetime import datetime
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time


class RVizCapture:
    def __init__(self, directory):
        self.directory = Path(directory).expanduser()
        self.process = None
        self.video = None
        self.picture_path = None
        self.first_frame_wall_time_ns = None
        self.source_frame_count = 0
        self._frame_records = deque(maxlen=4096)
        self._frame_lock = threading.Lock()
        self.dropped_frame_timestamps = 0
        self._cancel_start = threading.Event()
        self._first_frame = threading.Event()
        self._stderr_done = threading.Event()
        self._stderr_thread = None
        self._stderr_tail = deque(maxlen=64)
        self._reader_error = None
        self._command_deadline = None
        self._operation_lock = threading.Lock()

    @contextmanager
    def _operation(self):
        if not self._operation_lock.acquire(blocking=False):
            raise RuntimeError('Previous RViz capture operation is still finishing.')
        try:
            yield
        finally:
            self._operation_lock.release()

    def prepare_session(self):
        """Admit a fresh capture generation before the coordinator creates it.

        This performs no I/O and never waits for the capture worker. A queued
        operation must already be excluded by the coordinator's idle guard;
        running operations and live timestamp readers are rejected here. Thus
        an old reader cannot refill the queue after the admission reset.
        """
        with self._operation():
            if self.process is not None:
                raise RuntimeError('Previous RViz encoder must be finalized before a new session.')
            if self._stderr_thread is not None and self._stderr_thread.is_alive():
                raise RuntimeError('Previous RViz timestamp reader is still finishing.')
            with self._frame_lock:
                self._frame_records.clear()
                self.dropped_frame_timestamps = 0
                self.source_frame_count = 0
                self.first_frame_wall_time_ns = None
            self.video = None
            self.picture_path = None
            self._stderr_thread = None
            self._stderr_tail.clear()
            self._reader_error = None
            self._first_frame.clear()
            self._stderr_done.clear()
            self._cancel_start.clear()

    def cancel_start(self):
        """Cancel a queued or running startup without touching completed video."""
        self._cancel_start.set()

    def _check_cancelled(self):
        if self._cancel_start.is_set():
            raise RuntimeError('RViz video startup cancelled.')

    def _wait(self, seconds):
        if self._cancel_start.wait(seconds):
            self._check_cancelled()

    def _run(self, args):
        """Bound subprocess discovery and allow cancellation during X queries."""
        self._check_cancelled()
        deadline = min(time.monotonic()+10, self._command_deadline or float('inf'))
        process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            while True:
                self._check_cancelled()
                remaining = deadline-time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(args, 10)
                try:
                    stdout, stderr = process.communicate(timeout=min(.1, remaining))
                    if process.returncode:
                        raise subprocess.CalledProcessError(process.returncode, args, stdout, stderr)
                    return stdout
                except subprocess.TimeoutExpired:
                    if time.monotonic() >= deadline:
                        raise
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate(timeout=2)

    def _input(self):
        self._command_deadline = time.monotonic()+5
        try:
            return self._discover_input()
        finally:
            self._command_deadline = None

    def _discover_input(self):
        for name in ('ffmpeg', 'xdotool', 'xwininfo', 'xprop'):
            if shutil.which(name) is None:
                raise RuntimeError('RViz capture requires ffmpeg, xdotool and x11-utils.')
        display = os.environ.get('DISPLAY')
        if not display:
            raise RuntimeError('RViz capture requires a local X11 DISPLAY (or XWayland RViz).')
        # WM_STATE identifies managed application windows. Qt helper windows
        # share RViz's class, and application titles can change with the view.
        windows = []
        for attempt in range(5):
            self._check_cancelled()
            try:
                candidates = self._run(['xdotool', 'search', '--onlyvisible', '--class', '^rviz2$']).split()
            except subprocess.CalledProcessError:
                candidates = []
            for wid in candidates:
                self._check_cancelled()
                try:
                    properties = self._run(['xprop', '-id', wid, 'WM_STATE', 'WM_TRANSIENT_FOR'])
                    if ('WM_STATE(WM_STATE)' in properties
                            and not re.search(r'WM_TRANSIENT_FOR\([^)]*\)', properties)):
                        windows.append(wid)
                except subprocess.CalledProcessError:
                    continue  # A popup can disappear during discovery.
            if windows:
                break
            if attempt < 4:
                self._wait(0.25)
        if not windows:
            raise RuntimeError(f'No visible RViz application window found on DISPLAY {display}. '
                               f'Candidate window IDs: {", ".join(candidates) or "none"}. '
                               'Restore RViz on this desktop and try again.')
        if len(windows) > 1:
            raise RuntimeError(f'Found {len(windows)} visible RViz application windows on DISPLAY '
                               f'{display}. Minimize the other RViz windows and try again.')
        info = self._run(['xwininfo', '-id', windows[0]])
        width = int(re.search(r'Width:\s+(\d+)', info).group(1))
        height = int(re.search(r'Height:\s+(\d+)', info).group(1))
        self.directory.mkdir(parents=True, exist_ok=True)
        return ['-f', 'x11grab', '-framerate', '30', '-draw_mouse', '0',
                '-window_id', windows[0], '-video_size', f'{width}x{height}', '-i', display]

    def _path(self, suffix):
        return self.directory / (datetime.now().strftime('rviz_%Y%m%d_%H%M%S_%f') + suffix)

    def picture(self):
        with self._operation():
            return self._picture()

    def _picture(self):
        try:
            self._wait(1)  # Close the menu before querying desktop window visibility.
            source = self._input()
            path = self._path('.png')
            self.picture_path = path
            self._run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin',
                       *source, '-frames:v', '1', '-update', '1', str(path)])
        finally:
            self._cancel_start.clear()
        return f'RViz picture saved: {path}'

    def start(self):
        with self._operation():
            return self._start()

    def _start(self):
        if self.process is not None:
            return 'RViz recording is already active; stop it before starting another.'
        if self._stderr_thread is not None and self._stderr_thread.is_alive():
            raise RuntimeError('Previous video timestamp writer is still finishing.')
        try:
            self._wait(1)
            source = self._input()
            self._check_cancelled()
            self.directory.mkdir(parents=True, exist_ok=True)
            self.video = self._path('.mp4')
            self.first_frame_wall_time_ns = None
            self.source_frame_count = 0
            with self._frame_lock:
                self._frame_records.clear()
                self.dropped_frame_timestamps = 0
            self._stderr_tail.clear()
            self._reader_error = None
            self._first_frame.clear()
            self._stderr_done.clear()
            self.process = subprocess.Popen(
                ['ffmpeg', '-hide_banner', '-nostats', '-loglevel', 'info', '-copyts', *source,
                 '-vf', 'showinfo=checksum=0,setpts=PTS-STARTPTS,pad=ceil(iw/2)*2:ceil(ih/2)*2', '-c:v', 'libx264',
                 '-preset', 'ultrafast', '-crf', '16', '-threads', '2', '-pix_fmt', 'yuv420p',
                 '-fps_mode', 'passthrough', '-enc_time_base', '1:1000000',
                 '-video_track_timescale', '1000000',
                 '-movflags', '+faststart', str(self.video)],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            self._stderr_thread = threading.Thread(target=self._read_stderr,
                args=(self.process.stderr,), name='rviz-capture-timestamps', daemon=True)
            self._stderr_thread.start()
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                self._check_cancelled()
                if self._first_frame.wait(.05):
                    break
                if self._stderr_done.is_set() or self.process.poll() is not None:
                    raise RuntimeError(f'Video encoder exited during startup: {self._detail()}')
            self._check_cancelled()
            if self._reader_error is not None:
                raise RuntimeError(self._reader_error)
            if self.first_frame_wall_time_ns is None:
                raise RuntimeError('Video encoder did not produce a first frame within 5 seconds.')
        except Exception:
            if self.process is not None:
                try:
                    self._finish_encoder(2, .5, .5)
                    self._result()
                except Exception:
                    self._release()
                    pass  # Preserve the startup/cancellation cause.
            raise
        finally:
            self._cancel_start.clear()
        return f'RViz recording started: {self.video}. Keep RViz visible and do not resize it.'

    def _read_stderr(self, stream):
        """Bound diagnostics and transfer acquisition timestamps to the MCAP owner."""
        base = None
        try:
            while True:
                raw = stream.readline(8192)
                if not raw:
                    break
                line = raw.decode(errors='replace')
                self._stderr_tail.append(line[-4096:])
                match = re.search(r'config in time_base:\s*(\d+)/(\d+)', line)
                if match:
                    base = (int(match[1]), int(match[2]))
                frame = re.search(r'n:\s*(\d+)\s+pts:\s*(-?\d+)', line)
                if frame and base:
                    number, pts = int(frame[1]), int(frame[2])
                    wall_ns = pts*base[0]*1_000_000_000//base[1]
                    with self._frame_lock:
                        if len(self._frame_records) == self._frame_records.maxlen:
                            self.dropped_frame_timestamps += 1
                        self._frame_records.append(dict(frame=number, pts=pts,
                            time_base=[base[0], base[1]], wall_time_ns=wall_ns))
                    self.source_frame_count = number+1
                    if number == 0:
                        self.first_frame_wall_time_ns = wall_ns
                        self._first_frame.set()
        except (OSError, ValueError) as error:
            self._reader_error = f'Video timestamp collection failed: {error}'
        finally:
            stream.close()
            self._stderr_done.set()

    def timing_metadata(self):
        return dict(clock_domain='host_system_wall_time',
                    timestamp_semantics='X11 input packet timestamp before image acquisition; not ROS data age',
                    output_timestamp_mode='passthrough; PTS shifted by the first input PTS',
                    output_time_base=[1, 1_000_000],
                    first_frame_wall_time_ns=self.first_frame_wall_time_ns,
                    source_frame_count=self.source_frame_count,
                    frame_timestamps_storage='MCAP /recording/video_sync video_frames records',
                    dropped_frame_timestamps=self.dropped_frame_timestamps,
                    timing_error=self._reader_error)

    def drain_frame_timestamps(self, limit=128):
        """Transfer a bounded batch to the recorder without any filesystem I/O."""
        with self._frame_lock:
            return [self._frame_records.popleft() for _ in range(min(limit, len(self._frame_records)))]

    def _detail(self):
        return ''.join(tuple(self._stderr_tail))[-1500:].strip()

    def _release(self):
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=1)
            if self._stderr_thread.is_alive():
                self._reader_error = 'Video timestamp reader did not finish within 1 second.'
            else:
                self._stderr_thread = None
        if self.process is not None and self.process.stdin is not None:
            self.process.stdin.close()
        if (self.process is not None and self.process.stderr is not None
                and self._stderr_thread is None):
            self.process.stderr.close()
        self.process = None

    def _result(self):
        code = self.process.returncode
        path = self.video
        self._release()
        detail = self._reader_error or self._detail()
        if code != 0 or self._reader_error or not path.exists() or path.stat().st_size == 0:
            raise RuntimeError(f'RViz capture failed: {detail or "no video frames saved"}')
        return f'RViz video saved: {path}'

    def poll(self):
        with self._operation():
            return self._poll()

    def _poll(self):
        if self.process is not None and self.process.poll() is not None:
            return self._result()
        return None

    def stop(self):
        with self._operation():
            return self._stop()

    def _stop(self):
        if self.process is None:
            return 'No RViz video recording is active.'
        try:
            self._finish_encoder(15, 3, 3)
            return self._result()
        finally:
            if self.process is not None:
                self._release()

    def _finish_encoder(self, wait_timeout, terminate_timeout, kill_timeout):
        if self.process.poll() is not None:
            return
        try:
            self.process.stdin.write(b'q\n')
            self.process.stdin.flush()
        except BrokenPipeError:
            pass
        try:
            self.process.wait(timeout=wait_timeout)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=terminate_timeout)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=kill_timeout)
            raise RuntimeError(f'Encoder did not finalize normally; check {self.video}')


class RecordingMenu:
    """Thin view of the backend recording owner; no recorder clients or workers."""
    def __init__(self, node, menu, server, parent, backend):
        self.node, self.menu, self.server = node, menu, server
        self.coordinator = backend.recording
        self.picture_handle = menu.insert('Save Picture (PNG)', parent=parent,
                                          callback=lambda _: self.coordinator.start('picture'))
        self.both_start = menu.insert('Start Video + MCAP', parent=parent,
                                      callback=lambda _: self.coordinator.start('both'))
        self.both_stop = menu.insert('Stop and Save Both', parent=parent,
                                     callback=lambda _: self.coordinator.stop())
        self.cancel_handle = menu.insert('Cancel Recording Startup', parent=parent,
                                         callback=lambda _: self.coordinator.stop())
        self.saving_handle = menu.insert('Saving Recording…', parent=parent, callback=lambda _: None)
        self._view = None
        self.update()

    def update(self):
        state, mode = self.coordinator.state.value, self.coordinator.mode
        view = (state, mode)
        if view == self._view:
            return
        self._view = view
        idle = state == 'idle'
        active = state in ('recording', 'cleanup_required')
        starting = state in ('starting_mcap', 'starting_video')
        for handle, visible in ((self.picture_handle, idle), (self.both_start, idle),
                                (self.both_stop, active and mode == 'both'),
                                (self.cancel_handle, starting),
                                (self.saving_handle, state in ('stopping_video', 'stopping_mcap', 'finalizing'))):
            self.menu.setVisible(handle, visible)
        self.menu.reApply(self.server)
        self.server.applyChanges()

