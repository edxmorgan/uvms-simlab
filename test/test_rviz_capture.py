"""Capture lifecycle tests; no display or ROS graph required."""
from unittest.mock import Mock
import io
import json
import shutil
import subprocess

import pytest

from simlab.rviz_capture import RVizCapture


def test_admission_reset_discards_previous_capture_timestamps_and_artifacts(tmp_path):
    capture = RVizCapture(tmp_path)
    capture.video = tmp_path/'old.mp4'
    capture.picture_path = tmp_path/'old.png'
    capture.first_frame_wall_time_ns = 123
    capture.source_frame_count = 1000
    capture.dropped_frame_timestamps = 5
    capture._frame_records.append(dict(frame=100, pts=123, wall_time_ns=123000))
    capture._stderr_tail.append('old diagnostic')
    capture._reader_error = 'old failure'
    capture.cancel_start()
    capture.prepare_session()
    assert capture.drain_frame_timestamps() == []
    assert capture.first_frame_wall_time_ns is None
    assert capture.source_frame_count == capture.dropped_frame_timestamps == 0
    assert capture.video is capture.picture_path is None
    assert capture._detail() == ''
    assert capture._reader_error is None
    assert not capture._cancel_start.is_set()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('resource', ['encoder', 'reader', 'operation'])
def test_admission_reset_rejects_live_previous_capture_without_losing_frames(tmp_path, resource):
    capture = RVizCapture(tmp_path)
    frame = dict(frame=100, pts=123, wall_time_ns=123000)
    capture._frame_records.append(frame)
    if resource == 'encoder':
        capture.process = Mock()
    elif resource == 'reader':
        capture._stderr_thread = Mock()
        capture._stderr_thread.is_alive.return_value = True
    else:
        capture._operation_lock.acquire()
    try:
        with pytest.raises(RuntimeError, match='Previous RViz'):
            capture.prepare_session()
    finally:
        if resource == 'operation':
            capture._operation_lock.release()
    assert capture.drain_frame_timestamps() == [frame]
    assert list(tmp_path.iterdir()) == []


def test_window_discovery_excludes_helpers(monkeypatch, tmp_path):
    capture = RVizCapture(tmp_path)
    monkeypatch.setenv('DISPLAY', ':7')
    monkeypatch.setattr('simlab.rviz_capture.shutil.which', lambda _: '/usr/bin/tool')
    def run(args):
        if args[1] == 'search':
            return '123\n456\n'
        if args[0] == 'xprop':
            return ('WM_STATE(WM_STATE): window state: Normal\nWM_TRANSIENT_FOR: not found.'
                    if args[2] == '123' else 'WM_STATE: not found.')
        return 'Width: 101\nHeight: 99\n'
    capture._run = run
    args = capture._input()
    assert args[args.index('-window_id') + 1] == '123'
    assert args[args.index('-video_size') + 1] == '101x99'
    assert args[-1] == ':7'


@pytest.mark.parametrize('count, message', [(0, 'No visible RViz'), (2, 'Found 2 visible RViz')])
def test_window_discovery_reports_missing_and_ambiguous_windows(monkeypatch, tmp_path, count, message):
    monkeypatch.setattr(RVizCapture, '_wait', lambda *_: None)
    monkeypatch.setenv('DISPLAY', ':7')
    monkeypatch.setattr('simlab.rviz_capture.shutil.which', lambda _: '/usr/bin/tool')
    capture = RVizCapture(tmp_path)
    capture._run = lambda args: ('123\n456\n' if count else '') if args[1] == 'search' else 'WM_STATE(WM_STATE):'
    with pytest.raises(RuntimeError, match=message):
        capture._input()


def test_discovery_retries_temporary_visibility_loss(monkeypatch, tmp_path):
    monkeypatch.setenv('DISPLAY', ':7')
    monkeypatch.setattr('simlab.rviz_capture.shutil.which', lambda _: '/usr/bin/tool')
    monkeypatch.setattr(RVizCapture, '_wait', lambda *_: None)
    capture = RVizCapture(tmp_path)
    searches = iter(['', '123'])
    def run(args):
        if args[1] == 'search':
            return next(searches)
        if args[0] == 'xprop':
            return 'WM_STATE(WM_STATE):'
        return 'Width: 101\nHeight: 99\n'
    capture._run = run
    assert '123' in capture._input()


def test_picture_waits_for_menu_before_window_detection(monkeypatch, tmp_path):
    events = []
    monkeypatch.setattr(RVizCapture, '_wait', lambda *_: events.append('wait'))
    capture = RVizCapture(tmp_path)
    capture._input = lambda: events.append('discover') or []
    capture._run = lambda _: events.append('capture')
    capture.picture()
    assert events == ['wait', 'discover', 'capture']


def test_missing_display_is_actionable(monkeypatch, tmp_path):
    monkeypatch.setattr('simlab.rviz_capture.shutil.which', lambda _: '/usr/bin/tool')
    monkeypatch.delenv('DISPLAY', raising=False)
    with pytest.raises(RuntimeError, match='DISPLAY'):
        RVizCapture(tmp_path)._input()


def test_stop_finalizes_and_releases_encoder(tmp_path):
    capture = RVizCapture(tmp_path)
    capture.video = tmp_path / 'video.mp4'
    capture.video.write_bytes(b'video')
    process = Mock(returncode=0)
    process.poll.return_value = None
    capture.process = process
    assert 'saved' in capture.stop()
    process.stdin.write.assert_called_once_with(b'q\n')
    process.wait.assert_called_once_with(timeout=15)
    assert capture.process is None
    assert not (tmp_path / 'video.log').exists()


def test_encoder_failure_reported_and_can_restart(tmp_path):
    capture = RVizCapture(tmp_path)
    capture.video = tmp_path / 'video.mp4'
    capture._stderr_tail.append('Window closed')
    capture.process = Mock(returncode=1)
    capture.process.poll.return_value = 1
    with pytest.raises(RuntimeError, match='Window closed'):
        capture.poll()
    assert capture.process is None
    assert list(tmp_path.iterdir()) == []


def test_duplicate_start_does_not_spawn(tmp_path):
    capture = RVizCapture(tmp_path)
    capture.process = Mock()
    capture._input = Mock(side_effect=AssertionError('should not discover again'))
    assert 'already active' in capture.start()


def test_stuck_encoder_is_killed_and_reaped(tmp_path):
    capture = RVizCapture(tmp_path)
    capture.video = tmp_path / 'video.mp4'
    process = Mock()
    process.poll.return_value = None
    process.wait.side_effect = [subprocess.TimeoutExpired('ffmpeg', 15),
                                subprocess.TimeoutExpired('ffmpeg', 3), 0]
    capture.process = process
    with pytest.raises(RuntimeError, match='did not finalize'):
        capture.stop()
    process.terminate.assert_called_once()
    process.kill.assert_called_once()
    assert process.wait.call_count == 3
    assert capture.process is None


def test_queued_start_cancellation_prevents_discovery_and_spawn(tmp_path):
    capture = RVizCapture(tmp_path)
    capture._input = Mock(side_effect=AssertionError('cancelled job reached discovery'))
    capture.cancel_start()
    with pytest.raises(RuntimeError, match='cancelled'):
        capture.start()
    capture._input.assert_not_called()
    assert capture.process is None
    assert not capture._cancel_start.is_set()  # A subsequent start is permitted.


def test_cancelled_picture_does_not_poison_next_capture(tmp_path, monkeypatch):
    capture = RVizCapture(tmp_path)
    capture.cancel_start()
    with pytest.raises(RuntimeError, match='cancelled'):
        capture.picture()
    assert not capture._cancel_start.is_set()
    monkeypatch.setattr(capture, '_wait', lambda _: capture._check_cancelled())
    capture._input = lambda: []
    capture._run = Mock()
    assert 'picture saved' in capture.picture()
    capture._run.assert_called_once()


def test_timestamp_reader_keeps_bounded_tail_and_exact_integer_frame_map(tmp_path):
    capture = RVizCapture(tmp_path)
    pts = 1796183005123456
    lines = '[Parsed_showinfo] config in time_base: 1/1000000, frame_rate: 30/1\n'
    lines += f'[Parsed_showinfo] n: 0 pts: {pts} pts_time:1.79618e+09\n'
    lines += ''.join(f'irrelevant diagnostic {i}\n' for i in range(1000))
    lines += f'[Parsed_showinfo] n: 1 pts: {pts+35000} pts_time:1.79618e+09\n'
    capture._read_stderr(io.BytesIO(lines.encode()))
    assert capture.first_frame_wall_time_ns == pts*1000
    assert capture.source_frame_count == 2
    assert len(capture._stderr_tail) == 64
    assert capture._stderr_done.is_set()
    first = capture.drain_frame_timestamps(limit=1)
    remaining = capture.drain_frame_timestamps()
    assert first == [dict(frame=0, pts=pts, time_base=[1, 1_000_000], wall_time_ns=pts*1000)]
    assert remaining == [dict(frame=1, pts=pts+35000, time_base=[1, 1_000_000],
                              wall_time_ns=(pts+35000)*1000)]
    assert remaining[0]['wall_time_ns']-first[0]['wall_time_ns'] == 35_000_000
    assert capture.drain_frame_timestamps() == []
    assert capture.dropped_frame_timestamps == 0
    assert list(tmp_path.iterdir()) == []


def test_frame_timestamp_queue_reports_overflow_and_drains_bounded_batches(tmp_path):
    capture = RVizCapture(tmp_path)
    count = 5000
    lines = 'config in time_base: 1/1000000\n'
    lines += ''.join(f'n: {n} pts: {1796183005000000+n*33333}\n' for n in range(count))
    capture._read_stderr(io.BytesIO(lines.encode()))
    assert capture.source_frame_count == count
    assert capture.dropped_frame_timestamps == count-4096
    first = capture.drain_frame_timestamps()
    assert len(first) == 128
    assert first[0]['frame'] == count-4096
    remainder = capture.drain_frame_timestamps(limit=count)
    assert len(first)+len(remainder) == 4096
    assert remainder[-1]['frame'] == count-1
    assert capture.drain_frame_timestamps() == []
    assert capture.timing_metadata()['dropped_frame_timestamps'] == count-4096
    assert list(tmp_path.iterdir()) == []


def test_startup_cancellation_preserves_an_already_finalized_video(tmp_path, monkeypatch):
    capture = RVizCapture(tmp_path)
    monkeypatch.setattr(capture, '_wait', lambda _: None)
    capture._input = lambda: []
    process = Mock(returncode=0)
    process.poll.return_value = 0
    process.stderr = io.BytesIO(b'config in time_base: 1/1000000\nn: 0 pts: 123456\n')
    def spawn(args, **kwargs):
        from pathlib import Path
        Path(args[-1]).write_bytes(b'finalized video')
        return process
    monkeypatch.setattr('simlab.rviz_capture.subprocess.Popen', spawn)
    wait = capture._first_frame.wait
    def cancel_before_readiness_returns(timeout=None):
        ready = wait(timeout)
        if ready:
            capture.cancel_start()
        return ready
    monkeypatch.setattr(capture._first_frame, 'wait', cancel_before_readiness_returns)
    with pytest.raises(RuntimeError, match='cancelled'):
        capture.start()
    assert capture.video.read_bytes() == b'finalized video'
    assert capture.process is None
    process.kill.assert_not_called()
    process.terminate.assert_not_called()


@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'), reason='FFmpeg required')
def test_encoder_preserves_frame_correspondence_without_data_sidecars(tmp_path, monkeypatch):
    capture = RVizCapture(tmp_path)
    monkeypatch.setattr(capture, '_wait', lambda _: None)
    capture._input = lambda: ['-f', 'lavfi', '-i', 'testsrc=size=64x48:rate=30:duration=0.1']
    assert 'started' in capture.start()
    assert 'saved' in capture.stop()
    assert capture.process is None
    assert capture.first_frame_wall_time_ns == 0
    assert capture.source_frame_count == 3
    frames = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v',
        '-show_entries', 'frame=pts_time', '-of', 'json', str(capture.video)],
        check=True, capture_output=True, text=True).stdout)['frames']
    times = [float(frame['pts_time']) for frame in frames]
    assert times == pytest.approx([0, 1/30, 2/30], abs=1e-6)
    records = capture.drain_frame_timestamps()
    assert len(records) == len(frames)
    origin = records[0]['pts']*records[0]['time_base'][0]/records[0]['time_base'][1]
    source_times = [row['pts']*row['time_base'][0]/row['time_base'][1]-origin for row in records]
    assert times == pytest.approx(source_times, abs=1e-6)
    assert capture.drain_frame_timestamps() == []
    assert capture.dropped_frame_timestamps == 0
    assert set(tmp_path.iterdir()) == {capture.video}


@pytest.mark.skipif(not shutil.which('ffmpeg'), reason='FFmpeg required')
def test_picture_creates_only_png_companion_without_data_sidecars(tmp_path, monkeypatch):
    capture = RVizCapture(tmp_path)
    monkeypatch.setattr(capture, '_wait', lambda _: None)
    capture._input = lambda: ['-f', 'lavfi', '-i', 'testsrc=size=64x48:rate=30:duration=0.1']
    assert 'picture saved' in capture.picture()
    assert capture.picture_path.suffix == '.png'
    assert capture.picture_path.stat().st_size > 0
    assert set(tmp_path.iterdir()) == {capture.picture_path}
