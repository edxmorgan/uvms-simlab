"""Pending MCAP transfer buffers must not become another recording store."""
import json
from simlab.recording_records import RecordingRecords


def test_records_are_bounded_and_only_acknowledged_by_recorder(tmp_path):
    records = RecordingRecords(tmp_path/'session', 'owner')
    for index in range(records.QUEUE_CAPACITY+3):
        records.record(dict(event='clock', index=index))
    assert records.dropped_events == 3
    batch = records.batch(64)
    assert len(batch['records']) == 64
    assert records.stored_records == 0
    records.acknowledged(64)
    assert records.stored_records == 64
    assert not list(tmp_path.iterdir())


def test_final_metadata_is_in_the_final_batch_without_files(tmp_path):
    records = RecordingRecords(tmp_path, 'owner')
    records.record(dict(event='video_frames', frames=[dict(frame=0, pts=123)]))
    payload, count = records.final_batch(dict(status='completed', video_path='video.mp4'))
    batch = json.loads(payload)
    assert count == 2
    assert batch['records'][0]['event'] == 'video_frames'
    assert batch['records'][-1]['event'] == 'session_metadata'
    assert batch['records'][-1]['video_path'] == 'video.mp4'
    assert not records.record(dict(event='after_close'))
    assert not list(tmp_path.iterdir())


def test_repeated_finalization_preserves_the_original_data_batch(tmp_path):
    records=RecordingRecords(tmp_path,'owner')
    records.record(dict(event='video_frames',frames=[dict(frame=7)]))
    first=records.final_batch(dict(status='completed'))
    second=records.final_batch(dict(status='ignored'))
    assert first==second
    assert json.loads(second[0])['records'][0]['frames']==[dict(frame=7)]


def test_runtime_outcome_never_infers_final_metadata_persistence_from_other_acknowledgements(tmp_path):
    records = RecordingRecords(tmp_path, 'owner')
    records.acknowledged(100)
    outcome = records.finalize(dict(status='failed'))
    assert outcome['stored_records'] == 100
    assert not outcome['stored_in_mcap']


def test_runtime_outcome_reports_explicit_final_metadata_acknowledgement(tmp_path):
    records = RecordingRecords(tmp_path, 'owner')
    outcome = records.finalize(dict(status='failed', stored_in_mcap=True, metadata_complete=False))
    assert outcome['stored_in_mcap']
    assert not outcome['metadata_complete']
