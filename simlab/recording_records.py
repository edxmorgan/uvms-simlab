"""Bounded transfer batches for the sole MCAP writer; no file storage."""
from pathlib import Path
import json
import threading


class RecordingRecords:
    """Bounded batches acknowledged by the recorder; no companion files."""
    QUEUE_CAPACITY = 1024

    def __init__(self, session_directory, session_id):
        from collections import deque
        self.session_id = session_id
        self.bag_path = Path(session_directory)/'mcap'
        self._events = deque()
        self._lock = threading.Lock()
        self._sealed = False
        self.dropped_events = 0
        self.stored_records = 0
        self.manifest = None
        self._final_batch = None

    def record(self, event):
        with self._lock:
            if self._sealed:
                return False
            if len(self._events) >= self.QUEUE_CAPACITY:
                self.dropped_events += 1
                return False
            self._events.append(dict(event))
            return True

    def batch(self, limit=64):
        import uuid
        with self._lock:
            records = [self._events.popleft() for _ in range(min(limit, len(self._events)))]
        return dict(schema='simlab.recording_batch.v1', session_id=self.session_id,
                    batch_id=uuid.uuid4().hex, records=records)

    def final_batch(self, metadata):
        """Called on the capture worker, after all encoder results are drained."""
        if self._final_batch is not None:
            return self._final_batch
        with self._lock:
            self._sealed = True
        batch = self.batch(self.QUEUE_CAPACITY)
        batch['records'].append(dict(event='session_metadata', session_id=self.session_id,
                                     **metadata, dropped_events=self.dropped_events))
        self._final_batch = json.dumps(batch, allow_nan=False, separators=(',', ':')), len(batch['records'])
        return self._final_batch

    def acknowledged(self, count):
        self.stored_records += count

    def finalize(self, metadata):
        """Runtime outcome; persistence means an acknowledged final metadata write.

        Earlier stream-record acknowledgements do not prove final metadata was
        stored. The coordinator must supply that separate acknowledgement.
        """
        if self.manifest is None:
            self.manifest = dict(metadata, stored_records=self.stored_records,
                                 dropped_events=self.dropped_events,
                                 stored_in_mcap=bool(metadata.get('stored_in_mcap', False)))
        return self.manifest
