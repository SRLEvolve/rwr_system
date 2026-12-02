import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('upload_status', ROOT / 'src/logger/upload_status.py')
status = importlib.util.module_from_spec(spec)
spec.loader.exec_module(status)


def setup(tmp_path, state):
    cache = tmp_path / '.hf-videos' / hashlib.sha256(b'org/repo').hexdigest()[:12]
    cache.mkdir(parents=True)
    (cache / 'state.json').write_text(json.dumps({'raw_encoding': status.RAW_ENCODING, **state}))
    return cache


def test_pending_includes_conversion_raw_previews_and_notes(tmp_path):
    notes = tmp_path / 'noted.notes.json'
    notes.write_text('{"notes": []}')
    setup(tmp_path, {'raw_uploaded': ['done.h5', 'video.h5', 'noted.h5'],
                     'uploaded': ['done.h5', 'noted.h5']})
    for name in ('done', 'video', 'raw', 'noted'):
        (tmp_path / f'{name}.h5').touch()
    queue = tmp_path / '.save-queue'
    (queue / 'saving').mkdir(parents=True)
    (queue / 'done').mkdir()  # committed but raw cleanup hasn't finished
    result = status.read_status(tmp_path, 'org/repo')
    assert result['pending'] == 4
    assert result['saving'] == 1 and result['ready'] == 3
    assert result['uploaded'] == 1
    assert 'worker not running' in status.format_status(result)


def test_discarded_skipped_and_failed_episodes(tmp_path):
    setup(tmp_path, {'skipped': ['skip.h5'], 'deleted': ['deleted.h5']})
    for name in ('skip', 'deleted'):
        (tmp_path / f'{name}.h5').touch()
    queue = tmp_path / '.save-queue'
    (queue / 'failed').mkdir(parents=True)
    (queue / 'failed.json').write_text('{"state":"failed"}')
    (queue / 'discarded').mkdir()
    (queue / 'discarded.discard').touch()
    result = status.read_status(tmp_path, 'org/repo')
    assert result['pending'] == 1 and result['saving'] == 1
    assert result['save_errors'] == 1 and result['excluded'] == 1


def test_complete_means_hdf5_videos_and_current_notes_uploaded(tmp_path):
    (tmp_path / 'episode.h5').touch()
    note = tmp_path / 'episode.notes.json'
    note.write_text('original note')
    setup(tmp_path, {'raw_uploaded': ['episode.h5'], 'uploaded': ['episode.h5'],
                     'notes_uploaded': {'episode.h5': hashlib.sha256(note.read_bytes()).hexdigest()}})
    assert status.read_status(tmp_path, 'org/repo')['pending'] == 0
    note.write_text('updated note')
    assert status.read_status(tmp_path, 'org/repo')['pending'] == 1


def test_actual_lock_detects_worker_and_disabled_launch(tmp_path):
    cache = setup(tmp_path, {})
    (cache / 'progress.json').write_text('{"phase":"uploading HDF5"}')
    with (cache / 'worker.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result = status.read_status(tmp_path, 'org/repo')
        assert result['active'] and result['phase'] == 'uploading HDF5'
        assert 'launch uploads disabled' in status.read_status(tmp_path, 'org/repo', False)['phase']
    assert not status.read_status(tmp_path, 'org/repo')['active']
    assert status.read_status(tmp_path, 'org/repo', False)['phase'] == 'uploads disabled'


def test_old_uncompressed_receipt_is_still_pending(tmp_path):
    (tmp_path / 'episode.h5').touch()
    setup(tmp_path, {'raw_uploaded': ['episode.h5'], 'uploaded': ['episode.h5'], 'raw_encoding': 'old'})
    assert status.read_status(tmp_path, 'org/repo')['pending'] == 1
