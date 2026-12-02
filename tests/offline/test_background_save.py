"""Queue durability, concurrent recording, cancellation and recovery tests."""
import json
from pathlib import Path
import threading
from unittest.mock import Mock

from test_simple_recording_controls import _queue, logger, response


def convert(input_bag_path, output_h5_path):
    Path(output_h5_path).write_bytes((Path(input_bag_path) / 'data.db3').read_bytes())


def test_next_recording_can_start_while_worker_is_busy(tmp_path):
    obj = logger(tmp_path, convert)
    entered, release = threading.Event(), threading.Event()
    def slow(**kwargs):
        entered.set()
        assert release.wait(3)
        convert(**kwargs)
    assert obj.save_recording_cb(None, response()).success
    first = obj.last_saved_episode
    thread = threading.Thread(target=obj.save_queue.process_job, args=(obj.save_queue.root / first.stem, slow))
    thread.start()
    try:
        assert entered.wait(1)
        assert not obj.task_folder_bag.exists()
        def start(path):
            path.mkdir()
            (path / 'data.db3').write_bytes(b'next episode')
            obj.logger_state = 'recording'
        obj.start_recording = start
        assert obj.start_recording_cb(None, response()).success
        obj.logger_state = 'idle'  # synthetic writer stop
        assert obj.save_recording_cb(None, response()).success
        second = obj.last_saved_episode
        assert first != second
    finally:
        release.set()
        thread.join(3)
    assert first.read_bytes() == b'raw recording'
    obj.save_queue.process_job(obj.save_queue.root / second.stem, convert)
    assert second.read_bytes() == b'next episode'


def test_conversion_failure_retains_job_and_retries_after_restart(tmp_path):
    obj = logger(tmp_path, convert)
    assert obj.save_recording_cb(None, response()).success
    target = obj.last_saved_episode
    bag = obj.save_queue.root / target.stem
    assert not obj.save_queue.process_job(bag, Mock(side_effect=OSError('disk full')))
    assert (bag / 'data.db3').read_bytes() == b'raw recording'
    assert not target.exists()
    assert json.loads((bag.with_suffix('.json')).read_text())['state'] == 'failed'
    recovered = _queue.SaveQueue(tmp_path)
    assert recovered.process_job(bag, convert)
    assert target.read_bytes() == b'raw recording'
    assert not bag.exists()


def test_discard_during_conversion_never_publishes_episode(tmp_path):
    obj = logger(tmp_path, convert)
    obj.save_recording_cb(None, response())
    target = obj.last_saved_episode
    bag = obj.save_queue.root / target.stem
    def discard_then_convert(**kwargs):
        assert obj.delete_last_recording_cb(None, response()).success
        assert bag.exists()  # active reader's input is retained
        convert(**kwargs)
    assert obj.save_queue.process_job(bag, discard_then_convert)
    assert not target.exists() and not bag.exists()
    assert not target.with_suffix('.h5.partial').exists()
    assert list((tmp_path / '.hf-videos').glob('*/delete-requests/' + target.name))


def test_recovery_after_commit_does_not_convert_twice(tmp_path):
    obj = logger(tmp_path, convert)
    obj.save_recording_cb(None, response())
    target = obj.last_saved_episode
    target.write_bytes(b'already committed')
    fake_convert = Mock()
    assert obj.save_queue.process_job(obj.save_queue.root / target.stem, fake_convert)
    fake_convert.assert_not_called()
    assert target.read_bytes() == b'already committed'


def test_new_start_does_not_overwrite_unsaved_bag(tmp_path):
    obj = logger(tmp_path, convert)
    obj.start_recording = Mock()
    assert not obj.start_recording_cb(None, response()).success
    obj.start_recording.assert_not_called()
    assert (obj.task_folder_bag / 'data.db3').read_bytes() == b'raw recording'
