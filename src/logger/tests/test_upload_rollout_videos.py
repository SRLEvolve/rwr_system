import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import Mock, patch

import h5py
import numpy as np
import pytest

spec = importlib.util.spec_from_file_location('uploader', Path(__file__).parents[1] / 'upload_rollout_videos.py')
uploader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(uploader)


def test_failed_upload_retries_without_marking_complete(tmp_path):
    source = tmp_path / 'episode.h5'
    with h5py.File(source, 'w') as f:
        for i in range(3):
            f.create_dataset(f'camera/color/{1000000000 + i * 100000000}', data=np.zeros((8, 8, 3), dtype=np.uint8))
    original = source.read_bytes()
    api = Mock()
    remote = f'{tmp_path.name}/episode'
    api.list_repo_files.return_value = [f'{remote}/recording.h5']
    api.upload_folder.side_effect = RuntimeError('network unavailable')
    argv = ['upload', '--directory', str(tmp_path), '--include-existing', '--once', '--settle-seconds', '0']
    with patch.object(sys, 'argv', argv), patch.object(uploader, 'HfApi', return_value=api):
        with pytest.raises(SystemExit) as first:
            uploader.main()
        assert first.value.code == 1
        state = next(tmp_path.glob('.hf-videos/*/state.json'))
        assert json.loads(state.read_text())['uploaded'] == []
        api.upload_folder.side_effect = None
        with pytest.raises(SystemExit) as second:
            uploader.main()
        assert second.value.code == 0
        assert json.loads(state.read_text())['uploaded'] == ['episode.h5']
        api.list_repo_files.return_value += [f'{remote}/metadata.json', f'{remote}/camera__color.mp4']
        with pytest.raises(SystemExit):
            uploader.main()
        assert api.upload_folder.call_count == 2
    assert source.read_bytes() == original


def test_empty_episode_is_not_marked_encoded(tmp_path):
    source = tmp_path / 'empty.h5'
    with h5py.File(source, 'w'):
        pass
    with pytest.raises(ValueError, match='No RGB'):
        uploader.encode_episode(source, tmp_path / 'output')
    assert not (tmp_path / 'output' / 'metadata.json').exists()


def test_remote_delete_retries_and_only_deletes_exact_episode(tmp_path):
    cache = tmp_path / '.hf-videos' / 'test'
    requests = cache / 'delete-requests'
    requests.mkdir(parents=True)
    (requests / 'episode.h5').touch()
    state = {'uploaded': ['episode.h5', 'other.h5']}
    state_path = cache / 'state.json'
    api = Mock()
    remote = f'{tmp_path.name}/episode'
    api.list_repo_files.return_value = [remote + '/camera.mp4', remote + '-other/camera.mp4']
    api.delete_folder.side_effect = RuntimeError('offline')
    assert uploader.process_deletions(api, 'org/repo', tmp_path, cache, state, state_path)
    assert state['uploaded'] == ['episode.h5', 'other.h5']
    api.delete_folder.side_effect = None
    assert not uploader.process_deletions(api, 'org/repo', tmp_path, cache, state, state_path)
    assert state['uploaded'] == ['other.h5']
    assert state['deleted'] == ['episode.h5']
    assert api.delete_folder.call_args.kwargs['path_in_repo'] == remote
    uploader.process_deletions(api, 'org/repo', tmp_path, cache, state, state_path)
    assert api.delete_folder.call_count == 2


def test_delete_during_upload_is_processed_after_commit(tmp_path):
    source = tmp_path / 'episode.h5'
    with h5py.File(source, 'w'):
        pass
    cache = tmp_path / 'cache'
    cache.mkdir()
    args = Mock(repo='org/repo', include_existing=True, settle_seconds=0, crf=23, once=True)
    api = Mock()
    api.list_repo_files.return_value = [f'{tmp_path.name}/episode/camera.mp4']
    def discard_during_upload(**kwargs):
        requests = cache / 'delete-requests'
        requests.mkdir()
        (requests / source.name).touch()
        source.unlink()
    api.upload_folder.side_effect = discard_during_upload
    with patch.object(uploader, 'HfApi', return_value=api), patch.object(uploader, 'encode_episode'):
        with pytest.raises(SystemExit) as result:
            uploader.run_worker(args, tmp_path, cache)
    assert result.value.code == 0
    api.delete_folder.assert_called_once()
    state = json.loads((cache / 'state.json').read_text())
    assert state['uploaded'] == []
    assert state['deleted'] == ['episode.h5']


def test_failed_local_unlink_does_not_delete_remote(tmp_path):
    source = tmp_path / 'episode.h5'
    with h5py.File(source, 'w'):
        pass
    cache = tmp_path / 'cache'
    requests = cache / 'delete-requests'
    requests.mkdir(parents=True)
    (requests / source.name).touch()
    api = Mock()
    uploader.process_deletions(api, 'org/repo', tmp_path, cache, {'uploaded': [source.name]}, cache / 'state.json')
    api.list_repo_files.assert_not_called()
    api.delete_folder.assert_not_called()


def test_existing_video_receipt_backfills_exact_hdf5_and_retries(tmp_path):
    source = tmp_path / 'episode.h5'
    with h5py.File(source, 'w') as f:
        f.create_dataset('right/hand/joint_position_from_motor/123', data=np.arange(17))
        f.create_dataset('right/arm/end_effector_pose_cmd/123', data=np.arange(7))
    original = source.read_bytes()
    cache = tmp_path / 'cache'
    cache.mkdir()
    state_path = cache / 'state.json'
    uploader.write_json(state_path, {'skipped': [], 'uploaded': [source.name],
                                    'raw_uploaded': [source.name]})
    (cache / source.stem).mkdir()
    uploader.write_json(cache / source.stem / 'metadata.json',
                        {'cameras': [{'file': 'camera.mp4'}]})
    args = Mock(repo='org/repo', include_existing=True, settle_seconds=0, crf=23, once=True)
    api = Mock()
    remote = f'{tmp_path.name}/episode'
    api.list_repo_files.return_value = [f'{remote}/metadata.json', f'{remote}/camera.mp4']
    api.upload_file.side_effect = RuntimeError('offline')
    with patch.object(uploader, 'HfApi', return_value=api), patch.object(uploader, 'encode_episode') as encode:
        with pytest.raises(SystemExit) as failed:
            uploader.run_worker(args, tmp_path, cache)
        assert failed.value.code == 1
        assert json.loads(state_path.read_text())['raw_uploaded'] == []
        api.upload_file.side_effect = None
        with pytest.raises(SystemExit) as succeeded:
            uploader.run_worker(args, tmp_path, cache)
        assert succeeded.value.code == 0
        assert json.loads(state_path.read_text())['raw_uploaded'] == [source.name]
        assert api.upload_file.call_args.kwargs['path_or_fileobj'] == cache / source.stem / 'recording.h5'
        assert api.upload_file.call_args.kwargs['path_in_repo'] == f'{tmp_path.name}/episode/recording.h5'
        api.list_repo_files.return_value.append(f'{remote}/recording.h5')
        with pytest.raises(SystemExit):
            uploader.run_worker(args, tmp_path, cache)
        assert api.upload_file.call_count == 2
        encode.assert_not_called()
        api.upload_folder.assert_not_called()
    assert source.read_bytes() == original


def test_startup_requeues_missing_remote_file_with_existing_receipt(tmp_path):
    source = tmp_path / 'episode.h5'
    with h5py.File(source, 'w'):
        pass
    cache = tmp_path / 'cache'
    (cache / source.stem).mkdir(parents=True)
    uploader.write_json(cache / source.stem / 'metadata.json',
                        {'cameras': [{'file': 'front.mp4'}, {'file': 'wrist.mp4'}]})
    state_path = cache / 'state.json'
    uploader.write_json(state_path, {'skipped': [], 'uploaded': [source.name],
                                    'raw_uploaded': [source.name], 'raw_encoding': uploader.RAW_ENCODING})
    remote = f'{tmp_path.name}/episode'
    api = Mock()
    api.list_repo_files.return_value = [f'{remote}/recording.h5', f'{remote}/metadata.json',
                                        f'{remote}/front.mp4']
    args = Mock(repo='org/repo', include_existing=True, settle_seconds=0, crf=23, once=True)
    with patch.object(uploader, 'HfApi', return_value=api), patch.object(uploader, 'encode_episode'):
        with pytest.raises(SystemExit) as result:
            uploader.run_worker(args, tmp_path, cache)
    assert result.value.code == 0
    api.upload_file.assert_not_called()
    assert api.upload_folder.call_args.kwargs['path_in_repo'] == remote


def test_discard_during_raw_upload_removes_raw_and_clears_receipt(tmp_path):
    source = tmp_path / 'episode.h5'
    with h5py.File(source, 'w'):
        pass
    cache = tmp_path / 'cache'
    cache.mkdir()
    args = Mock(repo='org/repo', include_existing=True, settle_seconds=0, crf=23, once=True)
    api = Mock()
    api.list_repo_files.return_value = [f'{tmp_path.name}/episode/recording.h5']
    def discard(**kwargs):
        requests = cache / 'delete-requests'
        requests.mkdir()
        (requests / source.name).touch()
        source.unlink()
    api.upload_file.side_effect = discard
    with patch.object(uploader, 'HfApi', return_value=api):
        with pytest.raises(SystemExit) as result:
            uploader.run_worker(args, tmp_path, cache)
    assert result.value.code == 0
    api.delete_folder.assert_called_once()
    api.upload_folder.assert_not_called()
    state = json.loads((cache / 'state.json').read_text())
    assert state['raw_uploaded'] == [] and state['deleted'] == [source.name]


def test_lossless_compression_preserves_images_states_strings_and_attributes(tmp_path):
    source = tmp_path / 'old.h5'
    rgb = np.zeros((64, 96, 3), dtype=np.uint8)
    rgb[::3, :, 1] = 127
    with h5py.File(source, 'w') as f:
        f.attrs['session'] = 'old rollout'
        f.create_dataset('camera/color/123', data=rgb).attrs['frame'] = 'rgb'
        f.create_dataset('camera/depth/123', data=np.ones((64, 96), dtype=np.uint16))
        f.create_dataset('right/hand/joints/456', data=np.arange(17, dtype=np.float32))
        f.create_dataset('description', data='test cube')
        f.create_dataset('nan', data=np.array([np.nan]))
        f['camera'].attrs['calibration'] = [1., 2., 3.]
    original = source.read_bytes()
    target = uploader.compress_recording(source, tmp_path / 'packed')
    with h5py.File(target) as f:
        assert f['camera/color/123'].compression == 'gzip'
        assert f['camera/color/123'].compression_opts == 1
        np.testing.assert_array_equal(f['camera/color/123'][()], rgb)
        np.testing.assert_array_equal(f['right/hand/joints/456'][()], np.arange(17))
        assert f['description'][()] == b'test cube'
        assert f.attrs['session'] == 'old rollout'
        assert f['camera/color/123'].attrs['frame'] == 'rgb'
    assert target.stat().st_size < source.stat().st_size
    stamp = target.stat().st_mtime_ns
    assert uploader.compress_recording(source, tmp_path / 'packed') == target
    assert target.stat().st_mtime_ns == stamp
    assert source.read_bytes() == original


def test_notes_upload_and_updates_do_not_reupload_recordings(tmp_path):
    (tmp_path / 'episode.h5').touch()
    note = tmp_path / 'episode.notes.json'
    note.write_text('{"notes": [{"text": "slipped"}]}')
    state = {'uploaded': ['episode.h5'], 'raw_uploaded': ['episode.h5']}
    api = Mock()
    state_path = tmp_path / 'state.json'
    assert not uploader.upload_notes(api, 'org/repo', tmp_path, state, state_path)
    assert api.upload_file.call_args.kwargs['path_in_repo'] == f'{tmp_path.name}/episode/notes.json'
    assert api.upload_file.call_args.kwargs['path_or_fileobj'] == note.read_bytes()
    assert not uploader.upload_notes(api, 'org/repo', tmp_path, state, state_path)
    assert api.upload_file.call_count == 1
    note.write_text('{"notes": [{"text": "corrected"}]}')
    api.upload_file.side_effect = OSError('offline')
    assert uploader.upload_notes(api, 'org/repo', tmp_path, state, state_path)
    api.upload_file.side_effect = None
    assert not uploader.upload_notes(api, 'org/repo', tmp_path, state, state_path)
    assert api.upload_file.call_count == 3
    assert state['raw_uploaded'] == ['episode.h5']
    assert state['uploaded'] == ['episode.h5']
    api.upload_folder.assert_not_called()
