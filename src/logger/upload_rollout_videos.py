#!/usr/bin/env python3
"""Upload complete demonstration HDF5 recordings plus compressed camera previews."""
import argparse
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import time

import h5py
import numpy as np
from huggingface_hub import HfApi
from faive_system.src.logger.upload_status import RAW_ENCODING

LOG = logging.getLogger('rollout_upload')


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def compress_recording(source, output):
    """Create a verified lossless upload copy, preserving all paths and attributes."""
    output.mkdir(parents=True, exist_ok=True)
    target = output / 'recording.h5'
    receipt = output / 'compression.json'
    stat = source.stat()
    signature = [stat.st_size, stat.st_mtime_ns, RAW_ENCODING]
    if target.exists() and receipt.exists():
        if json.loads(receipt.read_text()).get('signature') == signature:
            return target
    temporary = output / 'recording.h5.partial'
    try:
        with h5py.File(source, 'r') as original, h5py.File(temporary, 'w') as compressed:
            def copy_group(src, dst):
                for key, value in src.attrs.items():
                    dst.attrs[key] = value
                for name, obj in src.items():
                    if isinstance(obj, h5py.Group):
                        copy_group(obj, dst.create_group(name))
                    elif obj.ndim >= 2 and obj.size > 1024 and obj.dtype.kind in 'uif':
                        data = obj[()]
                        saved = dst.create_dataset(name, data=data, dtype=obj.dtype,
                                                   compression='gzip', compression_opts=1)
                        for key, value in obj.attrs.items():
                            saved.attrs[key] = value
                    else:
                        src.copy(name, dst, name=name)
            copy_group(original, compressed)
        # Verify after closing/reopening so checks exercise the actual compressed
        # bytes on disk. Compare bytes to preserve NaNs and exact numeric values.
        with h5py.File(source, 'r') as original, h5py.File(temporary, 'r') as compressed:
            def verify(name, obj):
                saved = compressed[name]
                if isinstance(obj, h5py.Dataset):
                    if obj.shape != saved.shape or obj.dtype != saved.dtype:
                        raise ValueError(f'HDF5 schema changed at {name}')
                    a, b = obj[()], saved[()]
                    if obj.dtype.hasobject:
                        equal = np.array_equal(a, b)
                    else:
                        equal = np.asarray(a).tobytes() == np.asarray(b).tobytes()
                    if not equal:
                        raise ValueError(f'HDF5 data changed at {name}')
                if set(obj.attrs) != set(saved.attrs):
                    raise ValueError(f'HDF5 attributes changed at {name}')
                for key in obj.attrs:
                    if not np.array_equal(obj.attrs[key], saved.attrs[key]):
                        raise ValueError(f'HDF5 attribute changed at {name}/{key}')
            verify('/', original)
            original.visititems(verify)
        current = source.stat()
        if [current.st_size, current.st_mtime_ns, RAW_ENCODING] != signature:
            raise RuntimeError('Source changed during compression; retry required')
        temporary.replace(target)
        write_json(receipt, {'signature': signature, 'original_bytes': stat.st_size,
                             'compressed_bytes': target.stat().st_size})
        LOG.info('Verified lossless HDF5: %s, %.1f%% smaller', source.name,
                 100 * (1 - target.stat().st_size / stat.st_size))
        return target
    finally:
        temporary.unlink(missing_ok=True)


def encode_episode(source, output, crf=23):
    """Stream RGB frames into ffmpeg; retain original timestamps in metadata."""
    output.mkdir(parents=True, exist_ok=True)
    stat = source.stat()
    signature = [stat.st_size, stat.st_mtime_ns, crf]
    manifest = output / 'metadata.json'
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved['source_signature'] == signature and all(
            (output / c['file']).exists() for c in saved['cameras']
        ):
            return saved
    metadata = {'source': source.name, 'source_signature': signature,
                'codec': 'h264', 'crf': crf, 'timing': 'constant frame rate spanning original timestamps',
                'cameras': []}
    with h5py.File(source, 'r') as h5:
        groups = []
        def visit(name, obj):
            if isinstance(obj, h5py.Group) and name.endswith('/color'):
                groups.append(name)
        h5.visititems(visit)
        for topic in groups:
            group = h5[topic]
            keys = sorted((k for k in group if k.isdecimal()), key=int)
            if not keys:
                continue
            first = group[keys[0]]
            if first.ndim != 3 or first.shape[2] != 3 or first.dtype != np.uint8:
                raise ValueError(f'Expected RGB uint8 images in {topic}')
            height, width, _ = first.shape
            timestamps = [int(k) for k in keys]
            fps = ((len(keys) - 1) * 1e9 / (timestamps[-1] - timestamps[0])) if len(keys) > 1 else 30.0
            filename = topic.replace('/', '__') + '.mp4'
            target = output / filename
            temporary = output / (filename + '.partial')
            command = [shutil.which('ffmpeg') or str(Path(os.sys.executable).with_name('ffmpeg')),
                       '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo',
                       '-pix_fmt', 'rgb24', '-s', f'{width}x{height}', '-r', str(fps),
                       '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-preset', 'veryfast',
                       '-crf', str(crf), '-threads', '2', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
                       '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-f', 'mp4', str(temporary)]
            with (output / 'ffmpeg.log').open('w') as errors:
                process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors)
                try:
                    for key in keys:
                        frame = group[key][()]
                        if frame.shape != first.shape:
                            raise ValueError(f'Image dimensions changed in {topic}')
                        process.stdin.write(frame.tobytes())
                    process.stdin.close()
                    if process.wait() != 0:
                        raise RuntimeError(f'ffmpeg failed; see {output / "ffmpeg.log"}')
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.wait()
                    if not process.stdin.closed:
                        process.stdin.close()
            temporary.replace(target)
            metadata['cameras'].append({'topic': '/' + topic, 'file': filename,
                                        'frames': len(keys), 'fps': fps,
                                        'timestamps_ns': timestamps, 'width': width, 'height': height})
    if not metadata['cameras']:
        raise ValueError(f'No RGB camera frames found in {source}')
    write_json(manifest, metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--repo', default='RWR-EVOLVE/rollout-videos')
    parser.add_argument('--include-existing', action='store_true')
    parser.add_argument('--once', action='store_true', help='Process pending episodes once, then exit')
    parser.add_argument('--crf', type=int, default=23)
    parser.add_argument('--settle-seconds', type=float, default=15)
    parser.add_argument('--delete-after-upload', action='store_true',
                        help='Delete the local episode (HDF5, notes, cached previews) once every file is '
                             'confirmed on Hugging Face')
    parser.add_argument('--exit-when-idle', type=float, default=0, metavar='MINUTES',
                        help='Exit after this many minutes with nothing left to upload or delete (0: run forever). '
                             'Lets a worker started for one session finish its uploads after the session ends')
    parser.add_argument('--delete-grace-minutes', type=float, default=10,
                        help='Keep a saved episode at least this long before deleting it, so notes (n) and '
                             'discards (d) still work locally')
    args = parser.parse_args()
    if not 0 <= args.crf <= 51:
        parser.error('--crf must be between 0 and 51')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    directory = args.directory.expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    cache = directory / '.hf-videos' / hashlib.sha256(args.repo.encode()).hexdigest()[:12]
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / 'worker.lock').open('w') as lock:
        LOG.info('Acquiring upload lock (waiting if another worker is active)')
        fcntl.flock(lock, fcntl.LOCK_EX)
        run_worker(args, directory, cache)


def process_deletions(api, repo, directory, cache, state, state_path):
    """Serialize remote deletions with uploads; retain requests on failure."""
    failed = False
    for request in sorted((cache / 'delete-requests').glob('*.h5')):
        if request.name in state.get('deleted', []) or (directory / request.name).exists():
            continue
        try:
            remote = f'{directory.name}/{request.stem}'
            # Checking the exact prefix also makes retries after a successful
            # deletion (but before the receipt was saved) idempotent.
            files = api.list_repo_files(repo_id=repo, repo_type='dataset')
            if any(name.startswith(remote + '/') for name in files):
                api.delete_folder(path_in_repo=remote, repo_id=repo, repo_type='dataset',
                                  commit_message=f'Discard rollout {remote}')
            shutil.rmtree(cache / request.stem, ignore_errors=True)
            state.setdefault('deleted', []).append(request.name)
            state['uploaded'] = [name for name in state['uploaded'] if name != request.name]
            state['raw_uploaded'] = [name for name in state.get('raw_uploaded', []) if name != request.name]
            state.get('notes_uploaded', {}).pop(request.name, None)
            write_json(state_path, state)
            LOG.info('Deleted from Hugging Face: %s/%s', repo, remote)
        except Exception:
            failed = True
            LOG.exception('Remote deletion pending for %s; will retry', request.name)
    return failed


def upload_notes(api, repo, directory, state, state_path):
    failed = False
    receipts = state.setdefault('notes_uploaded', {})
    for path in sorted(directory.glob('*.notes.json')):
        name = path.name.removesuffix('.notes.json') + '.h5'
        if name in state.get('deleted', []) or not (directory / name).exists():
            continue
        try:
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if receipts.get(name) == digest:
                continue
            remote = f'{directory.name}/{Path(name).stem}/notes.json'
            api.upload_file(repo_id=repo, repo_type='dataset', path_or_fileobj=data,
                            path_in_repo=remote, commit_message=f'Update episode notes {remote}')
            receipts[name] = digest
            write_json(state_path, state)
            LOG.info('Uploaded episode notes: %s', remote)
        except Exception:
            failed = True
            LOG.exception('Notes pending for %s; will retry', name)
    return failed


def reconcile_uploads(api, repo, directory, cache, state):
    """Requeue missing Hub files without trusting or replacing valid receipts."""
    eligible = {p.name for p in directory.glob('*.h5')}
    eligible.difference_update(state['skipped'], state.get('deleted', []))
    raw = set(state['raw_uploaded'])
    previews = set(state['uploaded'])
    notes = state.get('notes_uploaded', {})
    recorded = eligible & (raw | previews | notes.keys())
    if not recorded:
        return
    files = set(api.list_repo_files(repo_id=repo, repo_type='dataset'))
    for name in sorted(recorded):
        stem = Path(name).stem
        remote = f'{directory.name}/{stem}'
        if name in raw and f'{remote}/recording.h5' not in files:
            state['raw_uploaded'].remove(name)
        if name in notes and f'{remote}/notes.json' not in files:
            notes.pop(name)
        if name in previews:
            try:
                metadata = json.loads((cache / stem / 'metadata.json').read_text())
                expected = ['metadata.json', *(camera['file'] for camera in metadata['cameras'])]
            except (OSError, ValueError, KeyError, TypeError):
                # Without the manifest we cannot verify which cameras were uploaded.
                expected = None
            if expected is None or any(f'{remote}/{file}' not in files for file in expected):
                state['uploaded'].remove(name)
    LOG.info('Checked Hugging Face upload receipts for %d local episodes', len(recorded))


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(16 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def upload_step_logs(api, repo, directory, state, state_path, settle_seconds, delete_after):
    """Policy step logs (<episode>.policy_steps.hdf5, written by model_inference_node) go to
    <dataset>/<episode>/policy_steps.hdf5; with delete_after the local file is removed once the Hub hash matches."""
    failed = False
    receipts = state.setdefault('step_logs_uploaded', {})
    for path in sorted(directory.glob('*.policy_steps.hdf5')):
        try:
            episode = path.name.removesuffix('.policy_steps.hdf5') + '.h5'
            discarded = list(directory.glob('.hf-videos/*/delete-requests/' + episode))
            if episode in state.get('deleted', []) or discarded:
                path.unlink()  # episode was discarded: its step log goes too
                LOG.info('Deleted step log of discarded episode %s', episode)
                continue
            if time.time() - path.stat().st_mtime < settle_seconds:
                continue
            remote = f"{directory.name}/{path.name.removesuffix('.policy_steps.hdf5')}/policy_steps.hdf5"
            digest, size = file_sha256(path), path.stat().st_size
            def on_hub():
                infos = api.get_paths_info(repo_id=repo, paths=[remote], repo_type='dataset')
                lfs = getattr(infos[0], 'lfs', None) if infos else None
                return lfs is not None and lfs.sha256 == digest and getattr(infos[0], 'size', None) == size
            if receipts.get(path.name) != digest or not on_hub():
                api.upload_file(repo_id=repo, repo_type='dataset', path_or_fileobj=str(path),
                                path_in_repo=remote, commit_message=f'Upload policy step log {remote}')
                if not on_hub():
                    raise RuntimeError('Hub copy of the step log does not match the local file')
                receipts[path.name] = digest
                write_json(state_path, state)
                LOG.info('Uploaded policy step log: %s', remote)
            if delete_after:
                path.unlink()
                LOG.info('Deleted local step log %s (verified on %s)', path.name, repo)
        except Exception:
            failed = True
            LOG.exception('Step log %s pending; will retry', path.name)
    return failed


def delete_uploaded_episode(api, repo, directory, cache, source, state, state_path, grace_seconds=0):
    """Remove a local episode only after the Hub lists every file it should have."""
    if time.time() - source.stat().st_mtime < grace_seconds:
        return  # still in the grace period for notes/discards; next pass
    remote = f'{directory.name}/{source.stem}'
    notes = source.with_suffix('.notes.json')
    if notes.exists() and state.get('notes_uploaded', {}).get(source.name) != \
            hashlib.sha256(notes.read_bytes()).hexdigest():
        return  # notes not uploaded yet (e.g. still being written); next pass
    metadata = json.loads((cache / source.stem / 'metadata.json').read_text())
    expected = ['recording.h5', 'metadata.json', *(c['file'] for c in metadata['cameras'])]
    if notes.exists():
        expected.append('notes.json')
    files = set(api.list_repo_files(repo_id=repo, repo_type='dataset'))
    missing = [f for f in expected if f'{remote}/{f}' not in files]
    if missing:
        LOG.warning('Not deleting %s: missing on Hugging Face: %s', source.name, missing)
        return
    source.unlink()
    notes.unlink(missing_ok=True)
    shutil.rmtree(cache / source.stem, ignore_errors=True)
    state.setdefault('purged', []).append(source.name)
    write_json(state_path, state)
    LOG.info('Deleted local copy of %s (all %d files confirmed on %s)', source.name, len(expected), repo)


def pending_work(directory, state, delete_after):
    """Anything a worker still has to do: recordings being saved, episodes to upload or delete, step logs."""
    # (an unsaved rosbag2 waiting for save/discard is not upload work: it needs the operator, not this worker)
    if any(p.is_dir() for p in (directory / '.save-queue').glob('*')):
        return True
    if any(directory.glob('*.policy_steps.hdf5')):
        return True
    done = set(state.get('uploaded', [])) & set(state.get('raw_uploaded', []))
    for source in directory.glob('*.h5'):
        if source.name in state.get('skipped', []) or source.name in state.get('deleted', []):
            continue
        if delete_after or source.name not in done:
            return True
    return False


def run_worker(args, directory, cache):
    state_path = cache / 'state.json'
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        'skipped': [p.name for p in directory.glob('*.h5')], 'uploaded': []}
    # Old receipts only attest to video uploads. Backfill the original HDF5 even
    # for those episodes, without re-encoding or re-uploading their previews.
    state.setdefault('raw_uploaded', [])
    if state.get('raw_encoding') != RAW_ENCODING:
        # Replace old uncompressed remote originals, leaving video receipts intact.
        state['raw_uploaded'] = []
        state['raw_encoding'] = RAW_ENCODING
    if args.include_existing:
        state['skipped'] = []
    write_json(state_path, state)
    api = HfApi()
    # only an explicit --delete-after-upload deletes local data
    delete_after = getattr(args, 'delete_after_upload', False) is True
    grace = float(getattr(args, 'delete_grace_minutes', 10) or 0) * 60 if delete_after else 0
    ready = False
    reconciled = False
    def progress(phase, episode=None):
        write_json(cache / 'progress.json', {'phase': phase, 'episode': episode, 'updated_at': time.time()})
    LOG.info('Watching %s -> %s (CRF %s)', directory, args.repo, args.crf)
    idle_since = None
    while True:
        progress('checking queue')
        failed = False
        if not reconciled:
            try:
                reconcile_uploads(api, args.repo, directory, cache, state)
                write_json(state_path, state)
                reconciled = True
            except Exception:
                failed = True
                LOG.exception('Could not check existing Hub uploads; will retry')
        failed = process_deletions(api, args.repo, directory, cache, state, state_path) or failed
        failed = upload_notes(api, args.repo, directory, state, state_path) or failed
        failed = upload_step_logs(api, args.repo, directory, state, state_path, args.settle_seconds,
                                  delete_after) or failed
        failed = process_deletions(api, args.repo, directory, cache, state, state_path) or failed
        for source in sorted(directory.glob('*.h5')):
            done = source.name in state['uploaded'] and source.name in state['raw_uploaded']
            if done and delete_after and source.name not in state.get('deleted', []):
                try:
                    failed = upload_notes(api, args.repo, directory, state, state_path) or failed
                    delete_uploaded_episode(api, args.repo, directory, cache, source, state, state_path, grace)
                except Exception:
                    failed = True
                    LOG.exception('Could not verify/delete uploaded %s; will retry', source.name)
                continue
            if (source.name in state['skipped'] or done
                    or source.name in state.get('deleted', [])):
                continue
            try:
                if time.time() - source.stat().st_mtime < args.settle_seconds:
                    continue
                if not ready:
                    api.create_repo(repo_id=args.repo, repo_type='dataset', private=True, exist_ok=True)
                    ready = True
                remote = f'{directory.name}/{source.stem}'
                if source.name not in state['raw_uploaded']:
                    progress('compressing HDF5', source.name)
                    packed = compress_recording(source, cache / source.stem)
                    if not source.exists():
                        continue
                    LOG.info('Uploading full recording: %s (%s bytes)', source.name, packed.stat().st_size)
                    progress('uploading HDF5', source.name)
                    api.upload_file(repo_id=args.repo, repo_type='dataset', path_or_fileobj=packed,
                                    path_in_repo=f'{remote}/recording.h5',
                                    commit_message=f'Upload complete recording {remote}')
                    state['raw_uploaded'].append(source.name)
                    write_json(state_path, state)
                    LOG.info('Full recording uploaded: %s', remote)
                    failed = process_deletions(api, args.repo, directory, cache, state, state_path) or failed
                # A local deletion before upload cancels this queued episode.
                if not source.exists():
                    continue
                if source.name not in state['uploaded']:
                    progress('encoding previews', source.name)
                    output = cache / source.stem
                    encode_episode(source, output, args.crf)
                    if not source.exists():
                        continue
                    progress('uploading previews', source.name)
                    api.upload_folder(repo_id=args.repo, repo_type='dataset', folder_path=output,
                                      path_in_repo=remote, allow_patterns=['*.mp4', 'metadata.json'],
                                      commit_message=f'Upload rollout {remote}')
                    state['uploaded'].append(source.name)
                    write_json(state_path, state)
                LOG.info('Uploaded %s', remote)
                failed = upload_notes(api, args.repo, directory, state, state_path) or failed
                if delete_after and source.exists():
                    delete_uploaded_episode(api, args.repo, directory, cache, source, state, state_path, grace)
                # A discard can arrive while upload_folder is committing.
                failed = process_deletions(api, args.repo, directory, cache, state, state_path) or failed
            except Exception:
                failed = True
                LOG.exception('Episode %s failed; retained for retry', source)
        failed = process_deletions(api, args.repo, directory, cache, state, state_path) or failed
        progress('retrying failed uploads' if failed else 'waiting for episodes')
        if args.once:
            raise SystemExit(1 if failed else 0)
        idle_limit = float(getattr(args, 'exit_when_idle', 0) or 0) * 60
        if idle_limit > 0:
            if failed or pending_work(directory, state, delete_after):
                idle_since = None
            else:
                idle_since = idle_since or time.time()
                if time.time() - idle_since > idle_limit:
                    LOG.info('Nothing left to upload for %.0f min; exiting', idle_limit / 60)
                    return
        time.sleep(30 if failed else 5)


if __name__ == '__main__':
    main()
