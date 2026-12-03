#!/usr/bin/env python3
"""Background watchdog: make sure every teleop recording directory reaches Hugging Face.

The upload worker that record_demonstration.launch.py starts is a child of the launch,
so it dies when the session is stopped (Ctrl-C) and any episodes not yet uploaded stay
local. This watchdog scans the recording roots periodically and, for every recording
directory with episodes still waiting and no live worker, starts a detached
upload_rollout_videos.py (same flags as the launch, plus --exit-when-idle) that survives
the session and exits once everything is confirmed on the Hub.

Run it once in the background:
    setsid nohup pixi run python src/rwr_system/src/logger/ensure_hf_uploads.py \
        >> data/hf_upload_watchdog.log 2>&1 &
Only one instance runs at a time (a second start exits immediately).
"""
import argparse
import fcntl
import hashlib
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
import time

try:
    from faive_system.src.logger.upload_status import read_status
except ImportError:  # running from the source tree without the faive_system alias
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from upload_status import read_status

LOG = logging.getLogger('hf_upload_watchdog')
WORKSPACE = Path(__file__).resolve().parents[4]
WORKER = Path(__file__).resolve().parent / 'upload_rollout_videos.py'
# Logger output name (YYYYMMDD_HHMMSS_micro.h5); processed datasets (0000.h5, ...) are not teleop recordings.
RECORDING = re.compile(r'^\d{8}_\d{6}_\d+\.h5$')


def cache_dir(directory, repo):
    return directory / '.hf-videos' / hashlib.sha256(repo.encode()).hexdigest()[:12]


def is_recording_dir(directory, repo):
    return (cache_dir(directory, repo).is_dir() or (directory / '.save-queue').is_dir()
            or any(RECORDING.match(p.name) for p in directory.glob('*.h5')))


def recording_dirs(roots, repo):
    for root in roots:
        if root.is_dir():
            for directory in sorted(root.iterdir()):
                if directory.is_dir() and not directory.name.startswith('.') and is_recording_dir(directory, repo):
                    yield directory


def start_worker(directory, args):
    cache = cache_dir(directory, args.repo)
    cache.mkdir(parents=True, exist_ok=True)
    cmd = ['nice', '-n', '10', sys.executable, str(WORKER), '--directory', str(directory),
           '--repo', args.repo, '--crf', str(args.crf), '--include-existing',
           '--exit-when-idle', str(args.idle_minutes)]
    if args.delete_after_upload:
        cmd.append('--delete-after-upload')
    env = dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS='1')  # keep worker logs readable
    with (cache / 'watchdog-worker.log').open('a') as log:
        log.write(f'\n==== {time.strftime("%Y-%m-%d %H:%M:%S")} started by ensure_hf_uploads ====\n')
        log.flush()
        subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         cwd=WORKSPACE, env=env, start_new_session=True)
    return cache / 'watchdog-worker.log'


def scan(args):
    for directory in recording_dirs(args.roots, args.repo):
        try:
            status = read_status(directory, args.repo)
        except Exception:
            LOG.exception('Could not read upload status of %s', directory)
            continue
        if status['active']:
            continue  # a worker (launch, manual or ours) already holds the lock
        # ready: converted .h5 not yet confirmed on HF. "saving" bags need the logger to convert them first.
        needs_worker = status['ready'] > 0
        if status['saving']:
            LOG.warning('%s: %d recordings still in .save-queue (need the logger to convert them)',
                        directory, status['saving'])
        if not needs_worker:
            continue
        if args.dry_run:
            LOG.info('[dry-run] would start worker for %s (%d to upload)', directory, status['ready'])
            continue
        log = start_worker(directory, args)
        LOG.info('Started worker for %s (%d to upload); log: %s', directory, status['ready'], log)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--roots', type=Path, nargs='+',
                        default=[WORKSPACE / 'data' / 'raw', WORKSPACE / 'tmp'],
                        help='Directories whose subdirectories are teleop datasets (default: data/raw tmp)')
    parser.add_argument('--repo', default='RWR-EVOLVE/rollout-videos')
    parser.add_argument('--crf', type=int, default=23)
    parser.add_argument('--interval', type=float, default=120, help='Seconds between scans')
    parser.add_argument('--idle-minutes', type=float, default=10,
                        help='Started workers exit after this long with nothing left to do')
    parser.add_argument('--delete-after-upload', action='store_true',
                        help='Let started workers delete local episodes once verified on HF. Off by default: '
                             'older datasets are kept locally on purpose')
    parser.add_argument('--once', action='store_true', help='Scan once and exit')
    parser.add_argument('--dry-run', action='store_true', help='Only report what would be started')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    args.roots = [root.expanduser().resolve() for root in args.roots]

    lock_path = Path.home() / '.cache' / f'hf_upload_watchdog-{hashlib.sha256(args.repo.encode()).hexdigest()[:12]}.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('w') as lock:
        if not (args.once or args.dry_run):
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                LOG.info('Another watchdog for %s is already running; exiting', args.repo)
                return
        LOG.info('Watching %s -> %s every %.0fs', ', '.join(map(str, args.roots)), args.repo, args.interval)
        while True:
            scan(args)
            if args.once or args.dry_run:
                return
            time.sleep(args.interval)


if __name__ == '__main__':
    main()
