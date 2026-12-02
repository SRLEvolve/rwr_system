#!/usr/bin/env python3
"""Durable background conversion queue. Raw bags survive failed/interrupted saves."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


class SaveQueue:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.root = self.directory / '.save-queue'
        self.root.mkdir(parents=True, exist_ok=True)
        self.process = None

    @contextmanager
    def commit_lock(self):
        with (self.root / 'commit.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def status(self, stem, state, message):
        path = self.root / f'{stem}.json'
        tmp = path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(dict(state=state, message=message)) + '\n')
        tmp.replace(path)

    def enqueue(self, bag):
        stem = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        with self.commit_lock():
            # Same filesystem rename isolates the stopped writer from the next
            # recording without copying gigabytes or running conversion here.
            self.status(stem, 'queued', 'Raw recording queued for background conversion.')
            try:
                Path(bag).rename(self.root / stem)
            except OSError:
                (self.root / f'{stem}.json').unlink(missing_ok=True)
                raise
        return self.directory / (stem + '.h5')

    def start_worker(self):
        if self.process is not None and self.process.poll() is None:
            return
        with (self.root / 'worker.log').open('ab') as log:
            self.process = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), '--directory', str(self.directory)],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True)

    def discard(self, path, repo):
        path = Path(path)
        with self.commit_lock():
            cache = self.directory / '.hf-videos' / hashlib.sha256(repo.encode()).hexdigest()[:12]
            requests = cache / 'delete-requests'
            requests.mkdir(parents=True, exist_ok=True)
            (requests / path.name).touch()
            # Worker checks this marker under the same short commit lock before
            # publishing HDF5. Never delete a bag underneath its active reader.
            (self.root / f'{path.stem}.discard').touch()
            path.unlink(missing_ok=True)
            path.with_suffix('.notes.json').unlink(missing_ok=True)
            self.status(path.stem, 'discarded', 'Discard requested; remote deletion queued.')

    def add_note(self, path, text):
        path = Path(path)
        text = text.strip()
        if not text or len(text) > 8000:
            raise ValueError('Note must contain 1–8000 characters.')
        with self.commit_lock():
            if (self.root / f'{path.stem}.discard').exists():
                raise ValueError('This episode was discarded.')
            if not path.exists() and not (self.root / path.stem).is_dir():
                raise ValueError('Episode not found or no longer queued.')
            destination = path.with_suffix('.notes.json')
            content = json.loads(destination.read_text()) if destination.exists() else {
                'episode': path.name, 'notes': []}
            content['notes'].append({'text': text, 'created_at': datetime.now(timezone.utc).isoformat()})
            temporary = destination.with_suffix('.json.tmp')
            temporary.write_text(json.dumps(content, ensure_ascii=False, indent=2) + '\n')
            temporary.replace(destination)
        return destination

    def process_job(self, bag, convert):
        target = self.directory / f'{bag.name}.h5'
        partial = target.with_suffix('.h5.partial')
        marker = self.root / f'{bag.name}.discard'
        try:
            with self.commit_lock():
                already_done = target.exists()
                cancelled = marker.exists()
                if not already_done and not cancelled:
                    self.status(bag.name, 'saving', 'Converting and compressing in background.')
            if not already_done and not cancelled:
                convert(input_bag_path=str(bag), output_h5_path=str(partial))
            with self.commit_lock():
                if marker.exists():
                    partial.unlink(missing_ok=True)
                    target.unlink(missing_ok=True)
                    self.status(bag.name, 'discarded', 'Queued recording discarded.')
                else:
                    if not already_done:
                        partial.replace(target)
                    self.status(bag.name, 'saved', f'Saved {target}')
            shutil.rmtree(bag)
            print(f'Finished {bag.name}', flush=True)
            return True
        except Exception as exc:
            partial.unlink(missing_ok=True)
            with self.commit_lock():
                state = 'discarded' if marker.exists() else ('saved' if target.exists() else 'failed')
                self.status(bag.name, state, f'{exc}; raw bag retained at {bag}')
            print(f'Conversion/cleanup failed for {bag}: {exc}', flush=True)
            return False

    def work(self, convert):
        with (self.root / 'worker.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
            failures = {}
            idle_since = time.monotonic()
            while True:
                jobs = sorted(p for p in self.root.iterdir() if p.is_dir())
                if jobs:
                    idle_since = time.monotonic()
                for bag in jobs:
                    if time.monotonic() - failures.get(bag.name, -100) < 30:
                        continue
                    if not self.process_job(bag, convert):
                        failures[bag.name] = time.monotonic()
                if not jobs and time.monotonic() - idle_since > 60:
                    return
                time.sleep(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    args = parser.parse_args()
    os.nice(10)
    # Conversion dependencies load only in the worker, never in the keyboard path.
    from faive_system.src.logger.bag2h5_converter import convert_to_h5
    SaveQueue(args.directory.resolve()).work(convert_to_h5)


if __name__ == '__main__':
    main()
