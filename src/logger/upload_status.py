"""Read upload receipts off the keyboard/ROS thread; never contact the network."""
import fcntl
import hashlib
import json
from pathlib import Path
import threading

RAW_ENCODING = 'lossless-image-gzip-1-v1'


def read_status(directory, repo, enabled=True):
    directory = Path(directory)
    cache = directory / '.hf-videos' / hashlib.sha256(repo.encode()).hexdigest()[:12]
    state_path = cache / 'state.json'
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    skipped = set(state.get('skipped', []))
    deleted = set(state.get('deleted', []))
    queue = directory / '.save-queue'
    cancelled = {p.stem + '.h5' for p in queue.glob('*.discard')}
    cancelled.update(p.name for p in (cache / 'delete-requests').glob('*.h5')
                     if not (directory / p.name).exists())
    originals = set(state.get('raw_uploaded', [])) if state.get('raw_encoding') == RAW_ENCODING else set()
    previews = set(state.get('uploaded', []))
    completed, ready, saving, errors = set(), set(), set(), 0
    for path in directory.glob('*.h5'):
        if path.name in skipped | deleted | cancelled:
            continue
        notes = path.with_suffix('.notes.json')
        notes_done = not notes.exists() or state.get('notes_uploaded', {}).get(path.name) == hashlib.sha256(notes.read_bytes()).hexdigest()
        (completed if path.name in originals & previews and notes_done else ready).add(path.name)
    if queue.exists():
        for bag in queue.iterdir():
            name = bag.name + '.h5'
            if not bag.is_dir() or name in cancelled | deleted or (directory / name).exists():
                continue
            saving.add(name)
            receipt = queue / (bag.name + '.json')
            if receipt.exists() and json.loads(receipt.read_text()).get('state') == 'failed':
                errors += 1
    active = False
    worker_lock = cache / 'worker.lock'
    if worker_lock.exists():
        with worker_lock.open('r') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(lock, fcntl.LOCK_UN)
            except BlockingIOError:
                active = True
    progress_path = cache / 'progress.json'
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    phase = progress.get('phase', 'running') if active else 'worker not running'
    if not enabled:
        phase = 'background worker running (launch uploads disabled)' if active else 'uploads disabled'
    return dict(pending=len(ready | saving), saving=len(saving), ready=len(ready),
                uploaded=len(completed), excluded=len(skipped), save_errors=errors,
                phase=phase, active=active)


def format_status(status):
    text = (f"HF uploads: {status['pending']} pending "
            f"({status['saving']} saving, {status['ready']} ready/uploading) | "
            f"{status['uploaded']} uploaded | {status['phase']}")
    if status['excluded']:
        text += f" | {status['excluded']} excluded"
    if status['save_errors']:
        text += f" | {status['save_errors']} save failures retrying"
    return text


class UploadMonitor:
    def __init__(self, directory, repo, enabled=True):
        self.directory, self.repo, self.enabled = directory, repo, enabled
        self.text = 'HF uploads: checking queue…'
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True, name='upload-status')
        self.thread.start()

    def run(self):
        while not self.stopped.is_set():
            try:
                self.text = format_status(read_status(self.directory, self.repo, self.enabled))
            except (OSError, ValueError) as exc:
                self.text = f'HF uploads: status temporarily unavailable ({exc})'
            self.stopped.wait(2)

    def close(self):
        self.stopped.set()
        self.thread.join(timeout=2)
