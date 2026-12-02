#!/usr/bin/env python3
"""Upload policy step logs (inference_logs/<run>-<ckpt>/<time>.hdf5) to a private HF dataset, then free the disk.

    python src/rwr_system/src/logger/upload_inference_logs.py --directory ~/rwr_humble_ws/inference_logs \
        --repo RWR-EVOLVE/policy-deployments --delete-after-upload

Each file goes to <prefix>/<run>-<ckpt>/<time>.hdf5. With --delete-after-upload the local file is deleted only
after the Hub reports the same SHA-256 and size. Files changed in the last --min-age-minutes are skipped (a
running policy may still write them). Safe to rerun: files already on the Hub with the same hash are not uploaded
again.
"""
import argparse
import hashlib
import logging
import time
from pathlib import Path

from huggingface_hub import HfApi

LOG = logging.getLogger("inference_log_upload")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(16 << 20), b""):
            h.update(block)
    return h.hexdigest()


def remote_info(api, repo, path_in_repo):
    infos = api.get_paths_info(repo_id=repo, paths=[path_in_repo], repo_type="dataset")
    if not infos:
        return None
    info = infos[0]
    lfs = getattr(info, "lfs", None)
    return (lfs.sha256 if lfs is not None else None), getattr(info, "size", None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--directory", type=Path, required=True)
    ap.add_argument("--repo", default="RWR-EVOLVE/policy-deployments")
    ap.add_argument("--prefix", default="inference_logs")
    ap.add_argument("--delete-after-upload", action="store_true")
    ap.add_argument("--min-age-minutes", type=float, default=10)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    root = args.directory.expanduser().resolve()
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in (".hdf5", ".h5"))
    api = HfApi()
    api.create_repo(repo_id=args.repo, repo_type="dataset", private=True, exist_ok=True)
    total = sum(p.stat().st_size for p in files)
    LOG.info("%d files, %.1f GB in %s -> %s/%s", len(files), total / 1e9, root, args.repo, args.prefix)
    done = failed = freed = 0
    for path in files:
        if time.time() - path.stat().st_mtime < args.min_age_minutes * 60:
            LOG.info("skip %s: modified recently (may still be written)", path.name)
            continue
        rel = path.relative_to(root).as_posix()
        remote = f"{args.prefix}/{rel}"
        try:
            size = path.stat().st_size
            digest = sha256(path)
            if remote_info(api, args.repo, remote) != (digest, size):
                LOG.info("uploading %s (%.2f GB)", rel, size / 1e9)
                api.upload_file(repo_id=args.repo, repo_type="dataset", path_or_fileobj=str(path),
                                path_in_repo=remote, commit_message=f"Upload policy step log {rel}")
            if remote_info(api, args.repo, remote) != (digest, size):
                raise RuntimeError("Hub copy does not match the local file")
            done += 1
            if args.delete_after_upload:
                path.unlink()
                freed += size
                LOG.info("verified on Hub, deleted local %s (%.1f GB freed so far)", rel, freed / 1e9)
            else:
                LOG.info("verified on Hub: %s", rel)
        except Exception:
            failed += 1
            LOG.exception("failed: %s (kept locally; rerun to retry)", rel)
    if args.delete_after_upload:  # remove now-empty run folders
        for d in sorted((p for p in root.rglob("*") if p.is_dir()), reverse=True):
            if not any(d.iterdir()):
                d.rmdir()
    LOG.info("done: %d verified, %d failed, %.1f GB freed", done, failed, freed / 1e9)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
