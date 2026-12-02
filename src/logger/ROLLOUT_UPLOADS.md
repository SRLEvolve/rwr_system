# Complete rollout uploads

## Choose a dataset label at startup

The recording launch asks for a dataset label in the launch terminal before
starting any nodes. It lists existing dataset folders directly inside
`storage_base_path`. Enter a listed number to reuse that dataset, type a new
label, or press Enter to keep `dataset_name`. Use `new LABEL` for a numeric
label that would otherwise be interpreted as a list selection.

Labels use letters, numbers, underscores, hyphens and dots (1–128 characters,
starting with a letter or number). The selected label is used consistently for
local recordings, background save jobs, notes and the HF folder prefix. Existing
datasets are appended to; older episodes are not overwritten. The keyboard
terminal displays the selected dataset at startup.

For this station's existing blue/red folders, launch with
`storage_base_path:=/home/evolve/rwr_humble_ws/data/raw` as usual. The picker lists
local folders in that storage directory; it does not query HF-only datasets.
For scripted runs, use `prompt_dataset:=false dataset_name:=YOUR_LABEL`.
If stdin is not a terminal, the configured `dataset_name` is used without a
prompt. Nothing is launched if the interactive picker is cancelled.

## Background episode saving

Saving moves the closed rosbag into `<task_folder>/.save-queue/<episode>` and
returns immediately with a **queued** acknowledgement. The next recording uses
a fresh `rosbag2` directory; conversion and lossless image compression run in a
separate low-priority process. Only one converter per task runs at a time. The
worker publishes the completed `.h5` by atomic rename, then the upload worker
can pick it up normally. Neither partial HDF5 files nor queued raw bags are uploaded.

The keyboard `s` key still starts/stops an episode. Once saving is queued, `s`
can start the next episode without waiting for conversion. Home and restart
actions also wait only for queuing. The idle `d` key cancels the latest queued
save or deletes it if already completed; it never deletes a bag under an active
converter. Original bags remain on conversion failure, retry every 30 seconds,
and are recovered when the logger restarts. Completed queued saves can finish
after teleop exits. The converter exits after 60 seconds with an empty queue.

Completion/errors appear in the logger terminal and per-episode JSON status
files under `.save-queue/`; conversion output is in `.save-queue/worker.log`.
Queued means retained on disk, not yet converted/uploaded. Relaunch an existing
recording session once to enable this behavior.

## Hugging Face uploads

Uploads run in their own process alongside teleop and the separate save worker.
You can start the next episode immediately after the previous one is queued.
Once background conversion publishes the completed HDF5, the uploader picks it
up (after its 15-second settle interval), compresses/uploads the HDF5 and previews,
and syncs notes. Network transfers never run on the keyboard or recording thread.

At startup the worker scans existing episodes in the selected dataset and checks
previous upload receipts against the files on Hugging Face. Missing files are
queued for retry alongside any unfinished episodes. If the Hub check fails, the
worker retries in the background and preserves the existing receipts in the
meantime. Existing episodes are included by default with
`hf_include_existing:=true`.

The keyboard terminal automatically refreshes a line such as:

```text
HF uploads: 8 pending (2 saving, 6 ready/uploading) | 42 uploaded | uploading HDF5
```

Counts apply to the selected dataset and include conversion jobs, incomplete
HDF5/video uploads, and notes updated since the last upload. An episode counts
as uploaded only after all three are complete. Discarded episodes are excluded;
intentionally skipped old episodes are shown separately. The display reports
disabled/missing workers and conversion failures rather than claiming progress.
Filesystem status polling runs on its own thread, refreshes every two seconds,
and never interrupts the free-text note prompt. Direct keyboard-runner users
can pass `--dataset_directory /path/to/dataset --hf_repo ORG/REPO`; the recording
launch passes these automatically. Relaunch once to load the new display.

### Episode notes

Press **n** in the simple-recording keyboard controls to add a note. Teleop
pauses and any active recording is stopped and queued first. Type a single-line
note and press Enter; blank input cancels. Notes append to the latest episode
queued/saved in this logger session. Teleop stays paused; Enter resumes it and
`s` starts a new recording. Notes require a saved/queued episode; no note is
attached to an unrelated future episode.

Notes are stored as `<episode>.notes.json` next to the local HDF5, with UTC
timestamps. The uploader syncs them as `<task>/<episode>/notes.json` on HF,
including later additions after the videos and HDF5 have uploaded. Notes are
separate from HDF5 so an annotation does not trigger a large data re-upload.
Discarding an episode also removes its notes. Relaunch the recording session
once to load the new keyboard and logger services.

The `/demo_logger/add_note` service uses `rcl_interfaces/srv/SetParametersAtomically`
with one string parameter named `note` (1–8000 characters). Its result explicitly
acknowledges local storage; HF sync is asynchronous and retries on failure.

`record_demonstration.launch.py` starts an independent upload worker by default.
After the logger commits each `.h5` episode, the worker waits 15 seconds, uploads
the complete losslessly compressed HDF5 as `recording.h5`, then streams its RGB camera frames
through FFmpeg and uploads one H.264 MP4 per camera plus `metadata.json` to the
private Hugging Face dataset `RWR-EVOLVE/rollout-videos`. The HDF5 data is unchanged:
it includes every recorded stream, joint states, arm poses and commands, hand
policy outputs, full-resolution RGB frames, camera intrinsics, and timestamps.
Existing episodes are included, including raw-data backfill for episodes that
previously had only previews. Local originals are retained. MP4s are lossy
previews; use `recording.h5` for complete training data.

Images inside HDF5 use standard gzip level 1 (lossless). Dataset paths, shapes,
dtypes, pixels, timestamps, robot values and attributes are retained, so existing
HDF5 readers work without changes. Each upload copy is reopened and compared
against every source dataset before upload. Originals remain untouched locally;
verified compressed copies are cached beside the MP4 previews. Old video-only
and uncompressed-HDF5 receipts are automatically migrated, replacing remote
`recording.h5` files with compressed equivalents. Previous Hub revisions may
still retain the uncompressed files. New logger conversions also compress image
datasets locally; an already-running logger needs one relaunch to load this change.

Run the normal recording command with your usual arguments. Optional overrides:

```bash
ros2 launch experiments record_demonstration.launch.py \
  hf_repo:=RWR-EVOLVE/rollout-videos hf_video_crf:=23 hf_include_existing:=true
```

Use `hf_upload:=false` to disable uploads. Lower CRF means higher quality and
larger files (0–51; default 23). Video keeps source dimensions (odd dimensions
are padded to even) and every camera frame. Constant playback rate spans the
source timestamps; original per-frame nanosecond timestamps are in metadata.
Videos from different cameras are not synchronized or resampled.

Remote layout: `<dataset_name>/<episode_timestamp>/recording.h5` alongside
`<camera>__color.mp4` and `metadata.json`.
Each episode's metadata identifies its source, camera topics, frame counts,
resolution, timestamps, and encoding settings. Keep dataset names unique across
stations to avoid remote path collisions.

Local compressed files and persistent upload receipts live in
`<storage_base_path>/<dataset_name>/.hf-videos/<repo_hash>/`. Failed uploads retry
while the worker runs and resume at the next launch. Successful episodes are
skipped only when both the original and previews have receipts. One worker per
task directory and destination is enforced with a lock.
Upload shutdown can interrupt the current conversion; the next run regenerates
incomplete videos. The source HDF5 is never modified or deleted by this worker.
The keyboard `d` action (when idle) and `/demo_logger/delete_last_recording`
delete the last saved local episode from the current logger session and queue
deletion of its exact folder on Hugging Face, including HDF5, videos and metadata.
The upload worker serializes deletion with uploads and retries failures. Its
log confirms remote completion; the service response only confirms queuing.
Keep `hf_upload:=true` for queued deletions to run, or run the standalone worker
with the same directory and repository. Requests survive restarts. Manual local
file deletion does not queue remote deletion. Remote deletion removes the
folder from the current revision; older Hugging Face commits retain history.
Changing CRF does not re-upload episodes already marked complete.

Standalone backfill (no robot processes launched):

```bash
python src/rwr_system/src/logger/upload_rollout_videos.py \
  --directory data/raw/cube_blue_2511_quarters \
  --repo RWR-EVOLVE/rollout-videos --include-existing --once
```

Omit `--once` to keep watching. Requires the station Pixi environment with
`h5py`, `numpy`, `huggingface_hub`, and FFmpeg with libx264; authenticate via
`hf auth login`. A missing dataset is created private. An existing dataset's
visibility is preserved. Uploads use the Hugging Face Hub folder upload API:
https://huggingface.co/docs/huggingface_hub/guides/upload

The initial 40-episode backfill runs under the transient user service
`rollout-video-backfill`; inspect it with
`journalctl --user -u rollout-video-backfill`.

The full-data migration uses the user services `rollout-full-blue` and
`rollout-full-red`, which also watch for new recordings. Check progress with
`journalctl --user -u rollout-full-blue -u rollout-full-red -f`.
They share the normal per-directory worker lock with launch-started workers.
After a reboot, the normal recording launch starts the updated uploader and
resumes from the persistent receipts.

## Policy deployments

`run_policy_inference.launch.py` records every policy run with the same logger, save queue and uploader
(`record:=true` by default). Each `start`…`stop` of the policy is one episode with all sensors
(`experiments/cfgs/logger/deployment_right.yaml`: both cameras, Franka pose/command/joint states, ORCA
joints/velocities/commands/temperatures, raw policy outputs). The policy metadata (checkpoint, run, preview flag,
code versions, steps, stop reason) is attached as the episode note.
The policy's own 10 Hz step log (exact model inputs: 224x224 images stored losslessly as uint8, value = stored / 255;
arm/hand inputs, actions, debug tensors, per-step `stamp_ns` on the same clock as the recording) is saved as
`<episode>.policy_steps.hdf5` and uploaded as `<episode>/policy_steps.hdf5`.

Episodes go to the gated dataset `RWR-EVOLVE/policy-deployments` (public, downloads need an approved access request) (`hf_repo:=…`) under
`policy_<run>-<checkpoint>/<episode>/`. With `hf_delete_after_upload:=true` (default) the worker deletes the
local HDF5, note and previews as soon as every file is listed on the Hub; uploads interrupted by stopping the
launch resume at the next launch. Recording stops (the policy keeps running) when less than 15 GB is free.
Options: `record:=false`, `hf_upload:=false`, `task:="…"`, `dataset_name:=…`.

Older step logs in `~/rwr_humble_ws/inference_logs` go to the same dataset under `inference_logs/` with
`upload_inference_logs.py --directory ~/rwr_humble_ws/inference_logs --delete-after-upload` (local files are
deleted only after the Hub reports the same SHA-256).

## Local deletion after upload

Both launches pass `--delete-after-upload` (`hf_delete_after_upload:=true`, default). Once every file of an
episode (`recording.h5`, camera MP4s, `metadata.json`, `notes.json`, and for policy runs `policy_steps.hdf5`) is
listed on the Hub, the worker deletes the local HDF5, note and cached copies. Demonstrations are kept for a
10-minute grace period after saving, so `n` (note) and `d` (discard) keep working; policy runs for 1 minute. The
small receipts in `.hf-videos/<hash>/` (state.json, metadata.json) stay so nothing is uploaded twice. With
`hf_include_existing:=true` this also cleans up already-uploaded episodes of the selected dataset at launch.
Use `hf_delete_after_upload:=false` to keep local copies.

## Policy runs: save or discard

`run_policy_inference.launch.py` opens a keyboard window (`policy_runner.py`, `enable_policy_runner:=false` to
skip): **Enter** starts/stops the policy; after every stop the run waits for **s** (save: note + step log are
attached, then it uploads and is deleted locally) or **d** (discard: deleted from disk immediately). The policy
cannot start again until you decide. A recording left by a launch stopped with Ctrl+C is offered for save/discard
at the next launch. In idle, **d** deletes the last saved run of this session (local and Hugging Face).
The same works without the window: `ros2 topic pub --once /model_inference_command std_msgs/msg/String
"{data: save}"` (or `discard`). The upload worker runs as its own user service (log:
`data/deployments/upload.log`), so uploads finish after the launch ends; it exits 10 minutes after the last upload.
