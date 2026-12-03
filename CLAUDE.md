# rwr_system: notes for coding agents

## On the station laptop

Setting up or running policy rollout evaluation (`experiments/rollout_eval.py`): follow
`docs/station_rollout_eval.md`.

### Lab eval and arm return (rollout_eval.py + model_inference_node.py)

- **Lab eval:** Shift+E on the policy list runs the lab protocol for the selected policy: 6 rollouts of 30 s, 5 s apart
  (`--eval-rollouts`, `--eval-duration`, `--eval-gap`). There is no setup dialog, no e-stop confirmation and no labels.
  Each rollout is saved with outcome `unlabeled` and `eval_mode: lab_6x30s`, to score later. Space/Esc keeps the
  running rollout and aborts the rest. The Franka check still applies.
- **Shift+E on the rollout screen** (RunScreen) does `app.end_session(then=start_session(...))`. That restarts the
  launch, so the eval gets its own session log and `allow_arm_init`. It uses the current session's settings,
  including a colour changed with `c`. It is refused while a rollout, save, arm move or lab eval is in progress.
  `app.lab_eval_settings()` and `app.cycle_eval_return()` are shared with the policy list.
- **Arm return:** `h` on the list cycles off / `start` / `saved` (`--eval-return`). `start` is the pose when the eval
  starts. `saved` is the teleop's Shift+H home in `~/.config/rwr/arm_home_right.json` (`--home-file`); the arm also
  goes there before rollout 1. The launch then gets `allow_arm_init:=true`. It is live only.
- **Node commands** on `/model_inference_command`:
  - `arm_home_here` and `arm_home_pose:{"pose": [x,y,z,qx,qy,qz,qw], "frame": "world"}` set the `init_arm` target.
    `arm_home_pose` checks for a unit quaternion, the arm command frame, and z 0.05–0.9 m within 0.9 m reach.
  - Setting the home also remembers the current hand joints as the "open" pose.
  - `init_arm_release` is `init_arm` plus a release: once the arm has settled, the hand opens to that pose over 1 s,
    then waits 1.5 s, so the cube drops at home. The hand gets no commands while the arm moves, so it carries the
    cube. If the return aborts, the hand stays closed.
  - `/policy_inference/state` reports `arm_init` (`moving` / `failed` / null) and `arm_home`. The app waits on these.
- **init_arm motion, tuned on the station 2026-12-03:**
  - The command walks from the measured pose to the target at 5 cm/s and 15°/s.
  - It may lead the measured pose by at most 12 cm / 35°, and holds there if the arm falls behind.
  - It aborts if the arm gets no closer for 5 s, if feedback is stale for more than 1.5 s, or after 90 s.
  - It counts as arrived when the command is at the target and the arm has settled within the lead limits. It warns
    when the arm is more than 5 cm / 20° off.
  - Why these limits: under the impedance controller the arm trails its command (policy runs: median 3 cm / 9°, up to
    13 cm / 40°). The first version stepped 2 mm ahead of the measured pose and barely moved. A 6 cm / 15° lead limit
    still crawled. Don't tighten the limits below the measured tracking error.
  - A single stale sample used to abort the motion: the node stalls about 1 s when an episode's background save
    starts.
- **Not tested on the robot yet:** the saved-home mode and the hand release. Both are tested only with `--mock` and an
  offline simulation of `run_arm_init`. The motion is a straight line in Cartesian space with no collision check.
- **Testing without the robot:** `rollout_eval.py --mock` (MockBridge knows the arm-home commands). Drive it with
  Textual's `App.run_test()` / pilot, and press `E` for Shift+E.

## GPUs on the Brev box (srl-nvidia): use gpuq

Every GPU job on srl-nvidia goes through the shared queue **gpuq** (HyperQueue). Don't pick a GPU by hand or set
`CUDA_VISIBLE_DEVICES` yourself (decided 2026-11-09).

- Submit: `~/lschen_pomdar/gpuq/bin/gpuq submit --gpu 1 --name <name> --log <file> -- <command>`.
  - `--gpu 0.5` / `0.25` shares a GPU with other jobs. Nothing enforces the share, so size it honestly.
  - `--gpu 0` = CPU only; `--cpus N` books cores.
  - gpuq sets `CUDA_VISIBLE_DEVICES`; inside the job use the first visible device (`cuda:0`).
  - The job runs in the current directory. It gets `PATH`, the active venv/conda, `PYTHONPATH` and `LD_LIBRARY_PATH`
    from your shell; export anything else inside the command.
  - Jobs keep running after you log out. The log defaults to `~/lschen_pomdar/gpuq/logs/<job id>.log`.
- Priority, higher first: manual jobs `0` (the default) start before automated evolve jobs (`-10`). Running jobs are
  never pre-empted.
- Look and manage:
  - `gpuq ls` lists queued and running jobs.
  - `gpuq gpus` shows what runs on each GPU; `NOT VIA GPUQ` marks work started outside the queue.
  - `gpuq cancel <id>`, `gpuq help`.
- Never run `gpuq stop`: it kills everyone's running jobs.
