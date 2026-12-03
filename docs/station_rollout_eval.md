# Station laptop: set up and run policy rollout evaluation (for the coding agent on the laptop)

You're a coding agent on the **station laptop**: Ubuntu, user `evolve`, workspace `~/rwr_humble_ws` (a pixi ROS 2
Humble env). The operator wants to run `experiments/rollout_eval.py` there. It's a terminal app: pick a trained
policy, run N recorded rollouts on the real robot and label each one.

Your job:
1. Bring the code up to date.
2. Install and build.
3. Check everything the app needs.
4. Tell the operator the exact command to run.

The app is interactive (a full-screen TUI), so **the operator runs it in their own terminal, not you.**

## Rules (read first)

- **Robot motion only with a second person at the e-stop.** Never start the policy, the inference launch or the
  app in live mode yourself.
- **Don't start, stop or restart arm control** (`restart_arm.sh`, the NUC) unless the operator asks.
- **No git and no credentials on this laptop.** Download the public `rwr_system` code as a tarball (below); don't
  clone with credentials.
  - Don't log in to anything. If HF isn't logged in, tell the operator; they decide.
- **Never pip-install `torch` or `numpy`** into the pixi env. Always pip with `-c ~/rwr_humble_ws/.pip-constraints.txt`.
- **Run ROS commands through `pixi run …`** inside `~/rwr_humble_ws`. That sets `ROS_DOMAIN_ID=7` and CycloneDDS,
  and sources `install/`.
- **No data sharing with other teams.**
- **Don't move the external camera.**

## 1. Update rwr_system

The laptop keeps a plain copy in `~/rwr_humble_ws/src/rwr_system`, stamped with `CODE_VERSION` and file
fingerprints in `CODE_MANIFEST`.

First check for local edits that the update would overwrite:
```bash
cd ~/rwr_humble_ws/src/rwr_system
[ -f CODE_MANIFEST ] && md5sum -c --quiet CODE_MANIFEST 2>&1 | grep -v ': OK' | head
cat CODE_VERSION
```
If files show up as modified, **stop and ask the operator** before overwriting. Back them up first:
```bash
tar czf ~/rwr_system_local_edits_$(date +%F_%H%M).tgz -C ~/rwr_humble_ws/src rwr_system
```

Download the branch and sync it over the copy. Use `ben/rollout-eval`, or `lorenzo/task2-merge` once PR #3 is
merged: https://github.com/SRLEvolve/rwr_system/pull/3.
```bash
BR=ben/rollout-eval
SHA=$(curl -fsSL https://api.github.com/repos/SRLEvolve/rwr_system/commits/$BR | python3 -c 'import json,sys; print(json.load(sys.stdin)["sha"])')
TMP=$(mktemp -d) && curl -fsSL https://codeload.github.com/SRLEvolve/rwr_system/tar.gz/$SHA | tar xz -C "$TMP"
rsync -a --delete --exclude CODE_VERSION --exclude CODE_VERSION.diff --exclude CODE_MANIFEST \
  --exclude __pycache__ --exclude '*.egg-info' "$TMP"/rwr_system-*/ ~/rwr_humble_ws/src/rwr_system/
cd ~/rwr_humble_ws/src/rwr_system
printf 'repo: rwr_system\ncommit: %s\nbranch: %s\nsynced: %s\nuncommitted: 0 files\n' "$SHA" "$BR" "$(date -u +%FT%TZ)" > CODE_VERSION
: > CODE_VERSION.diff
find . -type f ! -name CODE_MANIFEST ! -name 'CODE_VERSION*' ! -path '*/__pycache__/*' ! -path '*.egg-info/*' ! -path './.pytest_cache/*' -print0 | sort -z | xargs -0 md5sum > CODE_MANIFEST
rm -rf "$TMP"; ls experiments/rollout_eval.py && head -3 CODE_VERSION
```
Writing `CODE_VERSION` and `CODE_MANIFEST` makes this look like a normal `tools/station.sh code` sync, so the team's
tools won't flag the new files as laptop edits.

`~/rwr_humble_ws/rwr_il` doesn't need updating: its `main` is the laptop state (`lorenzo/laptop-fixes`).

## 2. Install and build

```bash
cd ~/rwr_humble_ws
pixi run pip install -c .pip-constraints.txt textual
pixi run colcon build --symlink-install --cmake-args -DBUILD_TESTING=OFF
pixi run ros2 pkg executables experiments | grep rollout_eval      # -> experiments rollout_eval.py
pixi run python -c "import textual, huggingface_hub; print('textual', textual.__version__)"
```

## 3. Checks

Report each result to the operator.

**1. Hugging Face login.** Policies are listed from, and recordings uploaded to, `RWR-EVOLVE`.
```bash
pixi run python -c "from huggingface_hub import whoami; w=whoami(); print(w['name'], [o['name'] for o in w['orgs']])"
```
- Must work, and must list `RWR-EVOLVE`.
- If not, the app still works with the policies already in `~/rwr_humble_ws/runs/`, but recordings then stay on
  the laptop (tell the operator).
- Don't log in yourself.

**2. Internet:** `curl -sI https://huggingface.co | head -1` (needed for the HF policy list and uploads).

**3. Disk:** `df -h ~`.
- Recording stops below 15 GB free.
- Each rollout is 0.3–1 GB before upload; the local copy is deleted once the upload is confirmed.

**4. Policies on disk:** `ls ~/rwr_humble_ws/runs/*/checkpoints/`. HF runs are downloaded when picked in the app.

**5. Hand: where does the ORCA hand controller run?**
- If the hand's USB is plugged into **this laptop**, check that the port is accessible:
  ```bash
  ls -l /dev/ttyACM* /dev/serial/by-id/ 2>/dev/null
  cat /etc/udev/rules.d/80-orca-hand.rules 2>/dev/null
  ```
  The port must be readable and writable by `evolve`, e.g. mode `0666` via that udev rule. Then the app needs
  `--hand laptop`.
- If the hand runs from another computer (`mac_hand.sh`), use the default (`--hand mac`).

**6. Cameras:** both OAK-D cameras connected (`lsusb | grep -i 03e7`), and no other launch holding them
(`pgrep -af "ros2 launch"` should be empty).

**7. t2wm world-model students** (`wm_student_*`: `t2wm.json` + `checkpoints/student.pth`; loaded by
`experiments/t2wm_policy.py` instead of srl_il):
- They need CUDA. DINOv2-L on the CPU is far too slow for 10 Hz, and every action would be discarded:
  ```bash
  pixi run python -c "import torch; print(torch.cuda.is_available())"
  ```
- The DINOv2 encoder weights (`timm/vit_large_patch14_reg4_dinov2.lvd142m`, about 1.2 GB) are downloaded on first
  use. Fetch them ahead of time:
  ```bash
  pixi run python -c "import timm; timm.create_model('vit_large_patch14_reg4_dinov2.lvd142m', pretrained=True)"
  ```
- Load test on real weights, no ROS. Pick the run in the app first, so it is downloaded:
  ```bash
  pixi run python -c "
  import sys, numpy as np, torch; sys.path.insert(0, 'src/rwr_system/experiments'); import t2wm_policy as t
  p = t.T2wmPolicy('runs/wm_student_tch_v2/checkpoints/student.pth', colour='red')
  o = {'side_view_images': torch.rand(1,3,224,224), 'wrist_view_images': torch.rand(1,3,224,224),
       'qpos_arm': torch.tensor([[0.45,0,0.35,0.98,0,0.2,0]]), 'qpos_hand': torch.zeros(1,17)}
  import time; p.predict_action(o); t0=time.time(); [p.predict_action(o) for _ in range(10)]
  print('ms/step', (time.time()-t0)*100)"
  ```
  Under about 60 ms per step is fine; the node needs the whole tick under 200 ms.
- Students trained only in the sim act in the sim frame. The node converts with the fitted offsets (arm about
  -0.7/-7.0/-14.7 mm, finger-flex bias) and logs `frame=sim offset_xyz=...` at startup.
  - `--launch-arg t2wm_frame:=real` turns the offsets off.
- They take the cube colour as input. Set it in the app (setup field, `c` between rollouts) and make sure it matches
  the cube on the table.

**8. UI smoke test, no ROS or robot:**
```bash
pixi run python -c "
import sys; sys.path.insert(0, 'src/rwr_system/experiments'); import rollout_eval as r
print(len(r.find_policies(r.Path('runs').resolve(), r.Path('data/deployments').resolve())), 'local checkpoints')
try: print(len(r.hf_list('RWR-EVOLVE/task2')), 'runs on HF')
except Exception as e: print('HF list failed:', type(e).__name__, e)"
```
The operator can try the full UI with `--mock`.

## 4. Hand over to the operator

Robot bring-up is done by the operator; for reference, see the Task 2 README §3:
- Franka Desk: unlock the joints, Activate FCI.
- `~/rwr_humble_ws/restart_arm.sh` → `ARM UNDER CONTROL`.
- Hand powered.

The short way is `~/rwr_humble_ws/rollout.sh` (a symlink to `experiments/scripts/rollout.sh`; create it with
`ln -sfn src/rwr_system/experiments/scripts/rollout.sh ~/rwr_humble_ws/rollout.sh` if missing). It picks `--hand`
from the USB, checks cameras, stray launches, disk and FCI, and passes any extra options to the app
(`./rollout.sh --mock`, `./rollout.sh --rollouts 20 --task "blue cube, left"`). The app shows a Franka line and
refuses live rollouts unless the arm is under control.

Or give them these commands, adding `--hand laptop` if check 5 says so:
```bash
cd ~/rwr_humble_ws && pixi shell
ros2 run experiments rollout_eval.py --mock                                  # optional: try the UI
ros2 run experiments rollout_eval.py --rollouts 10 --task "red cube, centre"
```

How the app works:
1. **Pick a policy.** Local and HF runs are listed (`wm_student_*` are t2wm students); `a` shows every checkpoint,
   `s` changes the sort.
2. **Set up the session:** rollouts, auto-stop time, **cube colour**, task, and **Preview** (on for the first run: computes and
   records actions without moving the robot). Live mode asks for confirmation that someone is at the e-stop.
3. **Rollouts:** **Enter** starts one. **Space** or **Esc** stops it; it also stops itself after the auto-stop time.
4. **Label it:** `0` fail, `1` grasped, `2` lifted, `3` placed. `n` adds a note first; `d` discards the rollout
   (recording deleted, not counted).
5. **Cube colour:** `c` cycles red → blue → yellow between rollouts. The colour is sent to the policy and stored
   with each rollout.
6. **More or next:** `+` adds 5 more rollouts. `b` stops the launch and goes back to the list for the next policy;
   this also uploads the session log. `ctrl+q` quits (and stops the launch).
7. **Lab eval (shift+E on the policy list):** one keypress runs the lab protocol for the selected policy: 6 recorded
   rollouts of 30 s back to back, 5 s apart (`--eval-rollouts`, `--eval-duration`, `--eval-gap`). There is no setup
   dialog, e-stop confirmation or labelling. It uses the last settings (colour, task, hand, preview) and saves every
   rollout with outcome `unlabeled`, to score later. The Franka check still applies. **Space** or **Esc** stops the
   running rollout (it is kept) and aborts the rest; Enter then continues by hand.
   Shift+E also works on the rollout screen: it restarts the launch and runs a fresh lab eval of the same policy
   with that session's settings (colour, preview, hand, task). `h` there switches the arm return too.
   **Arm return (optional, `h` on the policy list cycles off / start / saved, or `--eval-return start|saved`):**
   `start` remembers the arm pose when the eval starts and moves back there before every later rollout. `saved`
   uses the teleop's saved home (`~/.config/rwr/arm_home_right.json`, Shift+H in the teleop; `--home-file`) and
   moves there before the first rollout too. The arm moves in a straight line at about 5 cm/s (the node's
   `init_arm`, live only), then the gap starts. If the arm gets no closer for 5 s (blocked), the eval stops. The hand
   carries the cube home; once the arm is there, the hand opens to its pose at the eval start (taken as open) and
   the cube drops there, then the gap starts. If the return aborts, the hand stays closed. Space/Esc also stops the
   return.

## Where things end up (for checking and debugging)

| What | Where |
|---|---|
| Episodes: cameras, robot state and commands, policy outputs, notes with metadata and labels, step log | `~/rwr_humble_ws/data/deployments/policy_<run>-<ckpt>/<time>.{h5,notes.json,policy_steps.hdf5}` |
| Session log, one JSON line per rollout | same folder, `eval_<session>.jsonl` |
| HF upload (episodes, labels, session log) | dataset `RWR-EVOLVE/policy-deployments` (gated); log: `~/rwr_humble_ws/data/deployments/upload.log` |
| Launch output (policy node, cameras, logger) | `~/rwr_humble_ws/logs/rollout_eval/<session>_<dataset>.log` |

## Troubleshooting

| Symptom | Look at / fix |
|---|---|
| Box stays "LOADING…" | Launch log: checkpoint or config load error, or `config.yaml` missing next to the checkpoint. t2wm: the first start downloads the DINOv2 weights (internet needed) |
| t2wm: "Policy output paused: … age" all the time | Inference too slow: no CUDA, or the GPU is busy (check 7) |
| "LAUNCH EXITED" | Launch log. Cameras busy: another launch is still running (`pgrep -af "ros2 launch"`) |
| Enter does nothing / "did not start" | Policy node refused: a pending recording (save or discard it) or a failed arm init. See the launch log |
| Outcome dialog says "NOT recorded" | Disk under 15 GB, or the logger node failed: launch log and `df -h ~` |
| "HF unavailable" in the list | No internet or no HF login: only local runs are listed, recordings stay local |
| Arm doesn't move in live mode | Controller not running (`restart_arm.sh`, operator only), or FCI off in Desk |
| Hand doesn't move | Hand controller: `--hand laptop` needs USB access (check 5); with `--hand mac` the other computer must run `mac_hand.sh` |
