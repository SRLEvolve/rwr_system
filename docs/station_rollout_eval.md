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

**7. UI smoke test, no ROS or robot:**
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

Give them these commands, adding `--hand laptop` if check 5 says so:
```bash
cd ~/rwr_humble_ws && pixi shell
ros2 run experiments rollout_eval.py --mock                                  # optional: try the UI
ros2 run experiments rollout_eval.py --rollouts 10 --task "red cube, centre"
```

How the app works:
1. **Pick a policy.** Local and HF runs are listed; `a` shows every checkpoint.
2. **Set up the session:** rollouts, auto-stop time, task, and **Preview** (on for the first run: computes and
   records actions without moving the robot). Live mode asks for confirmation that someone is at the e-stop.
3. **Rollouts:** **Enter** starts one. **Space** or **Esc** stops it; it also stops itself after the auto-stop time.
4. **Label it:** `0` fail, `1` grasped, `2` lifted, `3` placed. `n` adds a note first; `d` discards the rollout
   (recording deleted, not counted).
5. **More or next:** `+` adds 5 more rollouts. `b` stops the launch and goes back to the list for the next policy;
   this also uploads the session log. `ctrl+q` quits (and stops the launch).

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
| Box stays "LOADING…" | Launch log: checkpoint or config load error, or `config.yaml` missing next to the checkpoint |
| "LAUNCH EXITED" | Launch log. Cameras busy: another launch is still running (`pgrep -af "ros2 launch"`) |
| Enter does nothing / "did not start" | Policy node refused: a pending recording (save or discard it) or a failed arm init. See the launch log |
| Outcome dialog says "NOT recorded" | Disk under 15 GB, or the logger node failed: launch log and `df -h ~` |
| "HF unavailable" in the list | No internet or no HF login: only local runs are listed, recordings stay local |
| Arm doesn't move in live mode | Controller not running (`restart_arm.sh`, operator only), or FCI off in Desk |
| Hand doesn't move | Hand controller: `--hand laptop` needs USB access (check 5); with `--hand mac` the other computer must run `mac_hand.sh` |
