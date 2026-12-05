#!/usr/bin/env python3
"""Rollout evaluation on the real robot: pick a policy, run N recorded rollouts, label each one.

    ros2 run experiments rollout_eval.py            # in `pixi shell` on the station laptop
    ros2 run experiments rollout_eval.py --mock     # UI dry run: no ROS, no robot

The app starts `run_policy_inference.launch.py` for the chosen checkpoint (cameras, logger, policy node) and drives
it through /model_inference_command. Recording is the existing deployment recording: every start..stop is one
episode in ~/rwr_humble_ws/data/deployments/policy_<run>-<ckpt>/ with both cameras, Franka and ORCA state and
commands, raw policy outputs, the 10 Hz policy step log and the run metadata (README section 7).
On top of that, each rollout gets an outcome label (fail / grasped / lifted / placed + note). The label is
  - appended to the episode's notes.json (travels with the episode to Brev / HF), and
  - written as one line in eval_<session>.jsonl next to the episodes (one file per session, so `station.sh
    to-brev` never overwrites an older one).

  The session log is also uploaded to the HF dataset (default RWR-EVOLVE/policy-deployments) when the session ends.

Policies: every runs/<run>/checkpoints/*.pth on the laptop, plus every run in the HF model repo (default
RWR-EVOLVE/task2, same <run>/config.yaml + <run>/checkpoints/*.pth layout). An HF run is downloaded into runs/ when
you pick it. Without internet or an HF login (`hf auth login`), only the local runs are listed; send those from your
own laptop with `tools/station.sh policy <run>`.
t2wm world-model students (t2wm.json + checkpoints/student.pth) run through t2wm_policy.py; they take the cube
colour as input (setup field, `c` between rollouts).
Policies are evaluated one at a time; going back to the list stops the launch (cameras and model are released).

Lab eval (shift+E on the policy list): one keypress runs the lab protocol for the selected policy, 6 recorded rollouts
of 30 s back to back (--eval-rollouts, --eval-duration, --eval-gap s between them). Nothing is asked: there is no
setup dialog and no labelling, every rollout is saved with outcome "unlabeled" (score them later). It uses the last
settings (colour, task, hand, preview). space / esc stops the running rollout and aborts the rest of the eval.
Optional arm return (h on the policy list cycles it, --eval-return sets the default; live only, the hand is not moved):
  start: the arm pose when the eval starts is remembered; before every later rollout the arm moves back there.
  saved: the teleop's saved home (~/.config/rwr/arm_home_<side>.json, shift+H in the teleop); the arm moves there
         before the first rollout too.
The motion is the node's init_arm (straight line, ~5 cm/s). At the home the hand opens to its pose at the eval
start (drops the cube), then the gap starts.
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")   # tqdm on stderr would garble the TUI

try:
    from rich.markup import escape
    from rich.text import Text
    from textual import on
    from textual.app import App, ComposeResult
    from textual.binding import Binding
    from textual.containers import Grid, Horizontal, Vertical, VerticalScroll
    from textual.screen import ModalScreen, Screen
    from textual.widgets import (Button, DataTable, Footer, Header, Input, Label, LoadingIndicator, RichLog, Static,
                                 Switch)
except ImportError:
    sys.exit("rollout_eval needs textual:  cd ~/rwr_humble_ws && pixi run pip install textual")

STAGES = [  # outcome ladder for cube sorting; the last one is a success
    ("0", "fail", "nothing useful / never grasped"),
    ("1", "grasped", "cube in the hand, not lifted"),
    ("2", "lifted", "lifted, not placed in the right bin"),
    ("3", "placed", "placed in the correct bin (success)"),
]
SUCCESS = "placed"
COLOURS = ("red", "blue", "yellow")
SAVE_TIMEOUT_S = 30.0
# Franka check: the same signal restart_arm.sh uses for "ARM UNDER CONTROL" (robot_mode == MOVE), read from the
# NUC's state broadcaster (~30 Hz). Live rollouts and arm init are refused unless the arm is under control.
FRANKA_STATE_TOPIC = "/paco/franka_robot_state_broadcaster/robot_state"
FRANKA_STATE_TIMEOUT_S = 1.0
FRANKA_MODE_MOVE = 2
FRANKA_MODES = {
    0: "other: check Desk, then restart_arm.sh",
    1: "idle: controller not running, run restart_arm.sh",
    3: "guiding (hand-guiding buttons pressed)",
    4: "Reflex: guide the arm to a free pose (wrist buttons), then restart_arm.sh",
    5: "user stop pressed: release it, then restart_arm.sh",
    6: "automatic error recovery in progress",
}


def now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read_stamp(path):
    try:
        return dict(l.split(": ", 1) for l in Path(path).read_text().splitlines() if ": " in l)
    except OSError:
        return {}


# ----------------------------------------------------------------------------------------------- policies on disk
@dataclass
class Policy:
    run: str
    ckpt: Path
    has_config: bool
    trained_commit: str
    mtime: float
    size_mb: float
    dataset: str = ""
    past: dict = field(default_factory=dict)   # outcome -> count, from eval_*.jsonl still on the laptop
    kind: str = "rwr_il"                       # "t2wm": a world-model student (t2wm.json, see t2wm_policy.py)
    local: bool = True                         # checkpoint is on disk
    hf_files: list = field(default_factory=list)   # files to fetch from the HF repo (only when not local)

    @property
    def name(self):
        return f"{self.run}/{self.ckpt.stem}"


def hf_list(repo):
    """{run: {"ckpts": {name: bytes}, "extra": [config/CODE_VERSION files]}} for <run>/checkpoints/*.pth in repo."""
    from huggingface_hub import HfApi
    runs = {}
    for s in HfApi().model_info(repo, files_metadata=True).siblings or []:
        parts = s.rfilename.split("/")
        if len(parts) == 3 and parts[1] == "checkpoints" and parts[2].endswith(".pth"):
            runs.setdefault(parts[0], {"ckpts": {}, "extra": []})["ckpts"][parts[2]] = s.size or 0
        elif len(parts) == 2 and (parts[1].startswith("config") and parts[1].endswith(".yaml")
                                  or parts[1].startswith("CODE_VERSION") or parts[1] in ("t2wm.json", "meta.json")):
            runs.setdefault(parts[0], {"ckpts": {}, "extra": []})["extra"].append(s.rfilename)
    return {r: v for r, v in runs.items() if v["ckpts"]}


def hf_download(repo, policy, runs_root):
    from huggingface_hub import snapshot_download
    snapshot_download(repo, allow_patterns=policy.hf_files, local_dir=str(runs_root))
    if not policy.ckpt.exists():
        raise FileNotFoundError(policy.ckpt)


def hf_upload_eval(repo, session):
    from huggingface_hub import HfApi
    HfApi().upload_file(path_or_fileobj=str(session.path), repo_id=repo, repo_type="dataset",
                        path_in_repo=f"{session.policy.dataset}/{session.path.name}",
                        commit_message=f"Rollout eval {session.policy.name}: {session.path.name}")


def load_saved_home(path):
    """([x, y, z, qx, qy, qz, qw], frame) from the teleop's saved home json (position, quaternion_xyzw, frame_id)."""
    d = json.loads(Path(path).expanduser().read_text())
    pos, quat = [float(v) for v in d["position"]], [float(v) for v in d["quaternion_xyzw"]]
    n = sum(v * v for v in quat) ** 0.5
    if len(pos) != 3 or len(quat) != 4 or n < 1e-6:
        raise ValueError(f"bad pose in {path}")
    return pos + [v / n for v in quat], str(d.get("frame_id", "world")).lower()


def dataset_name(run, ckpt):
    return f"policy_{run}-{Path(ckpt).stem}"   # same default as run_policy_inference.launch.py


def past_outcomes(dataset_dir):
    counts = {}
    for f in sorted(Path(dataset_dir).glob("eval_*.jsonl")):
        for line in f.read_text().splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("counted"):
                counts[rec["outcome"]] = counts.get(rec["outcome"], 0) + 1
    return counts


def find_policies(runs_root, deployments, hf_runs=None, all_ckpts=False, sort="name"):
    """Local checkpoints, plus HF ones that aren't on disk (best_model.pth only unless all_ckpts)."""
    out = []
    for ckpt in sorted(Path(runs_root).glob("*/checkpoints/*.pth")):
        run_dir = ckpt.parent.parent
        p = Policy(
            run=run_dir.name, ckpt=ckpt,
            has_config=(run_dir / "config.yaml").exists() or (ckpt.parent / "config.yaml").exists()
            or (run_dir / "t2wm.json").exists() or (run_dir / "meta.json").exists(),
            trained_commit=read_stamp(run_dir / "CODE_VERSION").get("commit", "")[:7],
            mtime=ckpt.stat().st_mtime, size_mb=ckpt.stat().st_size / 1e6,
            dataset=dataset_name(run_dir.name, ckpt),
            kind="meta" if (run_dir / "meta.json").exists() else "t2wm" if (run_dir / "t2wm.json").exists()
            else "rwr_il")
        p.past = past_outcomes(Path(deployments) / p.dataset)
        out.append(p)
    out.sort(key=lambda p: (-p.mtime, p.name))
    have = {(p.run, p.ckpt.name) for p in out}
    remote = []
    for run, v in sorted((hf_runs or {}).items()):
        for name, size in sorted(v["ckpts"].items()):
            if (run, name) in have:
                continue
            ckpt = Path(runs_root) / run / "checkpoints" / name
            t2wm = any(f.endswith("/t2wm.json") for f in v["extra"])
            meta = any(f.endswith("/meta.json") for f in v["extra"])   # meta policy: every variant is listed
            if not (all_ckpts or name == "best_model.pth" or t2wm or meta):
                continue
            p = Policy(run=run, ckpt=ckpt, has_config=t2wm or meta or any(f.endswith("/config.yaml") for f in v["extra"]),
                       trained_commit="", mtime=0.0, size_mb=size / 1e6, dataset=dataset_name(run, ckpt),
                       kind="meta" if meta else "t2wm" if t2wm else "rwr_il", local=False,
                       hf_files=[*v["extra"], f"{run}/checkpoints/{name}"])
            p.past = past_outcomes(Path(deployments) / p.dataset)
            remote.append(p)
    out += remote
    if sort == "name":
        out.sort(key=lambda p: (p.run.lower(), p.ckpt.name != "best_model.pth", p.ckpt.name, not p.local))
    return out


# ------------------------------------------------------------------------------------- the robot side (ROS / mock)
class RosBridge:
    """Publishes /model_inference_command, follows /policy_inference/state, adds notes to the saved episode."""

    def __init__(self):
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
        from rcl_interfaces.srv import SetParametersAtomically
        from std_msgs.msg import String
        self._rclpy, self._String = rclpy, String
        self._P, self._PT, self._PV, self._Srv = Parameter, ParameterType, ParameterValue, SetParametersAtomically
        rclpy.init()
        self.node = Node("rollout_eval")
        self.lock = threading.Lock()
        self.reset()
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = self.node.create_publisher(String, "/model_inference_command", 10)
        self.node.create_subscription(String, "/policy_inference/state", self._on_state, latched)
        self.note_client = self.node.create_client(SetParametersAtomically, "/demo_logger/add_note")
        self._franka, self._franka_error = None, None    # (monotonic receive time, robot_mode, [active errors])
        try:
            from franka_msgs.msg import FrankaState
            self.node.create_subscription(FrankaState, FRANKA_STATE_TOPIC, self._on_franka, 10)
        except ImportError:
            self._franka_error = "franka_msgs not installed: cannot check the arm"
        threading.Thread(target=rclpy.spin, args=(self.node,), daemon=True).start()

    def reset(self):
        with self.lock:
            self._state = {"state": "unknown", "detail": "waiting for the policy node (model loading)"}

    def _on_state(self, msg):
        try:
            state = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        with self.lock:
            self._state = state

    @property
    def state(self):
        with self.lock:
            return dict(self._state)

    def _on_franka(self, msg):
        errors = [name for name in type(msg.current_errors).get_fields_and_field_types()
                  if getattr(msg.current_errors, name) is True]
        with self.lock:
            self._franka = (time.monotonic(), int(msg.robot_mode), errors)

    def franka(self):
        """(ok, text): ok when the arm is under control (MOVE mode, no active errors, state is recent)."""
        if self._franka_error:
            return False, self._franka_error
        with self.lock:
            f = self._franka
        if f is None:
            return False, "no arm state yet: controller not running? (restart_arm.sh)"
        stamp, mode, errors = f
        age = time.monotonic() - stamp
        if age > FRANKA_STATE_TIMEOUT_S:
            return False, f"no arm state for {age:.0f} s: controller stopped? (restart_arm.sh)"
        if errors:
            return False, "arm errors: " + ", ".join(errors[:3]) + (" …" if len(errors) > 3 else "")
        if mode != FRANKA_MODE_MOVE:
            return False, "arm " + FRANKA_MODES.get(mode, f"mode {mode}")
        return True, "under control"

    def send(self, command):
        self.pub.publish(self._String(data=command))

    def add_note(self, text, done):
        """done(ok: bool, message: str) is called from the ROS thread."""
        if not self.note_client.service_is_ready():
            done(False, "/demo_logger/add_note not available")
            return
        value = self._PV(type=self._PT.PARAMETER_STRING, string_value=text[:8000])
        fut = self.note_client.call_async(self._Srv.Request(parameters=[self._P(name="note", value=value)]))
        fut.add_done_callback(lambda f: done(bool(f.result() and f.result().result.successful),
                                             f.result().result.reason if f.result() else "no response"))

    def shutdown(self):
        self.node.destroy_node()
        self._rclpy.try_shutdown()


class MockBridge:
    """Pretends to be the policy node, for trying the UI without a robot (--mock)."""

    def __init__(self, load_s=1.5):
        self.lock = threading.Lock()
        self.load_s = load_s
        self.reset()

    def reset(self):
        with self.lock:
            self._state = {"state": "unknown", "detail": "waiting for the policy node (model loading)"}
            self._ready_at = time.monotonic() + self.load_s

    @property
    def state(self):
        with self.lock:
            if self._state["state"] == "unknown" and time.monotonic() > self._ready_at:
                self._state = {"state": "idle", "detail": "Ready", "recording": True, "last_saved": None,
                               "colour": None}
            return dict(self._state)

    def send(self, command):
        with self.lock:
            s = self._state
            if command == "start" and s["state"] == "idle":
                s.update(state="running", detail="Policy running (recording)")
            elif command == "stop" and s["state"] == "running":
                s.update(state="pending", detail="Run stopped after 123 steps")
            elif command == "save" and s["state"] == "pending":
                s.update(state="idle", detail="Ready", last_saved=datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
            elif command == "discard" and s["state"] in ("pending", "running"):
                s.update(state="idle", detail="Ready")
            elif command.startswith("colour:") and s["state"] != "running":
                s["colour"] = command.split(":", 1)[1]
            elif command == "arm_home_here" and s["state"] == "idle":
                s["arm_home"] = [0.4, 0.0, 0.3, 0.0, 0.0, 0.0, 1.0]
            elif command.startswith("arm_home_pose:") and s["state"] == "idle":
                s["arm_home"] = [round(v, 4) for v in json.loads(command.split(":", 1)[1])["pose"]]
            elif command in ("init_arm", "init_arm_release") and s["state"] == "idle" and s.get("arm_home"):
                s["arm_init"] = "moving"
                threading.Timer(self.load_s, lambda: self._state.update(arm_init=None)).start()
            if command == "stop" and s.get("arm_init") == "moving":
                s["arm_init"] = "failed"

    def franka(self):
        return True, "under control (mock)"

    def add_note(self, text, done):
        done(True, "mock note saved")

    def shutdown(self):
        pass


class Launch:
    """`ros2 launch experiments run_policy_inference.launch.py` in its own process group, output kept in memory
    (for the log pane) and in a log file."""

    def __init__(self, args, logfile, mock=False):
        self.lines = deque(maxlen=2000)
        self.new_lines = deque()
        self.cmd = ["ros2", "launch", "--noninteractive", "experiments", "run_policy_inference.launch.py", *args]
        self.logfile = Path(logfile)
        self.mock = mock
        self.proc = None

    def start(self):
        self.logfile.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.logfile, "a", buffering=1)
        self._emit(f"$ {' '.join(self.cmd)}")
        if self.mock:
            self._emit("[mock] no processes are started")
            return
        env = dict(os.environ, PYTHONUNBUFFERED="1", RCUTILS_COLORIZED_OUTPUT="0")
        self.proc = subprocess.Popen(self.cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                     text=True, bufsize=1, env=env, start_new_session=True)
        threading.Thread(target=self._read, daemon=True).start()

    def _emit(self, line):
        self.lines.append(line)
        self.new_lines.append(line)
        self._log.write(line + "\n")

    def _read(self):
        with self._log, self.proc.stdout:
            for line in self.proc.stdout:
                self._emit(line.rstrip("\n"))
            self._emit(f"[launch exited with code {self.proc.wait()}]")

    @property
    def alive(self):
        return self.mock or (self.proc is not None and self.proc.poll() is None)

    def stop(self, timeout=20.0):
        """Let ROS shut down its nodes, then signal the process group if it hangs."""
        if self.proc is not None and self.proc.poll() is None:
            for sig, wait in ((signal.SIGINT, timeout), (signal.SIGTERM, 5.0), (signal.SIGKILL, 2.0)):
                try:
                    if sig == signal.SIGINT:
                        self.proc.send_signal(sig)
                    else:
                        os.killpg(self.proc.pid, sig)
                    self.proc.wait(wait)
                    break
                except subprocess.TimeoutExpired:
                    continue
                except ProcessLookupError:
                    break
        if self.mock and hasattr(self, "_log"):
            self._log.close()


# ------------------------------------------------------------------------------------------------------- session
@dataclass
class Settings:
    rollouts: int
    max_duration_s: float
    preview: bool
    task: str
    operator: str
    hand_on_laptop: bool
    extra_args: list
    colour: str = "red"
    auto: bool = False       # lab eval: start rollouts back to back, save each one unlabeled
    gap_s: float = 0.0       # lab eval: pause between rollouts
    return_home: str = "off"    # lab eval arm return: off / start (pose at the eval start) / saved (teleop home)
    home_pose: list = None      # return_home == "saved": [x, y, z, qx, qy, qz, qw]
    home_frame: str = ""


UNLABELED = "unlabeled"   # outcome of lab-eval rollouts (scored later)


class Session:
    def __init__(self, policy: Policy, settings: Settings, deployments: Path):
        self.policy, self.settings = policy, settings
        self.id = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.dir = Path(deployments) / policy.dataset
        self.path = self.dir / f"eval_{self.id}.jsonl"
        self.records = []

    @property
    def counted(self):
        return [r for r in self.records if r["counted"]]

    def summary(self):
        n = len(self.counted)
        reached = {name: sum(1 for r in self.counted if STAGE_INDEX.get(r["outcome"], -1) >= i)
                   for i, (_, name, _) in enumerate(STAGES)}
        return n, reached

    def write(self, rec):
        self.records.append(rec)
        self.dir.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def launch_args(self):
        s = self.settings
        hand_controller = "false"
        if s.hand_on_laptop:
            hand_controller = "feedback" if s.preview else "auto"
        args = [f"policy_ckpt_path:={self.policy.ckpt}", f"dataset_name:={self.policy.dataset}",
                f"preview:={'true' if s.preview else 'false'}", "enable_policy_runner:=false",
                f"enable_hand_controller:={hand_controller}"]
        args.append(f"cube_colour:={s.colour}")
        if s.auto and s.return_home != "off" and not s.preview:
            args.append("allow_arm_init:=true")
        if s.task:
            args.append(f"task:={s.task}")
        return args + list(s.extra_args)


STAGE_INDEX = {name: i for i, (_, name, _) in enumerate(STAGES)}


# ---------------------------------------------------------------------------------------------------------- UI
CSS = """
#policies { height: 1fr; }
#hint { padding: 0 1; color: $text-muted; }
SetupScreen, OutcomeScreen, ConfirmScreen, BusyScreen { align: center middle; }
BusyScreen LoadingIndicator { height: 3; }
.dialog { width: 84; height: auto; max-height: 95%; border: thick $primary; background: $surface; padding: 1 2; }
.dialog Label.title { text-style: bold; margin-bottom: 1; }
.dialog .row { height: auto; margin-bottom: 1; }
.dialog .row Label { width: 26; padding-top: 1; }
.dialog .row Input { width: 1fr; }
.dialog .buttons { height: auto; align-horizontal: right; }
.dialog Button { margin-left: 2; }
#warn { color: $warning; height: auto; margin-bottom: 1; }
#run-left { width: 46; padding: 0 1; }
#state { height: 5; content-align: center middle; text-style: bold; border: round $primary; }
#state.running { background: $error 40%; }
#state.idle { background: $success 25%; }
#state.pending { background: $warning 35%; }
#info { height: auto; margin-top: 1; }
#results { height: 1fr; margin-top: 1; }
#log { border: round $panel; }
.stage { width: 1fr; }
"""


class ConfirmScreen(ModalScreen[bool]):
    BINDINGS = [Binding("y", "answer(True)", "yes"), Binding("n,escape", "answer(False)", "no")]

    def __init__(self, question):
        super().__init__()
        self.question = question

    def compose(self):
        with Vertical(classes="dialog"):
            yield Label(self.question, classes="title")
            with Horizontal(classes="buttons"):
                yield Button("No (n)", id="no")
                yield Button("Yes (y)", id="yes", variant="error")

    def action_answer(self, value):
        self.dismiss(value)

    @on(Button.Pressed)
    def pressed(self, ev):
        self.dismiss(ev.button.id == "yes")


class BusyScreen(ModalScreen):
    """Runs fn() in a thread with a spinner; dismisses with None on success or the exception."""

    def __init__(self, message, fn):
        super().__init__()
        self.message, self.fn = message, fn

    def compose(self):
        with Vertical(classes="dialog"):
            yield Label(self.message, classes="title")
            yield LoadingIndicator()

    def on_mount(self):
        def work():
            try:
                self.fn()
                err = None
            except Exception as e:   # shown to the operator
                err = e
            self.app.call_from_thread(self.dismiss, err)
        threading.Thread(target=work, daemon=True).start()


class SetupScreen(ModalScreen):
    """Session settings for one policy. Returns Settings or None."""
    BINDINGS = [Binding("escape", "cancel", "back")]

    def __init__(self, policy: Policy, defaults: Settings):
        super().__init__()
        self.policy, self.d = policy, defaults

    def compose(self):
        d = self.d
        with Vertical(classes="dialog"):
            yield Label(f"Evaluate {self.policy.name}", classes="title")
            if not self.policy.has_config:
                yield Static("No config.yaml next to this checkpoint: the policy node will fail to load it.", id="warn")
            for label, wid, value in (("Rollouts", "rollouts", str(d.rollouts)),
                                      ("Auto-stop after s (0=off)", "maxdur", f"{d.max_duration_s:g}"),
                                      ("Cube colour (red/blue/yellow)", "colour", d.colour),
                                      ("Task / conditions", "task", d.task),
                                      ("Operator", "operator", d.operator)):
                with Horizontal(classes="row"):
                    yield Label(label)
                    yield Input(value, id=wid, type="integer" if wid == "rollouts" else
                                "number" if wid == "maxdur" else "text")
            with Horizontal(classes="row"):
                yield Label("Preview (arm does not move)")
                yield Switch(d.preview, id="preview")
            with Horizontal(classes="row"):
                yield Label("Hand on the laptop")
                yield Switch(d.hand_on_laptop, id="hand")
            yield Static("", id="warn2")
            with Horizontal(classes="buttons"):
                yield Button("Back", id="back")
                yield Button("Launch", id="go", variant="primary")

    def on_mount(self):
        self.query_one("#rollouts", Input).focus()
        self._update_warning()

    @on(Switch.Changed)
    def _update_warning(self, *_):
        live = not self.query_one("#preview", Switch).value
        self.query_one("#warn2", Static).update(
            "[b red]LIVE: the arm and hand will move. Someone must be at the e-stop.[/]" if live else
            "[green]Preview: actions are computed and recorded but not sent to the robot.[/]")

    def action_cancel(self):
        self.dismiss(None)

    @on(Input.Submitted)
    def _submitted(self, _):
        self._go()

    @on(Button.Pressed)
    def pressed(self, ev):
        self._go() if ev.button.id == "go" else self.dismiss(None)

    def _go(self):
        try:
            n = int(self.query_one("#rollouts", Input).value)
            maxdur = float(self.query_one("#maxdur", Input).value or 0)
            assert n > 0 and maxdur >= 0
        except (ValueError, AssertionError):
            self.notify("Rollouts must be > 0 and the auto-stop >= 0", severity="error")
            return
        colour = self.query_one("#colour", Input).value.strip().lower()
        if colour not in COLOURS:
            self.notify("Cube colour must be red, blue or yellow", severity="error")
            return
        s = Settings(rollouts=n, max_duration_s=maxdur, preview=self.query_one("#preview", Switch).value,
                     task=self.query_one("#task", Input).value.strip(),
                     operator=self.query_one("#operator", Input).value.strip(),
                     hand_on_laptop=self.query_one("#hand", Switch).value, extra_args=self.d.extra_args,
                     colour=colour)
        if s.preview:
            self.dismiss(s)
        else:
            ok, why = self.app.bridge.franka()
            if not ok:
                self.notify(f"Franka check failed, live run refused: {why}", severity="error", markup=False,
                            timeout=10)
                return
            def confirmed(ok):
                if ok:
                    self.dismiss(s)
            self.app.push_screen(ConfirmScreen("LIVE run: the robot will move. Is someone at the e-stop?"), confirmed)


class OutcomeScreen(ModalScreen):
    """Label a stopped rollout. Returns {"outcome": name | "discard", "note": str} or None (back)."""
    BINDINGS = [*(Binding(k, f"pick('{name}')", name, priority=True) for k, name, _ in STAGES),
                Binding("d", "pick('discard')", "discard", priority=True),
                Binding("n", "note", "note", priority=True)]

    def __init__(self, title, recorded):
        super().__init__()
        self.title_text, self.recorded = title, recorded

    def compose(self):
        with Vertical(classes="dialog"):
            yield Label(self.title_text, classes="title")
            if not self.recorded:
                yield Static("This run was NOT recorded (recording off or disk full). The label is still logged.",
                             id="warn")
            for key, name, desc in STAGES:
                yield Button(f"{key} · {name}: {desc}", id=f"o-{name}", classes="stage",
                             variant="success" if name == SUCCESS else "default")
            yield Button("d · discard: delete the recording, the rollout does not count", id="o-discard",
                         classes="stage", variant="error")
            yield Label("Note (optional): press n, type, Enter; then pick the outcome")
            yield Input(placeholder="e.g. cube red, far left; grasp slipped", id="note")

    def on_mount(self):
        self.query_one(f"#o-{SUCCESS}", Button).focus()

    def check_action(self, action, parameters):
        # while the note has focus, every key is text
        return self.focused is not self.query_one("#note", Input)

    def action_note(self):
        self.query_one("#note", Input).focus()

    def action_pick(self, outcome):
        if outcome == "discard":
            self.app.push_screen(ConfirmScreen("Delete this recording? The rollout will not count."),
                                 lambda ok: ok and self._done(outcome))
        else:
            self._done(outcome)

    def _done(self, outcome):
        self.dismiss({"outcome": outcome, "note": self.query_one("#note", Input).value.strip()})

    @on(Button.Pressed)
    def pressed(self, ev):
        self.action_pick(ev.button.id.removeprefix("o-"))

    @on(Input.Submitted)
    def submitted(self, _):
        self.query_one(f"#o-{SUCCESS}", Button).focus()
        self.notify("Note kept. Now pick the outcome: 0-3, or d to discard.")


class PolicyScreen(Screen):
    BINDINGS = [Binding("enter", "choose", "evaluate", priority=True),
                Binding("E", "lab_eval", "lab eval (shift+E)"), Binding("h", "toggle_return", "eval: return arm"),
                Binding("r", "refresh", "refresh"),
                Binding("a", "toggle_all", "all HF checkpoints"), Binding("s", "toggle_sort", "sort"),
                Binding("q", "app.quit", "quit")]

    def __init__(self):
        super().__init__()
        self.policies = []
        self.hf_runs = None          # None: not listed (yet)
        self.hf_status = "HF off" if self.app.opts.no_hf else "HF: listing…"
        self.all_ckpts = False
        self.sort = self.app.opts.sort

    def compose(self):
        yield Header()
        yield Static("", id="hint")
        yield DataTable(id="policies", cursor_type="row", zebra_stripes=True)
        yield Footer()

    def on_mount(self):
        t = self.query_one(DataTable)
        t.add_columns("run", "checkpoint", "size", "where", "trained @", "config", "past rollouts here")
        self.action_refresh()
        t.focus()

    def _hint(self):
        o = self.app.opts
        ret = {"off": "off", "start": "[b green]to the start pose[/]",
               "saved": "[b green]to the saved home (also before rollout 1)[/]"}[self.app.eval_return]
        self.query_one("#hint", Static).update(
            f"Local: {escape(str(self.app.runs_root))}  ·  {escape(self.hf_status)}  ·  without HF: "
            "[b]tools/station.sh policy <run>[/b] from your own laptop\n"
            f"shift+E = lab eval {o.eval_rollouts} x {o.eval_duration:g} s, colour [b]{self.app.defaults.colour}[/b], "
            f"{'PREVIEW' if self.app.defaults.preview else 'LIVE'}  ·  arm return between rollouts (h): {ret}")

    def action_toggle_return(self):
        self.app.cycle_eval_return()
        self._hint()

    def action_refresh(self):
        self.render_table()
        if not self.app.opts.no_hf:
            self.hf_status = f"HF {self.app.opts.hf_repo}: listing…"
            self._hint()

            def work():
                try:
                    runs, status = self.app.hf_lister(self.app.opts.hf_repo), None
                    status = f"HF {self.app.opts.hf_repo}: {len(runs)} runs"
                except Exception as e:
                    runs, status = None, f"HF unavailable ({type(e).__name__}; offline or no `hf auth login`?)"
                self.app.call_from_thread(self._hf_done, runs, status)
            threading.Thread(target=work, daemon=True).start()

    def _hf_done(self, runs, status):
        if runs is not None:
            self.hf_runs = runs
        self.hf_status = status
        self.render_table()

    def action_toggle_sort(self):
        self.sort = "newest" if self.sort == "name" else "name"
        self.notify(f"Sorted by {self.sort}")
        self.render_table()

    def action_toggle_all(self):
        self.all_ckpts = not self.all_ckpts
        self.render_table()

    def render_table(self):
        t = self.query_one(DataTable)
        row = t.cursor_row
        t.clear()
        self.policies = find_policies(self.app.runs_root, self.app.deployments, self.hf_runs, self.all_ckpts,
                                      self.sort)
        for i, p in enumerate(self.policies):
            n = sum(p.past.values())
            past = f"{n}: {p.past.get(SUCCESS, 0)} placed" if n else ""
            where = datetime.fromtimestamp(p.mtime).strftime("local %m-%d %H:%M") if p.local else Text("HF", "cyan")
            t.add_row(p.run, p.ckpt.name, f"{p.size_mb:.0f} MB", where, p.trained_commit or "",
                      Text("t2wm", "magenta") if p.kind == "t2wm" else
                      "ok" if p.has_config else Text("missing", "red"), past, key=str(i))
        if self.policies:
            t.move_cursor(row=min(row, len(self.policies) - 1))
        self._hint()

    def action_choose(self):
        if self.policies:
            self._with_local(self.policies[self.query_one(DataTable).cursor_row], self._setup)

    def action_lab_eval(self):
        """One keypress: the lab protocol (6 x 30 s) with the last settings, no dialogs, no labels."""
        if not self.policies:
            return
        s = self.app.lab_eval_settings(self.app.defaults)
        if s is None:
            return
        self._with_local(self.policies[self.query_one(DataTable).cursor_row],
                         lambda policy: self.app.start_session(policy, s, remember=False))

    def _with_local(self, policy, then):
        """then(policy), after downloading it from HF if it isn't on disk."""
        if policy.local:
            then(policy)
            return

        def downloaded(err):
            if err is not None:
                self.notify(f"Download failed: {type(err).__name__}: {err}", severity="error", markup=False,
                            timeout=15)
                return
            self.render_table()
            policy.local = True
            then(policy)
        self.app.push_screen(BusyScreen(
            f"Downloading {policy.name} ({policy.size_mb:.0f} MB) from {self.app.opts.hf_repo}…",
            lambda: self.app.hf_downloader(self.app.opts.hf_repo, policy, self.app.runs_root)), downloaded)

    def _setup(self, policy):
        self.app.push_screen(SetupScreen(policy, self.app.defaults),
                             lambda s: s and self.app.start_session(policy, s))


class RunScreen(Screen):
    BINDINGS = [
        Binding("enter", "start", "start rollout", priority=True),
        Binding("space,escape", "stop", "STOP", priority=True),
        Binding("c", "colour", "cube colour"),
        Binding("i", "init_arm", "init arm"),
        Binding("plus", "more", "+5 rollouts"),
        Binding("b", "back", "back to policies"),
        Binding("E", "lab_eval", "new lab eval (shift+E)"),
        Binding("h", "toggle_return", "eval: arm return"),
    ]

    def __init__(self, session: Session, launch: Launch, bridge):
        super().__init__()
        self.session, self.launch, self.bridge = session, launch, bridge
        self.started_at = None       # monotonic, while a rollout runs
        self.stop_reason = None
        self.labeling = False        # outcome dialog open
        self.awaiting_save = None    # (record, last_saved before, deadline) after "save"
        self.asked_leftover = False
        self.seen_running = False
        self.quiet_until = 0.0       # ignore a stale "pending" right after our own save/discard
        self.last_state = {}
        self.next_auto_at = 0.0      # lab eval: earliest time for the next automatic start
        self.auto_label = None       # lab eval: (save fn, deadline) until the node reports the stopped run
        # lab eval return: "capture" (remember the start pose), "go" (send init_arm), "moving" (wait), None
        s = session.settings
        self.home_phase = None if not s.auto or s.preview else \
            {"start": "capture", "saved": "set"}.get(s.return_home)
        self.home_deadline = 0.0
        self.home_sent_at = 0.0

    def compose(self):
        yield Header()
        with Horizontal():
            with Vertical(id="run-left"):
                yield Static("", id="state")
                yield Static("", id="info")
                yield DataTable(id="results", cursor_type="none", zebra_stripes=True)
            yield RichLog(id="log", max_lines=3000, wrap=False, markup=False)
        yield Footer()

    def on_mount(self):
        s, p = self.session.settings, self.session.policy
        self.app.sub_title = f"{p.name}  ·  {'PREVIEW' if s.preview else 'LIVE'}"
        self.query_one("#log", RichLog).can_focus = False
        t = self.query_one("#results", DataTable)
        t.add_columns("#", "outcome", "time", "note")
        self.set_interval(0.2, self.tick)

    # ----- periodic refresh
    def tick(self):
        log = self.query_one("#log", RichLog)
        while self.launch.new_lines:
            log.write(Text(self.launch.new_lines.popleft()))
        st = self.bridge.state
        self.last_state = st
        state = st.get("state", "unknown")
        if not self.launch.alive and state != "unknown":
            state = "dead"

        if self.started_at is not None:
            elapsed = time.monotonic() - self.started_at
            maxdur = self.session.settings.max_duration_s
            self.seen_running |= state == "running"
            if not self.seen_running and elapsed > 3.0:
                self.started_at = None
                self.notify(f"The policy node did not start: {st.get('detail', '')} (see log)", severity="error",
                            markup=False, timeout=10)
            elif self.seen_running and state != "running":   # stopped elsewhere (other window, topic pub)
                self._stopped("stopped outside this app")
            elif maxdur and elapsed >= maxdur:
                self.bridge.send("stop")
                self._stopped(f"auto-stop after {maxdur:g} s")
            elif not self.session.settings.preview and not (franka := self.bridge.franka())[0]:
                self.bridge.send("stop")
                self._stopped(f"franka: {franka[1]}")
                self.notify(f"Rollout stopped, {franka[1]}", severity="error", markup=False, timeout=15)

        if self.auto_label is not None and (state in ("pending", "idle", "dead") or
                                            time.monotonic() > self.auto_label[1]):
            fn, self.auto_label = self.auto_label[0], None
            fn()

        if self.awaiting_save is not None:
            rec, before, deadline = self.awaiting_save
            if st.get("last_saved") and st.get("last_saved") != before:
                self.awaiting_save = None
                rec["episode"] = st["last_saved"]
                self._commit(rec, note_to_episode=True)
            elif time.monotonic() > deadline:
                self.awaiting_save = None
                rec["episode"] = None
                rec["save_error"] = "no save confirmation within 30 s (see log)"
                self._commit(rec, note_to_episode=False)
                self.notify("Save not confirmed: label logged without an episode. Check the log.", severity="error",
                            timeout=15)

        if state == "pending" and self.started_at is None and not self.labeling and self.awaiting_save is None \
                and not self.asked_leftover and time.monotonic() > self.quiet_until:
            self.asked_leftover = True   # a recording left behind by a previous launch: not part of this session
            self.app.push_screen(ConfirmScreen(
                f"{st.get('detail', 'Unsaved recording')}. Keep it? (y = save, n = discard; not counted here)"),
                lambda keep: self.bridge.send("save" if keep else "discard"))

        s = self.session.settings
        between = s.auto and state == "idle" and self.started_at is None and not self.labeling \
            and self.awaiting_save is None and len(self.session.counted) < s.rollouts
        if between and self.home_phase is not None:
            self._home_step(st)
        elif between and time.monotonic() >= self.next_auto_at:
            self.action_start()
            if self.started_at is None:          # refused (franka): give up instead of retrying every tick
                self._abort_auto("could not start")

        self._render_state(state, st)

    def _home_step(self, st):
        """Lab eval return: remember the start pose, then before each later rollout move the arm back to it."""
        now, phase = time.monotonic(), self.home_phase
        if not (f := self.bridge.franka())[0]:
            self.bridge.send("stop")      # also aborts a running init_arm
            self._abort_auto(f"franka: {f[1]}")
        elif phase == "capture":
            if st.get("arm_home"):
                self.home_phase = None
                self.notify("Start pose remembered: the arm returns here between rollouts.", markup=False)
            elif not self.home_deadline:
                self.home_deadline = now + 10.0
            elif now > self.home_deadline:
                self._abort_auto("could not read the arm pose (old policy node? stale arm state?)")
            if self.home_phase == "capture" and now - self.home_sent_at > 1.0:
                self.home_sent_at = now
                self.bridge.send("arm_home_here")
        elif phase == "set":       # saved home: send it, then move there before rollout 1
            want = self.session.settings.home_pose
            have = st.get("arm_home")
            if have and len(have) == 7 and max(abs(a - b) for a, b in zip(have, want)) < 1e-3:
                self.home_phase = "go"
            elif not self.home_deadline:
                self.home_deadline = now + 10.0
            elif now > self.home_deadline:
                self._abort_auto("the policy node refused the saved home (see log)")
            if self.home_phase == "set" and now - self.home_sent_at > 1.0:
                self.home_sent_at = now
                self.bridge.send("arm_home_pose:" + json.dumps(
                    {"pose": list(want), "frame": self.session.settings.home_frame}))
        elif phase == "go":
            self.bridge.send("init_arm_release")     # carry the cube home, open the hand there
            self.home_phase, self.home_deadline = "moving", now + 5.0
            self.saw_moving = False
        elif phase == "moving":
            a = st.get("arm_init")
            self.saw_moving |= a == "moving"
            if a == "failed":
                self._abort_auto("the arm could not return to the start pose (see log)")
            elif self.saw_moving and a is None:
                self.home_phase = None
                self.next_auto_at = now + self.session.settings.gap_s
            elif not self.saw_moving and now > self.home_deadline:
                self._abort_auto("init_arm did not start (see log)")

    def _abort_auto(self, why):
        s = self.session.settings
        self.home_phase = None
        if s.auto:
            s.auto = False
            n = len(self.session.counted)
            self.notify(f"Lab eval aborted ({why}) after {n}/{s.rollouts} rollouts. enter = continue by hand.",
                        severity="warning", markup=False, timeout=15)

    def _render_state(self, state, st):
        box = self.query_one("#state", Static)
        detail = escape(str(st.get("detail", "")))
        n_done, target = len(self.session.counted), self.session.settings.rollouts
        if self.started_at is not None:
            el = time.monotonic() - self.started_at
            maxdur = self.session.settings.max_duration_s
            text = f"RUNNING  {el:5.1f} s" + (f" / {maxdur:g}" if maxdur else "") + "\nspace / esc = STOP"
            if self.session.settings.auto:
                text = f"LAB EVAL {n_done + 1}/{target}  " + text + " (aborts eval)"
            cls = "running"
        elif self.labeling:
            text, cls = ("SAVING…" if self.auto_label else "STOPPED\nlabel the rollout"), "pending"
        elif self.awaiting_save is not None:
            text, cls = "SAVING…", "pending"
        elif state == "idle" and self.session.settings.auto and n_done < target and self.home_phase in ("capture", "set"):
            text, cls = "LAB EVAL: setting the arm home…\nspace / esc = abort", "pending"
        elif state == "idle" and self.session.settings.auto and n_done < target and self.home_phase:
            where = "the saved home" if self.session.settings.return_home == "saved" else "the start pose"
            text = f"LAB EVAL: arm moving to {where} ({n_done + 1}/{target} next)\nspace / esc = STOP + abort"
            cls = "running"
        elif state == "idle" and self.session.settings.auto and n_done < target:
            wait = max(0.0, self.next_auto_at - time.monotonic())
            text, cls = f"LAB EVAL: rollout {n_done + 1}/{target} starts in {wait:.0f} s\nspace / esc = abort", "pending"
        elif state == "idle":
            text = "READY\nenter = start rollout" if n_done < target else "DONE\n+ more  ·  b next policy"
            cls = "idle"
        elif state == "dead":
            text, cls = "LAUNCH EXITED\nsee log  ·  b = back", "running"
        elif state == "unknown":
            text, cls = "LOADING…\n" + detail, ""
        else:
            text, cls = f"{state.upper()}\n{detail}", "pending"
        box.update(text)
        box.set_classes(cls)

        s = self.session
        n, reached = s.summary()
        rates = "  ".join(f"{name} {reached[name]}/{n}" for _, name, _ in STAGES[1:]) if n else "-"
        rec_flag = "" if st.get("recording", True) else "  [b red](recording OFF)[/]"
        node_colour = st.get("colour")
        col = self.session.settings.colour
        col_flag = f"  [b red](node: {escape(str(node_colour))})[/]" if node_colour and node_colour != col else ""
        f_ok, f_text = self.bridge.franka()
        franka_line = f"franka: [green]{escape(f_text)}[/]" if f_ok else f"franka: [b red]{escape(f_text)}[/]"
        self.query_one("#info", Static).update(
            f"{franka_line}\n"
            f"cube colour [b]{col}[/b]{col_flag}   (c = change)\n"
            f"rollout [b]{min(n_done + 1, target)}[/b] of {target}   (counted {n_done}, "
            f"discarded {len(s.records) - n_done})\nreached: {rates}{rec_flag}\n"
            f"node: {detail}\nlog: {s.path.name}\n"
            f"shift+E = new lab eval  ·  arm return (h): {self.app.eval_return}")

    # ----- actions
    def action_start(self):
        st = self.last_state.get("state")
        if self.started_at is not None or self.labeling or self.awaiting_save is not None:
            return
        if st != "idle":
            self.notify(f"Not ready ({st}).", severity="warning")
            return
        if len(self.session.counted) >= self.session.settings.rollouts:
            self.notify("All rollouts done: + for more, b for the next policy.", markup=False)
            return
        f_ok, f_text = self.bridge.franka()
        if not f_ok and not self.session.settings.preview:
            self.notify(f"Franka check failed, not starting: {f_text}", severity="error", markup=False, timeout=10)
            return
        if not f_ok:
            self.notify(f"Franka: {f_text} (preview continues)", severity="warning", markup=False)
        self.bridge.send("start")
        self.started_at = time.monotonic()
        self.seen_running = False
        self.started_iso = now_iso()
        self.stop_reason = None

    def action_stop(self):
        # always send: a stop must never be swallowed by app state
        self.bridge.send("stop")
        if self.started_at is not None:
            self._stopped("operator")
        self._abort_auto("stopped by operator")

    def _stopped(self, reason):
        duration = time.monotonic() - self.started_at
        self.started_at = None
        self.labeling = True
        idx = len(self.session.records) + 1
        rec = {
            "type": "rollout_eval", "session": self.session.id, "rollout": idx,
            "policy_run": self.session.policy.run, "checkpoint": self.session.policy.ckpt.name,
            "dataset": self.session.policy.dataset, "preview": self.session.settings.preview,
            "task": self.session.settings.task, "operator": self.session.settings.operator,
            "cube_colour": self.session.settings.colour, "policy_kind": self.session.policy.kind,
            "start_time": self.started_iso, "stop_time": now_iso(), "duration_s": round(duration, 2),
            "stop_reason": reason,
        }
        if self.session.settings.auto:
            rec["eval_mode"] = f"lab_{self.session.settings.rollouts}x{self.session.settings.max_duration_s:g}s"
        recorded = self.last_state.get("recording", True)

        def labeled(result):
            self.labeling = False
            rec.update(outcome=result["outcome"], note=result["note"], counted=result["outcome"] != "discard",
                       success=None if result["outcome"] == UNLABELED else result["outcome"] == SUCCESS)
            self.quiet_until = time.monotonic() + 3.0
            if result["outcome"] == "discard":
                self.bridge.send("discard")
                rec["episode"] = None
                self._commit(rec, note_to_episode=False)
            elif self.bridge.state.get("state") == "pending":
                self.awaiting_save = (rec, self.bridge.state.get("last_saved"), time.monotonic() + SAVE_TIMEOUT_S)
                self.bridge.send("save")
            else:   # not recorded: nothing to save
                rec["episode"] = None
                self._commit(rec, note_to_episode=False)

        if self.session.settings.auto:
            if not reason.startswith("auto-stop"):
                self._abort_auto(reason)         # operator / franka / outside stop: keep it, run no more
            self.next_auto_at = time.monotonic() + self.session.settings.gap_s
            if self.session.settings.auto and self.session.settings.return_home != "off" \
                    and not self.session.settings.preview:
                self.home_phase = "go"           # gap starts once the arm is back
            # save once the node has stopped (state "pending"); labeled() saves only from that state
            self.auto_label = (lambda: labeled({"outcome": UNLABELED, "note": ""}), time.monotonic() + 5.0)
            return
        self.app.push_screen(OutcomeScreen(f"Rollout {idx}: {duration:.1f} s ({reason}). Outcome?", recorded),
                             labeled)

    def _commit(self, rec, note_to_episode):
        self.session.write(rec)
        if note_to_episode:
            def done(ok, msg):
                if not ok:
                    self.app.call_from_thread(self.notify, f"Outcome not attached to the episode: {msg}",
                                              severity="warning")
            self.bridge.add_note(json.dumps(rec), done)
        out = rec["outcome"]
        style = "green" if rec.get("success") else "red" if out in ("fail", "discard") else \
            "dim" if out == UNLABELED else "yellow"
        self.query_one("#results", DataTable).add_row(
            str(rec["rollout"]), Text(out, style), f"{rec['duration_s']:.0f}s", rec["note"][:30])
        if len(self.session.counted) == self.session.settings.rollouts and self.session.settings.auto:
            self.session.settings.auto = False
            self.notify(f"Lab eval done: {self.session.settings.rollouts} rollouts saved (unlabeled). "
                        "b for the next policy.", timeout=15, markup=False)
        elif len(self.session.counted) == self.session.settings.rollouts:
            n, reached = self.session.summary()
            self.notify(f"Done: {reached[SUCCESS]}/{n} placed. + for more rollouts, b for the next policy.",
                        timeout=15, markup=False)

    def action_colour(self):
        if self.started_at is not None or self.labeling or self.awaiting_save is not None:
            self.notify("Change the colour between rollouts.", severity="warning")
            return
        s = self.session.settings
        s.colour = COLOURS[(COLOURS.index(s.colour) + 1) % len(COLOURS)]
        self.bridge.send(f"colour:{s.colour}")
        self.notify(f"Cube colour: {s.colour}")

    def action_init_arm(self):
        if self.started_at is None and not self.labeling:
            f_ok, f_text = self.bridge.franka()
            if not f_ok:
                self.notify(f"Franka check failed, init_arm not sent: {f_text}", severity="error", markup=False)
                return
            self.bridge.send("init_arm")
            self.notify("init_arm sent (needs a launch with allow_arm_init:=true arm_init_pose:=...)")

    def action_more(self):
        self.session.settings.auto = False
        self.session.settings.rollouts += 5
        self.notify(f"Target is now {self.session.settings.rollouts} rollouts")

    def action_toggle_return(self):
        self.app.cycle_eval_return()

    def action_lab_eval(self):
        """Shift+E here: a fresh lab eval of this policy with this session's settings (colour, preview, hand,
        task). The launch restarts, so the eval gets its own session log and launch arguments."""
        s = self.session.settings
        if self.started_at is not None or self.labeling or self.awaiting_save is not None \
                or self.home_phase is not None or (s.auto and len(self.session.counted) < s.rollouts):
            self.notify("A rollout or lab eval is in progress: stop it (space) first.", severity="warning")
            return
        if self.last_state.get("state") == "pending" and self.launch.alive:
            self.notify("A recording waits for save/discard.", severity="warning")
            return
        new = self.app.lab_eval_settings(s)
        if new is not None:
            policy = self.session.policy
            self.notify("Restarting the launch for a new lab eval…")
            self.app.end_session(then=lambda: self.app.start_session(policy, new, remember=False))

    def action_back(self):
        if self.started_at is not None or self.labeling or self.awaiting_save is not None:
            self.notify("Finish the current rollout first.", severity="warning")
            return
        if self.last_state.get("state") == "pending" and self.launch.alive:
            self.notify("A recording waits for save/discard.", severity="warning")
            return
        self.app.push_screen(ConfirmScreen("Stop this policy's launch and go back to the policy list?"),
                             lambda ok: ok and self.app.end_session())


class RolloutEvalApp(App):
    CSS = CSS
    TITLE = "Rollout eval"

    def __init__(self, opts):
        super().__init__()
        self.opts = opts
        ws = Path(opts.ws).expanduser()
        self.runs_root = Path(opts.runs).expanduser() if opts.runs else ws / "runs"
        self.deployments = Path(opts.deployments).expanduser() if opts.deployments else ws / "data" / "deployments"
        self.logs = ws / "logs" / "rollout_eval"
        self.eval_return = opts.eval_return
        self.defaults = Settings(rollouts=opts.rollouts, max_duration_s=opts.max_duration, preview=opts.preview,
                                 task=opts.task, operator=opts.operator, hand_on_laptop=opts.hand == "laptop",
                                 extra_args=opts.launch_arg, colour=opts.colour)
        self.bridge = MockBridge() if opts.mock else RosBridge()
        self.hf_lister, self.hf_downloader, self.hf_uploader = hf_list, hf_download, hf_upload_eval   # tests swap these
        self.launch = None
        self.session = None

    def on_mount(self):
        self.push_screen(PolicyScreen())

    def start_session(self, policy, settings, remember=True):
        if remember:
            self.defaults = Settings(**{**settings.__dict__})   # remembered for the next policy
        self.session = Session(policy, settings, self.deployments)
        self.bridge.reset()
        self.launch = Launch(self.session.launch_args(), self.logs / f"{self.session.id}_{policy.dataset}.log",
                             mock=self.opts.mock)
        self.launch.start()
        self.push_screen(RunScreen(self.session, self.launch, self.bridge))

    def cycle_eval_return(self):
        modes = ["off", "start", "saved"]
        self.eval_return = modes[(modes.index(self.eval_return) + 1) % 3]
        if self.eval_return == "saved":
            try:
                pose, frame = load_saved_home(self.opts.home_file)
                self.notify(f"Lab eval: arm goes to the saved home {[round(v, 3) for v in pose[:3]]} ({frame}) "
                            "before each rollout", markup=False)
            except Exception as e:
                self.notify(f"No usable saved home ({e}): return off", severity="warning", markup=False, timeout=10)
                self.eval_return = "off"
        else:
            self.notify(f"Lab eval arm return: {self.eval_return}")

    def lab_eval_settings(self, base):
        """Settings for a lab eval (6 x 30 s, no labels) on top of base, or None (operator told why)."""
        o = self.opts
        s = Settings(**{**base.__dict__, "rollouts": o.eval_rollouts, "max_duration_s": o.eval_duration,
                        "auto": True, "gap_s": o.eval_gap, "return_home": self.eval_return,
                        "home_pose": None, "home_frame": ""})
        if s.return_home == "saved":
            try:
                s.home_pose, s.home_frame = load_saved_home(o.home_file)
            except Exception as e:
                self.notify(f"Saved home unusable ({e}): lab eval not started", severity="error", markup=False,
                            timeout=10)
                return None
        if not s.preview and not (f := self.bridge.franka())[0]:
            self.notify(f"Franka check failed, lab eval not started: {f[1]}", severity="error", markup=False,
                        timeout=10)
            return None
        return s

    def end_session(self, then=None):
        """Stop the launch, back to the policy list; then() afterwards (e.g. start the next session)."""
        self.notify("Stopping the launch…")
        launch, session, self.launch, self.session = self.launch, self.session, None, None

        def stop():
            launch.stop()
            self.call_from_thread(self._after_stop, then)
            self.upload_eval(session)
        threading.Thread(target=stop, daemon=True).start()

    def upload_eval(self, session):
        """Session log -> HF (the episodes themselves go up through the launch's upload worker)."""
        if self.opts.no_hf or session is None or not session.path.exists():
            return
        try:
            self.hf_uploader(self.opts.deploy_repo, session)
            msg, sev = f"Eval log uploaded to {self.opts.deploy_repo}", "information"
        except Exception as e:
            msg, sev = f"Eval log not uploaded ({type(e).__name__}); it stays in {session.path}", "warning"
        try:
            self.call_from_thread(self.notify, msg, severity=sev, markup=False, timeout=10)
        except RuntimeError:   # app already closed
            print(msg, flush=True)

    def _after_stop(self, then=None):
        self.sub_title = ""
        self.pop_screen()
        self.screen.action_refresh()
        if then is not None:
            then()

    async def action_quit(self):
        if self.launch is not None:
            self.bridge.send("stop")
        self.exit()

    def cleanup(self):
        if self.launch is not None:
            self.bridge.send("stop")
            print("stopping the launch…", flush=True)
            self.launch.stop()
            self.upload_eval(self.session)
        self.bridge.shutdown()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--ws", default=os.environ.get("RWR_WS", "~/rwr_humble_ws"), help="station workspace")
    ap.add_argument("--runs", default=None, help="policy runs folder (default <ws>/runs)")
    ap.add_argument("--deployments", default=None, help="recordings folder (default <ws>/data/deployments)")
    ap.add_argument("--rollouts", type=int, default=10, help="rollouts per policy (default 10)")
    ap.add_argument("--max-duration", type=float, default=90.0, help="auto-stop a rollout after N s (0 = off)")
    ap.add_argument("--preview", action="store_true", help="default to preview mode (arm does not move)")
    ap.add_argument("--colour", choices=COLOURS, default="red", help="default cube colour (c changes it)")
    ap.add_argument("--task", default="", help="task / conditions stored with every episode")
    ap.add_argument("--operator", default=os.environ.get("USER", ""), help="who ran the evaluation")
    ap.add_argument("--hand", choices=["mac", "laptop"], default="mac",
                    help="where the ORCA hand controller runs (mac: enable_hand_controller:=false)")
    ap.add_argument("--launch-arg", action="append", default=[], metavar="KEY:=VALUE",
                    help="extra argument for run_policy_inference.launch.py (repeatable)")
    ap.add_argument("--sort", choices=["name", "newest"], default="name", help="policy list order (s toggles)")
    ap.add_argument("--eval-rollouts", type=int, default=6, help="lab eval (shift+E): rollouts (default 6)")
    ap.add_argument("--eval-duration", type=float, default=30.0, help="lab eval: seconds per rollout (default 30)")
    ap.add_argument("--eval-gap", type=float, default=5.0,
                    help="lab eval: pause between rollouts in s, to put the cube back (default 5)")
    ap.add_argument("--eval-return", nargs="?", const="start", default="off", choices=["off", "start", "saved"],
                    help="lab eval arm return default (h cycles): start = the pose at the eval start, saved = the "
                         "teleop's saved home, also before rollout 1 (default off; --eval-return alone = start)")
    ap.add_argument("--home-file", default="~/.config/rwr/arm_home_right.json",
                    help="saved arm home for --eval-return saved (written by the teleop, shift+H)")
    ap.add_argument("--hf-repo", default="RWR-EVOLVE/task2", help="HF model repo with trained runs")
    ap.add_argument("--deploy-repo", default="RWR-EVOLVE/policy-deployments",
                    help="HF dataset for the session logs (same as the launch's hf_repo)")
    ap.add_argument("--no-hf", action="store_true", help="local runs only, don't upload session logs")
    ap.add_argument("--mock", action="store_true", help="no ROS: fake policy node, for trying the UI")
    return ap.parse_args(argv)


def main(argv=None):
    opts = parse_args(argv)
    if not opts.mock and shutil.which("ros2") is None:
        sys.exit("ros2 not found: run inside `cd ~/rwr_humble_ws && pixi shell` (or use --mock)")
    app = RolloutEvalApp(opts)
    try:
        app.run()
    finally:
        app.cleanup()


if __name__ == "__main__":
    main()
