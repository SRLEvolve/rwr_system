"""Meta policy: compose trained policies with a front-camera cube/colour detector and small scripted layers.

A meta run looks like   runs/<run>/meta.json  +  runs/<run>/checkpoints/<variant>.pth   (the .pth is a dummy so the
rollout_eval picker lists it; its file stem selects a variant in meta.json). model_inference_node.py builds this class
instead of srl_il / T2wmPolicy when meta.json is next to the checkpoint. Children are ordinary run folders that must
already be in the station's runs root (the picker does not fetch them): rwr_il runs (config.yaml + .pth) or t2wm
students (t2wm.json + student.pth).

Same interface as the other policies: reset_policy(), predict_action(obs, dbg_info) -> {arm_key: (1, 7), hand_key:
(1, 17)} with an ABSOLUTE end-effector target (xyz + xyzw, the node's world frame) and 17 absolute hand angles. It only
chooses / adjusts these targets; the Franka controller is untouched.

Layers (each switched per variant in meta.json):
  colour   "router": one child per colour, the latched colour picks it (children are never blended);
           "conditioned": one child, colour passed with set_colour() (t2wm students with a colour embedding);
           "none": one child, colour ignored (autocolour student, single-colour policies).
  recover  go back to the start pose (and look around) when the hand is open and the arm stalls (e.g. hovering
           after a drop) or the cube has not been seen for a while; then hand control back to the child (reset).
  reopen   a closed hand that lifted while the detector still sees the cube on the floor where it was grasped =
           missed grasp: open the hand, then let the child try again.
  grip     "off" | "delay": hold the closing command until the arm has settled (the arm lags the hand by ~0.35 s)
           | "snap": also snap the hand to the canonical open / close vectors (for policies trained on them, G1).
  speed    playback speed for children that support set_speed() (t2wm students).
  box      clamp the arm target into the workspace box seen in the demonstrations.
  hybrid   after a measured close and lift, use consecutive wrist colour votes (or the front/operator fallback)
           to select a scripted drop pose. Keep the learned child paused through release and return.

Tray fit and colour latch survive transient resets. On discarded observations an active carry pauses and
rebases on fresh feedback. start_episode() clears episode state and returns control to the child.
"""
from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from cube_detector import CubeDetector, Geometry

COLOURS = ("red", "blue", "yellow")
POLICY, RECOVER, REOPEN, CARRY = 0, 1, 2, 3
MODE_NAMES = {POLICY: "policy", RECOVER: "recover", REOPEN: "reopen", CARRY: "carry"}

DEFAULTS = {
    "colour_mode": "none",          # router | conditioned | none
    "default_colour": "red",        # used until the detector has latched a colour
    "children": {},                 # {"all": {...}} or {"red": {...}, "blue": {...}, "yellow": {...}}
    "speed": 1.0,
    "latch_ticks": 3,               # consecutive agreeing detections to (re)latch a colour
    "relatch_ticks": 6,             # ... to switch to a different colour after a release
    "min_pixels_224": 0,            # detector pixel count at 224x224 to trust a detection (D3 alone: 0 wrong colours)
    "recover": True,
    "stall_ticks": 30,              # 3 s window
    "stall_dist": 0.02,             # m: flange stays within this radius of its window mean
    "near_cube_xy": 0.06,           # m: a stall this close above the detected cube is a grasp attempt, not a stall
    "near_cube_dz": 0.12,
    "unseen_ticks": 40,             # 4 s without a cube detection (hand open) -> recover/look
    "recover_step": 0.03,           # m per tick towards the waypoint (the controller caps steps at 0.10 m anyway)
    "recover_rot_step": 0.08,       # rad per tick
    "recover_tol": 0.025,
    "recover_dwell": 4,
    "recover_timeout": 60,
    "scan_offsets": [[0.0, 0.12, 0.0], [0.0, -0.12, 0.0]],   # m, around home, used when the cube stays unseen
    "reopen": False,                # front-camera miss check (can't confirm a lift: floor-plane projection)
    "reopen_rise": 0.06,            # m flange rise after closing ...
    "reopen_same_spot": 0.03,       # ... while the cube is still seen this close to where it was
    "reopen_ticks": 8,
    "grip": "delay",                # off | delay | snap
    "grip_close": 0.55,             # closure fraction (open -> close vectors) that counts as a closing command
    "grip_open": 0.35,
    "settle_dist": 0.012,           # m flange motion over the last 3 ticks
    "settle_track": 0.03,           # m |child arm target - flange|
    "settle_max_wait": 12,          # ticks; close anyway after this
    "box": True,
    "box_margin": 0.01,
    # H1 hybrid: after a confirmed lift, read the colour from the wrist camera and run a scripted carry -> release ->
    # home (meta.json "carry": {"drop": {colour: pose7}, ...ScriptedCarry kwargs}); then back to the learned child.
    "hybrid": False,
    "lift_confirm_dz": 0.04,        # m flange rise since the hand was first both commanded and measured closed
    "wrist_votes": 3,               # consecutive agreeing wrist-colour ticks after a confirmed lift
    "wrist_wait": 15,
    # carry colour: "front_then_wrist" = a front-camera detection of the cube seen with the hand open shortly before
    # this lift wins (front was 100 % correct when it detected, 8,677 Dec-4 frames); otherwise the wrist votes decide.
    # "wrist" = wrist votes only (Patrik's original idea; wrist picked the right ramp on 176 / 178 Dec-4 grasps).
    "carry_colour": "front_then_wrist",
    "front_fresh_ticks": 60,
    # shift H1 drop targets by the fitted tray translation relative to the demo median tray (geometry
    # "demo_tray_median"); demos: tray moved ~5 cm in y, releases only weakly followed it -> default off
    "drop_follow_tray": False,
    # H1 lift check: a held cube blocks the fingers, so commanded minus measured mean flexion (rad) must exceed this
    # on >= 2 of the last 3 lift ticks before a carry starts (D5b: removed most false lifts; None = off). If it never
    # passes, the learned child simply keeps control.
    # drop nudge: after a real drop by the learned policy (hand held >= nudge_min_hold ticks and lifted >= nudge_min_lift),
    # rise nudge_rise and move nudge_fraction of the way to home (at most nudge_max m), then hand back with fresh history
    # hybrid_colours: run the scripted carry only for these cube colours (e.g. ["blue"]); for the others the learned
    # policy carries and drops itself. None = all colours (plain H1).
    "hybrid_colours": None,
    # push_toward_cube: a stall push goes toward the cube the front camera sees (from where a held cube would sit)
    # instead of toward home, only if that cube is >= 3 cm away and the push target stays inside push_region
    # ([xlo, ylo, xhi, yhi] of flange positions where the demos grasped cubes); otherwise the normal push home.
    "push_toward_cube": False,
    "push_region": None,
    "push_dist": 0.10,
    "drop_nudge": False,
    "nudge_rise": 0.05,
    "nudge_fraction": 0.5,
    "nudge_max": 0.15,
    "nudge_min_hold": 15,
    "nudge_min_lift": 0.04,
    "lift_min_finger_gap": 0.08,    # Dec-4 holds: gap median 0.23, p05 0.12 rad; open hand ~0 (p90 0.018)
    "drop_follow_max": 0.06,
    # learned colour picker (D8c): {"run": "<HF run folder with colour_net.py + checkpoints/colour_net.pth>",
    #   "min_conf": 0.85, "prefer": "detector" | "net", "override_conf": 0.97, "wrist": False}
    # Votes (hand open, not carrying) go through the same latch_ticks / relatch_ticks logic as detector votes.
    "colour_net": None,        # m cap on that shift        # the front detection must be at most this many ticks before the lift decision               # ticks after lift confirmation; then fall back to the latched / front colour
}


def quat_angle(q1, q2):
    d = abs(float(np.dot(q1, q2))) / (np.linalg.norm(q1) * np.linalg.norm(q2))
    return 2.0 * math.acos(min(1.0, d))


def slerp_step(q_from, q_to, max_angle):
    q_from = np.asarray(q_from, float)
    q_to = np.asarray(q_to, float)
    q_from = q_from / np.linalg.norm(q_from)
    q_to = q_to / np.linalg.norm(q_to)
    if np.dot(q_from, q_to) < 0:
        q_to = -q_to
    ang = quat_angle(q_from, q_to)
    if ang <= max_angle or ang < 1e-6:
        return q_to / np.linalg.norm(q_to)
    t = max_angle / ang
    s = math.sin(ang / 2)          # angle between unit quaternions on the 4-sphere is ang / 2
    a, b = math.sin((1 - t) * ang / 2) / s, math.sin(t * ang / 2) / s
    q = a * q_from + b * q_to
    return q / np.linalg.norm(q)


def step_towards(p_from, p_to, max_step):
    d = np.asarray(p_to, float) - np.asarray(p_from, float)
    n = float(np.linalg.norm(d))
    return np.asarray(p_to, float) if n <= max_step else np.asarray(p_from, float) + d * (max_step / n)


class ColourObsChild:
    """srl_il child trained with a colour one-hot observation (e.g. right/cube_colour, [red, blue, yellow]) that the
    station node does not provide: inject the meta layer's colour into obs[key] on every call."""

    ORDERS = {"onehot_rby": ("red", "blue", "yellow")}

    def __init__(self, child, key="cube_colour", order="onehot_rby", colour="red"):
        self.child, self.key, self.order = child, key, self.ORDERS[order]
        self.set_colour(colour)

    def set_colour(self, colour):
        self.colour_name = colour
        self.onehot = torch.tensor([[1.0 if c == colour else 0.0 for c in self.order]], dtype=torch.float32)

    def reset_policy(self):
        self.child.reset_policy()

    def describe(self):
        return {"kind": "rwr_il+colour_obs", "key": self.key, "colour": self.colour_name}

    def predict_action(self, obs, dbg_info=None):
        return self.child.predict_action({**obs, self.key: self.onehot}, dbg_info)


def fetch_child(path, runs_root, repo, log=print):
    """A child run that is not on the laptop yet: fetch it from the HF model repo like rollout_eval's picker does
    (<run>/checkpoints/<file>.pth + the run's config*.yaml / CODE_VERSION* / t2wm.json)."""
    rel = Path(path).relative_to(runs_root)
    if len(rel.parts) != 3 or rel.parts[1] != "checkpoints":
        raise FileNotFoundError(f"meta: child {path} missing (expected <run>/checkpoints/<file>.pth under {runs_root})")
    run = rel.parts[0]
    log(f"meta: child {rel} not on disk, fetching it from HF {repo} ...")
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(repo, allow_patterns=[str(rel), f"{run}/config*.yaml", f"{run}/CODE_VERSION*",
                                                f"{run}/t2wm.json"], local_dir=str(runs_root))
    except Exception as e:  # offline lab network, no token, ...
        raise FileNotFoundError(f"meta: child {path} missing and the HF fetch failed ({e}); copy the run folder "
                                f"'{run}' into {runs_root} (pendrive / policies_offline)") from e
    if not Path(path).exists():
        raise FileNotFoundError(f"meta: child {path} is not in HF {repo} either; copy '{run}' into {runs_root}")


def fetch_run(run_dir, runs_root, repo, log=print):
    """A whole small run folder (e.g. the colour net: code + weights) that is not on disk yet: fetch it from HF."""
    run = Path(run_dir).relative_to(runs_root).parts[0]
    log(f"meta: {run} not on disk, fetching it from HF {repo} ...")
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(repo, allow_patterns=[f"{run}/*", f"{run}/checkpoints/*"], local_dir=str(runs_root))
    except Exception as e:
        raise FileNotFoundError(f"meta: {run} missing and the HF fetch failed ({e}); copy '{run}' into {runs_root}") from e


class ColourNet:
    """Adapter around a D8c colour_net.py module: load(path, device) -> model, predict(front, wrist) -> probs."""

    def __init__(self, run_dir, device=None, use_wrist=False):
        import importlib.util
        run_dir = Path(run_dir)
        spec = importlib.util.spec_from_file_location(f"colour_net_{run_dir.name}", run_dir / "colour_net.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.mod = mod
        self.fmt = getattr(mod, "INPUT_FORMAT", "rgb").lower()       # what predict() expects: rgb or bgr uint8
        if self.fmt not in ("rgb", "bgr"):
            raise ValueError(f"meta: colour net INPUT_FORMAT must be rgb or bgr, not {self.fmt!r}")
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = mod.load(str(run_dir / "checkpoints" / "colour_net.pth"), device)
        self.use_wrist = use_wrist

    def __call__(self, front_rgb, wrist_rgb=None):
        conv = (lambda im: None if im is None else
                (np.ascontiguousarray(im[..., ::-1]) if self.fmt == "bgr" else im))
        probs = self.mod.predict(self.model, conv(front_rgb), conv(wrist_rgb) if self.use_wrist else None)
        p = np.array([float(probs[c]) for c in COLOURS])
        none = float(probs.get("none", 0.))          # 4-class nets: "no cube" lowers every colour's confidence
        total = p.sum() + none
        if (not np.all(np.isfinite(p)) or not np.isfinite(none) or np.any(p < 0) or none < 0
                or not np.isfinite(total) or total <= 0):
            return None                              # malformed output: no net vote, the detector decides
        return p / total


def fuse_colour(det_colour, probs, cfg):
    """One colour vote from the HSV detector colour and the colour-net probabilities (either may be None)."""
    net = None
    if probs is not None:
        i = int(np.argmax(probs))
        net = (COLOURS[i], float(probs[i]))
    if net is None:
        return det_colour
    colour, conf = net
    if cfg.get("prefer", "detector") == "net":
        return colour if conf >= cfg.get("min_conf", 0.85) else det_colour
    # prefer detector: the net fills in when the detector sees nothing, and overrides it only when very sure
    if det_colour is None:
        return colour if conf >= cfg.get("min_conf", 0.85) else None
    if colour != det_colour and conf >= cfg.get("override_conf", 0.97):
        return colour
    return det_colour


class MetaPolicy:
    def __init__(self, ckpt_path, load_child, log=print, arm_key="actions_arm", hand_key="actions_hand",
                 colour="red", fetch=None):
        ckpt_path = Path(ckpt_path).absolute()  # the run and variant belong to the named checkpoint
        run_dir = ckpt_path.parent.parent
        self.meta = json.loads((run_dir / "meta.json").read_text())
        variants = self.meta.get("variants", {})
        if ckpt_path.stem not in variants:
            raise ValueError(f"meta: variant {ckpt_path.stem!r} not in {sorted(variants)}")
        self.cfg = {**DEFAULTS, **self.meta.get("defaults", {}), **variants[ckpt_path.stem]}
        self.variant = ckpt_path.stem
        self.log = log
        self.arm_key, self.hand_key = arm_key, hand_key
        geo = self.meta["geometry"]
        self.geometry = Geometry(geo)
        self.open_vec = np.asarray(geo.get("hand_open", self.geometry.open), float)
        self.close_vec = np.asarray(geo.get("hand_close", self.geometry.close), float)
        self.flex = np.asarray(geo.get("flexion_idx", self.geometry.FLEXION), int)
        if (self.open_vec.shape != (17,) or self.close_vec.shape != (17,)
                or not np.isfinite([self.open_vec, self.close_vec]).all()
                or self.flex.ndim != 1 or not self.flex.size or np.any((self.flex < 0) | (self.flex >= 17))
                or np.any(self.open_vec[self.flex] == self.close_vec[self.flex])):
            raise ValueError("meta: expected finite 17-joint open/close poses and distinct flexion endpoints")
        self.home = np.asarray(self.meta.get("home_flange", geo.get("start_flange")), float)     # xyz + xyzw
        self.home_hand = np.asarray(self.meta.get("home_hand", geo.get("start_hand", self.open_vec)), float)
        box = self.meta.get("workspace", {})
        self.box_lo = np.asarray(box.get("lo", [-np.inf] * 3), float) + self.cfg["box_margin"]
        self.box_hi = np.asarray(box.get("hi", [np.inf] * 3), float) - self.cfg["box_margin"]
        if self.cfg["box"] and (self.box_lo.shape != (3,) or self.box_hi.shape != (3,)
                                or not np.isfinite([self.box_lo, self.box_hi]).all()
                                or np.any(self.box_lo >= self.box_hi)):
            raise ValueError("meta: box needs finite workspace lo/hi with room for box_margin")
        if self.cfg["recover"] and (self.home.shape != (7,) or not np.isfinite(self.home).all()
                                    or not np.isclose(np.linalg.norm(self.home[3:]), 1., atol=.001)
                                    or self.home_hand.shape != (17,) or not np.isfinite(self.home_hand).all()):
            raise ValueError("meta: recovery needs a finite home_flange (xyz + unit xyzw) and 17 home hand angles")

        runs_root = run_dir.parent
        self.children = {}
        for name, spec in self.cfg["children"].items():
            if spec.get("kind") == "scripted_cube":
                from scripted_cube import ScriptedCube
                child = ScriptedCube(geo, self.meta["scripted_stats"], colour=colour, log=log)
                source = "scripted_cube"
            else:
                path = runs_root / spec["ckpt"]
                if not path.exists() and fetch is not None:     # the station node passes fetch_child
                    fetch(path, runs_root, self.meta.get("hf_repo", "RWR-EVOLVE/task2"), log)
                child = load_child(str(path))
                source = str(path)
                if spec.get("colour_obs"):
                    child = ColourObsChild(child, spec.get("colour_obs_key", "cube_colour"), spec["colour_obs"],
                                           colour if colour in COLOURS else "red")
                    source += f" (+{spec['colour_obs']} -> obs[{child.key}])"
            if hasattr(child, "set_speed"):
                child.set_speed(float(self.cfg["speed"]))
            if self.cfg["colour_mode"] == "router" and hasattr(child, "set_colour"):
                child.set_colour(name)
            self.children[name] = child
            log(f"meta: child {name} <- {source}")
        self.colour_net, self.net_probs = None, None
        if self.cfg["colour_net"]:
            spec = self.cfg["colour_net"]
            net_dir = runs_root / spec["run"]
            complete = (net_dir / "colour_net.py").exists() and (net_dir / "checkpoints" / "colour_net.pth").exists()
            if not complete and fetch is not None:
                fetch_run(net_dir, runs_root, self.meta.get("hf_repo", "RWR-EVOLVE/task2"), log)
            self.colour_net = ColourNet(net_dir, use_wrist=bool(spec.get("wrist", False)))
            log(f"meta: colour net <- {net_dir} (prefer {spec.get('prefer', 'detector')}, "
                f"min_conf {spec.get('min_conf', 0.85)})")
        self.carry = None
        if self.cfg["hybrid"]:
            from scripted_carry import ScriptedCarry
            spec = dict(self.meta["carry"])
            drop = spec.pop("drop")
            if set(drop) != set(COLOURS):
                raise ValueError("meta: hybrid carry needs drop poses for red, blue and yellow")
            if (any(not isinstance(self.cfg[k], int) or self.cfg[k] < 1 for k in ("wrist_votes", "wrist_wait"))
                    or not np.isfinite(self.cfg["lift_confirm_dz"]) or self.cfg["lift_confirm_dz"] <= 0):
                raise ValueError("meta: hybrid needs positive wrist vote/wait counts and a positive lift distance")
            spec.setdefault("speed", float(self.cfg["speed"]))
            bounds = (self.box_lo, self.box_hi) if self.cfg["box"] else None
            self.carry = ScriptedCarry(drop, spec.pop("home", self.home), self.open_vec,
                                       bounds=bounds, log=log, **spec)
        mode = self.cfg["colour_mode"]
        if mode == "router" and not set(COLOURS) <= set(self.children):
            raise ValueError("meta: router needs children red, blue and yellow")
        if mode in ("conditioned", "none") and "all" not in self.children:
            raise ValueError(f"meta: colour_mode {mode} needs one child named 'all'")
        if mode == "conditioned" and not hasattr(self.children["all"], "set_colour"):
            raise ValueError("meta: conditioned mode needs a child with set_colour()")
        # prefer_default_colour: ignore the deployer's colour setting before the detector latches (router entries
        # whose children are colour-agnostic: an unlatched start is most likely the colour the detector sees worst)
        self.operator_colour = (self.cfg["default_colour"] if self.cfg.get("prefer_default_colour")
                                or colour not in COLOURS else colour)
        self.start_episode()
        log(f"meta: {run_dir.name}/{self.variant} colour_mode={mode} grip={self.cfg['grip']} "
            f"speed={self.cfg['speed']} recover={self.cfg['recover']} reopen={self.cfg['reopen']} "
            f"hybrid={self.cfg['hybrid']}")

    # ------------------------------------------------------------------ lifecycle
    def describe(self):
        return {"kind": "meta", "variant": self.variant, "cfg": self.cfg, "colour": self.colour,
                "children": {k: getattr(c, "describe", lambda: {})() for k, c in self.children.items()}}

    def set_colour(self, colour):
        """Operator colour (node command 'colour:<c>'): used until the detector latches one."""
        if colour in COLOURS and not self.cfg.get("prefer_default_colour"):
            self.operator_colour = self.colour = colour
            self.latched = None

    def start_episode(self):
        self.det = CubeDetector(self.geometry)    # a fresh coarse fit, including D3's internal pose/cache
        self.tray_fitted = False
        self.colour = self.operator_colour
        self.conditioned_colour = None
        if self.cfg["colour_mode"] == "conditioned" and not hasattr(self.children["all"], "predict_with_detection"):
            self.children["all"].set_colour(self.colour)
            self.conditioned_colour = self.colour
        self.latched = None
        self.released_since_latch = False
        self.measured_closed = False
        self.carry_needs_release = False
        self.just_released = False
        self.hold_z, self.hold_ticks, self.hold_max_z = None, 0, None
        self.nudging = False
        self.tick = 0
        self.front_recent = None          # (colour, tick) of the last open-hand front detection
        self.reset_policy()
        for child in self.children.values():
            if hasattr(child, "start_episode"):
                child.start_episode()

    def reset_policy(self):
        for c in self.children.values():
            c.reset_policy()
        self.mode = POLICY
        self.mode_ticks = 0
        self.flange_hist = deque(maxlen=max(self.cfg["stall_ticks"], 4))
        self.unseen = 0
        self.open_ticks = 0
        self.gate_closed = None          # initialize from fresh measured closure after a stale observation
        self.gate_wait = 0
        self.last_open_hand = None
        self.grasp = None                # (flange height at close, detected cube XYZ or None, colour)
        self.candidate, self.candidate_n = None, 0
        self.waypoints = []
        self.cmd = None                   # last commanded arm pose (recover interpolation)
        self.recover_dwell = 0
        self.nudging = False
        self.wrist = []                   # wrist-camera colour votes since the lift was confirmed
        self.lift_ticks = 0
        self.lift_origin_z = None
        self.carry_rebase = False

    def on_discard(self):
        if self.mode == CARRY:
            # No motion during a stale gap. Resume the same destination from fresh feedback.
            self.carry_rebase = True
            self.candidate, self.candidate_n = None, 0
        else:
            self.reset_policy()

    # ------------------------------------------------------------------ helpers
    def closure(self, hand):
        o, c = self.open_vec[self.flex], self.close_vec[self.flex]
        return float(np.mean(np.clip((np.asarray(hand)[self.flex] - o) / (c - o), 0.0, 1.0)))

    def child(self):
        mode = self.cfg["colour_mode"]
        if mode == "router":
            return self.children[self.colour]
        c = self.children["all"]
        if mode == "conditioned" and hasattr(c, "predict_with_detection"):
            if self.latched is not None:
                c.set_colour(self.latched)
            return c   # the child finishes its retreat before accepting the next pickup
        if mode == "conditioned" and self.conditioned_colour != self.colour:
            c.set_colour(self.colour)
            self.conditioned_colour = self.colour
            c.reset_policy()             # discard any chunks predicted with the previous embedding
        return c

    def update_colour(self, vote, closure):
        """Latch the cube colour from consistent front detections while the hand is open."""
        if closure >= self.cfg["grip_close"]:
            self.measured_closed = True
            self.released_since_latch = False
        elif closure <= self.cfg["grip_open"] and self.measured_closed:
            self.measured_closed = False
            self.released_since_latch = True
            self.just_released = True
        if (vote is None or closure > self.cfg["grip_open"]
                or (self.latched is not None and not self.released_since_latch)):
            self.candidate, self.candidate_n = None, 0
            return
        if vote == self.candidate:
            self.candidate_n += 1
        else:
            self.candidate, self.candidate_n = vote, 1
        need = self.cfg["latch_ticks"] if self.latched is None else self.cfg["relatch_ticks"]
        if self.candidate_n >= need and vote != self.latched:
            prev = self.colour
            self.latched = self.colour = vote
            self.released_since_latch = False
            if prev != self.colour and self.cfg["colour_mode"] in ("router", "conditioned"):
                self.gate_wait, self.gate_closed = 0, False
                self.last_open_hand, self.grasp = None, None
                if self.cfg["colour_mode"] == "router":
                    self.children[self.colour].reset_policy()
            self.log(f"meta: colour latched {self.colour}")

    def track_hold(self, flange, meas_closure):
        """Hold bookkeeping for the drop nudge: ticks held and lift since the measured close."""
        if meas_closure >= self.cfg["grip_close"]:
            if self.hold_z is None:
                self.hold_z, self.hold_ticks, self.hold_max_z = flange[2], 0, flange[2]
            self.hold_ticks += 1
            self.hold_max_z = max(self.hold_max_z, flange[2])
        elif meas_closure <= self.cfg["grip_open"] and self.hold_z is not None and not self.just_released:
            self.hold_z = None

    def start_nudge(self, flange):
        rise = np.asarray(flange, float).copy()
        rise[2] += self.cfg["nudge_rise"]
        d = self.home[:3] - rise[:3]
        n = float(np.linalg.norm(d))
        step = min(self.cfg["nudge_fraction"] * n, self.cfg["nudge_max"])
        part = rise.copy()
        if n > 1e-6:
            part[:3] = rise[:3] + d * (step / n)
        part[3:] = self.home[3:]
        self.start_recover("drop nudge", flange)
        self.waypoints = [rise, part]
        if self.cfg["box"]:
            for w in self.waypoints:
                w[:3] = np.clip(w[:3], self.box_lo, self.box_hi)
        self.nudging = True

    def push_target(self, flange, cube):
        """Flange waypoint push_dist toward the detected cube, or None if the guard rejects it."""
        region = self.cfg.get("push_region")
        if not self.cfg.get("push_toward_cube") or cube is None or region is None:
            return None
        held = flange[:3] + Rotation.from_quat(flange[3:]).apply(self.geometry.die_in_flange)
        d = np.asarray(cube[:2], float) - held[:2]
        n = float(np.linalg.norm(d))
        if n < 0.03:
            return None
        target = np.asarray(flange, float).copy()
        target[:2] = flange[:2] + d / n * min(self.cfg["push_dist"], n)
        xlo, ylo, xhi, yhi = region
        if not (xlo <= target[0] <= xhi and ylo <= target[1] <= yhi):
            return None                       # would leave the arena region: fake / held detection -> push home
        return target

    def start_recover(self, why, flange, look=False, cube=None):
        self.mode, self.mode_ticks = RECOVER, 0
        self.nudging = False
        toward = self.push_target(flange, cube) if why == "stall" else None
        self.waypoints = [toward if toward is not None else self.home.copy()]
        if toward is not None:
            why += " -> toward cube"
        if look:
            for off in self.cfg["scan_offsets"]:
                w = self.home.copy()
                w[:3] += off
                self.waypoints.append(w)
        self.cmd = np.asarray(flange, float).copy()
        self.recover_dwell = 0
        if self.cfg["box"]:
            for waypoint in self.waypoints:
                waypoint[:3] = np.clip(waypoint[:3], self.box_lo, self.box_hi)
        self.log(f"meta: recover ({why})")

    # ------------------------------------------------------------------ main
    @torch.inference_mode()
    def predict_action(self, obs, dbg_info=None):
        g = lambda k: obs[k][0].detach().cpu().numpy()
        front = (np.transpose(g("side_view_images"), (1, 2, 0)) * 255).round().clip(0, 255).astype(np.uint8)
        flange = g("qpos_arm").astype(float)
        hand_meas = g("qpos_hand").astype(float)
        self._hand_meas = hand_meas
        if not self.tray_fitted:
            pose, _ = self.det.fit_tray(front)
            self.tray_fitted = pose is not None
            self.tray_pose = None if pose is None else np.asarray(pose, float)
        det = self.det.locate(front)
        if det is not None and det.n_pixels < self.cfg["min_pixels_224"] * front.shape[0] * front.shape[1] / 224 ** 2:
            det = None
        # D3 reports sim-world XY. Keep the detector's cached detection unmodified.
        cube = None
        if det is not None:
            cube = np.array(det.xyz, dtype=float, copy=True)
            cube[:2] += self.geometry.real_offset_xy
        self.flange_hist.append(flange[:3].copy())
        meas_closure = self.closure(hand_meas)
        if self.gate_closed is None:
            self.gate_closed = meas_closure >= self.cfg["grip_close"]
        self.net_probs = None
        listening = (self.mode != CARRY and meas_closure <= self.cfg["grip_open"]     # same window as the latch
                     and (self.latched is None or self.released_since_latch))
        if self.colour_net is not None and listening:
            wrist = obs.get("wrist_view_images") if self.colour_net.use_wrist else None
            wrist = None if wrist is None else (np.transpose(wrist[0].detach().cpu().numpy(), (1, 2, 0)) * 255
                                                ).round().clip(0, 255).astype(np.uint8)
            self.net_probs = self.colour_net(front, wrist)
        vote = None if self.mode == CARRY else fuse_colour(None if det is None else det.colour, self.net_probs,
                                                            self.cfg["colour_net"] or {})
        self.update_colour(vote, meas_closure)
        self.track_hold(flange, meas_closure)
        if self.just_released:
            self.just_released = False
            genuine = (self.hold_z is not None and self.hold_ticks >= self.cfg["nudge_min_hold"]
                       and self.hold_max_z - self.hold_z >= self.cfg["nudge_min_lift"])
            self.hold_z = None
            if self.cfg["drop_nudge"] and genuine and self.mode == POLICY:
                self.start_nudge(flange)
        self.tick += 1
        if det is not None and self.mode != CARRY and meas_closure <= self.cfg["grip_open"]:
            self.front_recent = (det.colour, self.tick)

        if self.mode == POLICY:
            self.mode_ticks += 1
            child = self.child()
            if hasattr(child, "predict_with_detection"):
                out = child.predict_with_detection(obs, dbg_info, det)
            else:
                out = child.predict_action(obs, dbg_info)
            arm = out[self.arm_key][0].detach().cpu().numpy().astype(float)
            hand = out[self.hand_key][0].detach().cpu().numpy().astype(float)
            if (arm.shape != (7,) or hand.shape != (17,) or not np.isfinite(arm).all()
                    or not np.isfinite(hand).all() or not np.isclose(np.linalg.norm(arm[3:]), 1., atol=.001)):
                return out  # preserve invalid proposals for the node to discard before publishing either command
            arm, hand = self.policy_action(child, arm, hand, flange, det, cube, meas_closure)
            if self.mode == POLICY and self.carry is not None:
                self.check_carry(flange, hand, obs.get("wrist_view_images"), meas_closure)
        action_mode = self.mode
        if self.mode == CARRY:
            self.mode_ticks += 1
            if dbg_info is not None:
                dbg_info["meta_carry"] = np.array([self.carry.phase, COLOURS.index(self.carry.colour)], np.int32)
            arm, hand = self.carry.act(flange, resume_hand=hand_meas if self.carry_rebase else None,
                                       hand_is_open=meas_closure <= self.cfg["grip_open"])
            self.carry_rebase = False
            if self.carry.done:
                self.mode, self.mode_ticks = POLICY, 0
                self.grasp, self.gate_closed, self.gate_wait = None, None, 0
                self.last_open_hand = self.lift_origin_z = None
                self.carry_needs_release = self.carry.aborted
                self.flange_hist.clear()
                self.unseen = self.open_ticks = 0
                self.wrist, self.lift_ticks = [], 0
                for c in self.children.values():
                    c.reset_policy()
                self.log("meta: back to the learned policy")
        elif self.mode == RECOVER:
            self.mode_ticks += 1
            arm, hand = self.recover_action(flange, det)
        elif self.mode == REOPEN:
            self.mode_ticks += 1
            arm = flange.copy()                 # hold where the arm is and open the hand
            hand = self.open_vec.copy()
            if self.mode_ticks >= self.cfg["reopen_ticks"]:
                self.mode, self.mode_ticks = POLICY, 0
                self.grasp, self.gate_closed = None, False
                self.flange_hist.clear()
                self.child().reset_policy()

        if self.cfg["box"]:
            arm[:3] = np.clip(arm[:3], self.box_lo, self.box_hi)
        self.cmd = arm.copy()
        if dbg_info is not None:
            dbg_info["meta_mode"] = np.array([action_mode], np.int32)
            dbg_info["meta_colour"] = np.array([COLOURS.index(self.colour), -1 if self.latched is None
                                                else COLOURS.index(self.latched)], np.int32)
            dbg_info["meta_det"] = (np.r_[cube, det.n_pixels, COLOURS.index(det.colour)] if det is not None
                                    else np.full(5, np.nan)).astype(np.float32)
            if self.colour_net is not None:
                dbg_info["meta_colour_net"] = (np.asarray(self.net_probs, np.float32) if self.net_probs is not None
                                               else np.full(3, np.nan, np.float32))
            dbg_info["meta_gate"] = np.array([bool(self.gate_closed), self.gate_wait], np.int32)
        return {self.arm_key: torch.from_numpy(np.asarray(arm, np.float64))[None],
                self.hand_key: torch.from_numpy(np.asarray(hand, np.float64))[None]}

    def policy_action(self, child, arm, hand, flange, det, cube, meas_closure):
        hand = self.grip_gate(hand, arm, flange)

        closure_cmd = self.closure(hand)
        # Compare the die with the expected die centre, not with the flange origin.
        if cube is not None:
            held_xyz = flange[:3] + Rotation.from_quat(flange[3:]).apply(self.geometry.die_in_flange)
        # grasp bookkeeping (on the gated command)
        if self.grasp is None and closure_cmd >= self.cfg["grip_close"]:
            nearby = cube is not None and np.linalg.norm(held_xyz - cube) < 0.12
            self.grasp = (flange[2], cube if nearby else None, det.colour if nearby else None)
            self.lift_origin_z, self.lift_ticks = None, 0
            self.wrist.clear()
        elif self.grasp is not None and closure_cmd <= self.cfg["grip_open"]:
            self.grasp = None

        # missed grasp: lifted, but the cube is still on the floor where it was
        if (self.cfg["reopen"] and self.measured_closed and self.grasp is not None
                and self.grasp[1] is not None and det is not None):
            rose = flange[2] - self.grasp[0]
            same = det.colour == self.grasp[2] and np.linalg.norm(cube - self.grasp[1]) < self.cfg["reopen_same_spot"]
            if rose > self.cfg["reopen_rise"] and same:
                self.mode, self.mode_ticks = REOPEN, 0
                self.log("meta: missed grasp -> reopen")
                return arm, hand  # predict_action takes over with REOPEN on this tick

        # stall / lost cube while the hand is open -> recover
        may_scan = not hasattr(child, "predict_with_detection") or child.phase == "FIND"
        open_hand = (may_scan and closure_cmd <= self.cfg["grip_open"] and not self.gate_wait
                     and meas_closure <= self.cfg["grip_open"])
        self.open_ticks = self.open_ticks + 1 if open_hand else 0
        self.unseen = self.unseen + 1 if open_hand and det is None else 0
        if self.cfg["recover"] and open_hand and self.mode_ticks > 10:
            if self.unseen >= self.cfg["unseen_ticks"]:
                self.start_recover("cube unseen", flange, look=True)
            elif self.open_ticks >= self.cfg["stall_ticks"] and cube is not None:
                hist = np.asarray(self.flange_hist)[-self.cfg["stall_ticks"]:]
                stalled = np.max(np.linalg.norm(hist - hist.mean(0), axis=1)) < self.cfg["stall_dist"]
                near = (np.linalg.norm(held_xyz[:2] - cube[:2]) < self.cfg["near_cube_xy"]
                        and abs(held_xyz[2] - cube[2]) < self.cfg["near_cube_dz"])
                if stalled and not near:
                    self.start_recover("stall", flange, cube=cube)
        return arm, hand

    def drop_offset(self):
        ref = getattr(self.geometry, "demo_tray_median", None)
        if ref is None:
            ref = self.meta["geometry"].get("demo_tray_median")
        if not self.cfg["drop_follow_tray"] or getattr(self, "tray_pose", None) is None or ref is None:
            return None
        ref = np.asarray(ref["median"] if isinstance(ref, dict) else ref, float)
        d = self.tray_pose[:2] - ref[:2]
        n = float(np.linalg.norm(d))
        cap = self.cfg["drop_follow_max"]
        return d if n <= cap else d * (cap / n)

    def check_carry(self, flange, hand, wrist, meas_closure):
        """H1: a confirmed lift (measured hand closed, flange risen) -> wrist colour -> scripted carry."""
        closed = meas_closure >= self.cfg["grip_close"] and self.closure(hand) >= self.cfg["grip_close"]
        if self.carry_needs_release:
            if meas_closure <= self.cfg["grip_open"] and self.closure(hand) <= self.cfg["grip_open"]:
                self.carry_needs_release = False
            return
        if self.grasp is None or meas_closure <= self.cfg["grip_open"]:
            self.lift_origin_z = None
        elif closed and self.lift_origin_z is None:
            self.lift_origin_z = flange[2]
        if not closed or self.lift_origin_z is None or flange[2] - self.lift_origin_z < self.cfg["lift_confirm_dz"]:
            self.wrist, self.lift_ticks, self.gaps = [], 0, []
            return
        self.lift_ticks += 1
        if self.cfg["lift_min_finger_gap"] is not None:
            hand_meas = getattr(self, "_hand_meas", None)
            gap = (float(np.mean(np.asarray(hand)[self.flex] - hand_meas[self.flex]))
                   if hand_meas is not None else -np.inf)
            self.gaps = (getattr(self, "gaps", []) + [gap])[-3:]
            if sum(g > self.cfg["lift_min_finger_gap"] for g in self.gaps) < 2:
                return
        if (self.cfg["carry_colour"] == "front_then_wrist" and self.front_recent is not None
                and self.tick - self.front_recent[1] <= self.cfg["front_fresh_ticks"]):
            colour = self.front_recent[0]
            self.front_recent = None      # one carry per front observation
            self.start_carry(colour, "front camera, fresh", flange, hand)
            return
        vote = None
        if wrist is not None:
            chw = wrist[0].detach().cpu().numpy()
            rgb = (chw.transpose(1, 2, 0) * 255).round().clip(0, 255).astype(np.uint8)
            vote, _ = self.det.held_colour(rgb)
        self.wrist.append(vote)
        n = self.cfg["wrist_votes"]
        colour = None
        if vote is not None and len(self.wrist) >= n and len(set(self.wrist[-n:])) == 1:
            colour, why = self.wrist[-1], "wrist"
        elif self.lift_ticks >= self.cfg["wrist_wait"]:
            colour, why = (self.latched or self.colour), "front/operator fallback"
        if colour is None:
            return
        self.start_carry(colour, why, flange, hand)

    def start_carry(self, colour, why, flange, hand):
        only = self.cfg.get("hybrid_colours")
        if only is not None and colour not in only:
            self.carry_needs_release = True        # the learned policy keeps this cube; re-arm after its release
            self.wrist, self.lift_ticks = [], 0
            self.log(f"meta: lift confirmed, colour {colour} ({why}) -> learned policy carries")
            return
        self.carry.start(colour, flange, hand, self.drop_offset())
        self.mode, self.mode_ticks = CARRY, 0
        self.log(f"meta: lift confirmed, colour {colour} ({why}) -> scripted carry")

    def grip_gate(self, hand, arm, flange):
        mode = self.cfg["grip"]
        if mode == "off":
            return hand
        c = self.closure(hand)
        pending = self.gate_closed or self.gate_wait > 0
        want = c > self.cfg["grip_open"] if pending else c >= self.cfg["grip_close"]
        if want and not self.gate_closed:
            hist = np.asarray(self.flange_hist)
            moved = np.max(np.linalg.norm(hist[-4:] - hist[-1], axis=1)) if len(hist) >= 4 else np.inf
            track = np.linalg.norm(arm[:3] - flange[:3])
            settled = moved < self.cfg["settle_dist"] and track < self.cfg["settle_track"]
            self.gate_wait += 1
            if settled or self.gate_wait >= self.cfg["settle_max_wait"]:
                self.gate_closed, self.gate_wait = True, 0
        elif not want:
            self.gate_closed, self.gate_wait = False, 0
        if mode == "snap":
            return (self.close_vec if self.gate_closed else self.open_vec).copy()
        if not self.gate_closed:
            if not want:
                self.last_open_hand = hand.copy()
                return hand
            return (self.last_open_hand if self.last_open_hand is not None else self.open_vec).copy()
        return hand

    def recover_action(self, flange, det):
        target = self.waypoints[0]
        pos = step_towards(self.cmd[:3], target[:3], self.cfg["recover_step"])
        quat = slerp_step(self.cmd[3:], target[3:], self.cfg["recover_rot_step"])
        arm = np.r_[pos, quat]
        at = (np.linalg.norm(flange[:3] - target[:3]) < self.cfg["recover_tol"]
              and quat_angle(flange[3:], target[3:]) < 0.12)
        self.recover_dwell = self.recover_dwell + 1 if at else 0
        done = False
        if self.recover_dwell >= self.cfg["recover_dwell"]:
            self.recover_dwell = 0
            if (det is not None and not self.nudging) or len(self.waypoints) == 1:
                done = True                     # at home (or seeing the cube): hand back to the child
            else:
                self.waypoints.pop(0)           # cube still unseen: next look-around waypoint
        if done or self.mode_ticks >= self.cfg["recover_timeout"]:
            self.mode, self.mode_ticks = POLICY, 0
            self.flange_hist.clear()
            self.unseen = 0
            self.open_ticks = 0
            for c in self.children.values():
                c.reset_policy()
            self.log("meta: nudge done" if self.nudging else "meta: recover done")
            self.nudging = False
        return arm, self.home_hand.copy()
