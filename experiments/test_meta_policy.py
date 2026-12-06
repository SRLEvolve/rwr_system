"""CPU tests for the same predict_action and chunk playback paths used at the station."""
from collections import deque
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import h5py
import numpy as np
from scipy.spatial.transform import Rotation
import pytest
import torch

import meta_policy as meta
from t2wm_policy import T2wmPolicy


# Flange-down XYZW. A seated cube is 14 cm forward and 15.9 cm below the flange.
SEAT = np.array([.40, -.02, .176, 1., 0., 0., 0.])
CUBE = np.array([.54, -.008, .017])
HOME = np.array([.36, -.08, .30, 1., 0., 0., 0.])
OPEN = np.linspace(-.2, .2, 17)
CLOSE = OPEN + .8
IMAGE = torch.from_numpy(np.zeros((1, 3, 224, 224), np.float32))


def offset(arm, xyz):
    result = arm.copy()
    result[:3] += xyz
    return result


def hit(colour="red", xyz=CUBE, pixels=300):
    return SimpleNamespace(colour=colour, xyz=np.array(xyz), n_pixels=pixels)


class Detector:
    def __init__(self, geometry):
        self.geo = geometry
        self.detection = None
        self.fits = 0

    def fit_tray(self, rgb):
        assert rgb.shape == (224, 224, 3) and rgb.dtype == np.uint8
        self.fits += 1
        return np.zeros(3), .8

    def locate(self, rgb):
        return self.detection

    def held_colour(self, rgb):
        assert rgb.shape == (224, 224, 3) and rgb.dtype == np.uint8
        return self.wrist_colours.popleft(), {}


class ScriptedChild:
    def __init__(self):
        self.commands = deque()
        self.colour_name = "red"
        self.calls = self.resets = 0

    def set_colour(self, colour):
        self.colour_name = colour

    def reset_policy(self):
        self.resets += 1

    def predict_action(self, obs, dbg_info):
        self.calls += 1
        if self.commands:
            arm, hand = self.commands.popleft()
        else:
            arm, hand = obs["qpos_arm"][0].numpy(), OPEN
        return {"actions_arm": torch.as_tensor(arm)[None], "actions_hand": torch.as_tensor(hand)[None]}


class Station:
    def __init__(self, policy, children):
        self.policy, self.children = policy, children
        self.child = children.get("all")

    def tick(self, arm=SEAT, hand=OPEN, detection=None):
        self.policy.det.detection = detection
        obs = {"qpos_arm": torch.tensor(arm, dtype=torch.float32)[None],
               "qpos_hand": torch.tensor(hand, dtype=torch.float32)[None],
               "side_view_images": IMAGE, "wrist_view_images": IMAGE}
        self.dbg = {}
        result = self.policy.predict_action(obs, self.dbg)
        # Exactly the node's batch removal and CPU conversion, including the hand dimension.
        arm, hand = [result[key][0].cpu().numpy() for key in ("actions_arm", "actions_hand")]
        assert arm.shape == (7,) and hand.shape == (17,)
        assert np.isfinite(arm).all() and np.isfinite(hand).all()
        assert np.linalg.norm(arm[3:]) == pytest.approx(1., abs=1e-3)
        return arm, hand


@pytest.fixture
def station(tmp_path, monkeypatch):
    monkeypatch.setattr(meta, "CubeDetector", Detector)

    def make(*, real_offset=(0., 0.), mode="none", carry=None, **settings):
        names = meta.COLOURS if mode == "router" else ("all",)
        children = {name: ScriptedChild() for name in names}
        cfg = {"colour_mode": mode, "recover": False, "reopen": False, "grip": "off",
               "children": {name: {"ckpt": f"{name}/checkpoints/child.pth"} for name in names},
               **settings}
        geo = {"open": OPEN.tolist(), "close": CLOSE.tolist(), "preshape": OPEN.tolist(), "FLEXION": [6, 7, 9, 10],
               "front_size": [960, 540], "front_K": [700, 700, 480, 270], "cam_pos": [0., 0., .6],
               "cam_mat": np.eye(3).tolist(), "surveyed_tray": [0., 0., 0.], "ramp_quads": {}, "wrist": {},
               "table_z": .017, "playfield_floor_centre": [.5, 0., 0.], "playfield_half": [.18, .23],
               "die_corner_radius": .005, "die_width": .07,
               "die_in_flange": [.14, -.012, .159], "real_offset_xy": list(real_offset)}
        bundle = {"geometry": geo, "home_flange": HOME.tolist(), "home_hand": OPEN.tolist(),
                  "workspace": {"lo": [.2, -.3, .08], "hi": [.8, .3, .45]}, "variants": {"test": cfg}}
        if carry is not None:
            bundle["carry"] = carry
        path = tmp_path / "run" / "checkpoints" / "test.pth"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        (path.parent.parent / "meta.json").write_text(json.dumps(bundle))
        load = lambda ckpt: children[Path(ckpt).parent.parent.name]
        return Station(meta.MetaPolicy(path, load, log=lambda msg: None), children)
    return make


def test_router_requires_consecutive_open_ticks_and_a_release(station):
    s = station(mode="router", latch_ticks=3, relatch_ticks=2, min_pixels_224=120)
    for det in (hit("blue"), None, hit("blue"), hit("blue", pixels=1), hit("blue"), hit("blue")):
        s.tick(detection=det)
        assert s.policy.latched is None
    s.tick(detection=hit("blue"))
    assert s.policy.latched == "blue" and s.children["blue"].calls == 1
    assert s.children["blue"].colour_name == "blue"
    for _ in range(4):
        s.tick(detection=hit("yellow"))
    assert s.policy.latched == "blue"
    s.children["blue"].commands.extend([(SEAT, CLOSE), (SEAT, OPEN)])
    s.tick(detection=hit("yellow"))
    s.tick(hand=CLOSE, detection=hit("yellow"))
    s.tick(detection=hit("yellow"))
    assert s.policy.latched == "blue"
    s.tick(detection=hit("yellow"))
    assert s.policy.latched == "yellow" and s.children["yellow"].calls == 1


@pytest.mark.parametrize("reset_before_open", [True, False])
def test_stale_reset_and_start_episode(station, reset_before_open):
    s = station(mode="router", latch_ticks=2, relatch_ticks=2)
    s.policy.set_colour("yellow")
    s.tick(detection=hit("blue"))
    s.policy.reset_policy()
    s.tick(detection=hit("blue"))
    assert s.policy.latched is None
    s.tick(detection=hit("blue"))
    assert s.policy.latched == "blue"
    s.children["blue"].commands.append((SEAT, CLOSE))
    s.tick(detection=hit("blue"))
    s.tick(hand=CLOSE)
    if not reset_before_open:
        s.tick(hand=OPEN, detection=hit("red"))
    s.policy.reset_policy()
    assert s.policy.latched == "blue" and s.policy.det.fits == 1
    s.tick(detection=hit("red"))
    assert s.policy.latched == "blue"
    s.tick(detection=hit("red"))
    assert s.policy.latched == "red"
    old_detector = s.policy.det
    s.policy.start_episode()
    assert s.policy.latched is None and s.policy.colour == "yellow"
    s.tick()
    assert s.policy.det is not old_detector and s.policy.det.fits == 1


def test_new_condition_flushes_old_action_history(station):
    s = station(mode="conditioned", latch_ticks=1)
    s.tick()
    resets = s.child.resets
    s.tick(detection=hit("blue"))
    assert s.child.colour_name == "blue" and s.child.resets == resets + 1
    s.tick(detection=hit("blue"))
    assert s.child.resets == resets + 1


@pytest.mark.parametrize("grip", ["delay", "snap"])
def test_gate_waits_for_measured_settling(station, grip):
    s = station(grip=grip)
    approach = offset(SEAT, [0., 0., .10])
    s.child.commands.extend([(SEAT, OPEN)] + [(SEAT, CLOSE)] * 6)
    for arm in (approach, approach, SEAT, approach, SEAT, SEAT):
        _, hand = s.tick(arm)
        np.testing.assert_allclose(hand, OPEN)
    # The complete four-sample window must be quiet.
    _, hand = s.tick(SEAT)
    np.testing.assert_allclose(hand, OPEN)
    s.child.commands.append((SEAT, CLOSE))
    np.testing.assert_allclose(s.tick(SEAT)[1], CLOSE)


@pytest.mark.parametrize("grip", ["snap", "delay"])
def test_gate_hysteresis_and_max_wait(station, grip):
    s = station(grip=grip, settle_max_wait=4)
    far = offset(SEAT, [0., .1, 0.])
    band = OPEN + .48*(CLOSE-OPEN)
    for proposal in (CLOSE, band, CLOSE, band, band, OPEN, CLOSE):
        s.child.commands.append((far, proposal))
    for _ in range(3):
        np.testing.assert_allclose(s.tick()[1], OPEN)
    assert np.max(s.tick()[1] - OPEN) > .3
    assert s.policy.gate_closed
    s.tick()
    assert s.policy.gate_closed
    s.tick()
    assert not s.policy.gate_closed
    np.testing.assert_allclose(s.tick()[1], OPEN)


def test_stale_reset_during_carry_keeps_closed_hand(station):
    s = station(grip="delay", settle_max_wait=12)
    for _ in range(4):
        s.tick()
    s.child.commands.append((SEAT, CLOSE))
    np.testing.assert_allclose(s.tick()[1], CLOSE)
    s.policy.reset_policy()
    s.child.commands.append((offset(SEAT, [0., 0., .1]), CLOSE))
    np.testing.assert_allclose(s.tick(hand=CLOSE)[1], CLOSE)


@pytest.mark.parametrize("outcome", ["miss", "occluded", "moves_xy", "rises", "other_colour", "no_lift", "hand_lags"])
def test_grasp_approach_close_and_lift(station, outcome):
    # Detector frame has a calibration offset. D3 returns sim-world XYZ at the die, not flange XYZ.
    correction = np.array([-.13, .04, 0.])
    s = station(reopen=True, reopen_ticks=3, real_offset=correction[:2])
    observed = CUBE - correction
    before = hit(xyz=observed)
    lift = offset(SEAT, [0., 0., .09])
    s.child.commands.extend([(SEAT, OPEN), (SEAT, CLOSE), (lift, CLOSE), (lift, CLOSE)])
    s.tick(offset(SEAT, [0., 0., .06]), detection=before)
    s.tick(SEAT, detection=before)
    np.testing.assert_allclose(s.dbg["meta_det"][:3], CUBE)
    np.testing.assert_array_equal(before.xyz, observed)
    measured = OPEN if outcome == "hand_lags" else CLOSE
    _, hold = s.tick(SEAT, measured, before)
    np.testing.assert_allclose(hold, CLOSE)
    after = {"miss": before, "occluded": None, "moves_xy": hit(xyz=observed + [.09, 0., 0.]),
             "rises": hit(xyz=observed + [0., 0., .09]), "other_colour": hit("blue", observed),
             "no_lift": before, "hand_lags": before}[outcome]
    arm, hand = s.tick(SEAT if outcome == "no_lift" else lift, measured, after)
    if outcome != "miss":
        assert s.policy.mode == meta.POLICY
        np.testing.assert_allclose(hand, CLOSE)
        return
    np.testing.assert_allclose(arm, lift)
    np.testing.assert_allclose(hand, OPEN)
    assert s.policy.mode == meta.REOPEN
    resets = s.child.resets
    for _ in range(2):
        np.testing.assert_allclose(s.tick(lift, OPEN, before)[1], OPEN)
    assert s.child.calls == 4 and s.child.resets == resets + 1
    s.tick(lift, OPEN, before)
    assert s.child.calls == 5 and s.policy.mode == meta.POLICY


@pytest.mark.parametrize("visible", [True, False])
def test_recovery_stall_or_unseen_and_handoff(station, visible):
    s = station(recover=True, stall_ticks=12, unseen_ticks=14, recover_dwell=2)
    hover = offset(HOME, [.10, .13, 0.])
    det = hit() if visible else None
    # Release over the ramp, then the child continues commanding a distant point while the flange stalls.
    wild = offset(hover, [.14, -.10, .03])
    s.child.commands.extend([(hover, CLOSE)] + [(wild, OPEN)] * 20)
    s.tick(hover, CLOSE, hit())
    arm = hover
    for _ in range(18):
        arm, _ = s.tick(hover, OPEN, det)
        if s.policy.mode == meta.RECOVER:
            break
    assert s.policy.mode == meta.RECOVER
    assert np.linalg.norm(arm[:3]-hover[:3]) <= s.policy.cfg["recover_step"] + 1e-6
    assert len(s.policy.waypoints) == (1 if visible else 3)
    calls, resets = s.child.calls, s.child.resets
    for _ in range(45):
        prev = arm
        arm, hand = s.tick(prev, OPEN, det)
        assert np.linalg.norm(arm[:3]-prev[:3]) <= s.policy.cfg["recover_step"] + 1e-6
        np.testing.assert_allclose(hand, OPEN)
        assert s.child.calls == calls
        if s.policy.mode == meta.POLICY:
            break
    assert s.policy.mode == meta.POLICY and s.child.resets == resets + 1
    s.tick(arm, OPEN, det)
    assert s.child.calls == calls + 1


def test_recovery_timeout_returns_control(station):
    s = station(recover=True, recover_timeout=3, unseen_ticks=2)
    for _ in range(25):
        s.tick()
        if s.policy.mode == meta.RECOVER:
            break
    calls = s.child.calls
    for _ in range(3):
        s.tick()
    assert s.policy.mode == meta.POLICY and s.child.calls > calls


def test_stall_during_grasp_attempt_does_not_interrupt_child(station):
    s = station(recover=True, grip="delay", settle_max_wait=5, stall_ticks=11)
    for _ in range(16):
        s.tick(detection=hit())
    assert s.policy.mode == meta.POLICY
    distant = hit(xyz=CUBE + [.2, 0., 0.])
    for _ in range(6):
        s.child.commands.append((offset(SEAT, [0., 0., .09]), CLOSE))
        s.tick(detection=distant)
        assert s.policy.mode == meta.POLICY


def test_unseen_during_closed_carry_does_not_count_towards_recovery(station):
    s = station(recover=True, unseen_ticks=4, stall_ticks=6)
    s.child.commands.extend([(HOME, CLOSE)] * 18)
    for _ in range(18):
        s.tick(HOME, CLOSE)
    for _ in range(3):
        s.tick(HOME, OPEN)
        assert s.policy.mode == meta.POLICY
    s.tick(HOME, OPEN)
    assert s.policy.mode == meta.RECOVER


def test_action_box_preserves_orientation_and_hand(station):
    s = station()
    outside = offset(SEAT, [1., -.6, 1.])
    s.child.commands.append((outside, CLOSE))
    arm, hand = s.tick()
    np.testing.assert_allclose(arm[:3], [.79, -.29, .44])
    np.testing.assert_array_equal(arm[3:], outside[3:])
    np.testing.assert_array_equal(hand, CLOSE)


def test_shortest_arc_step_across_quaternion_sign():
    q = np.array([0., 0., 0., 1.])
    target = -np.array([0., 0., np.sin(.4), np.cos(.4)])
    first = meta.slerp_step(q, target, .08)
    np.testing.assert_allclose(first, [0., 0., np.sin(.04), np.cos(.04)])
    for _ in range(10):
        first = meta.slerp_step(first, target, .08)
    np.testing.assert_allclose(first, -target)
    np.testing.assert_allclose(meta.slerp_step(first, -first, .08), first)


def player(chunks, mode, speed):
    p = T2wmPolicy.__new__(T2wmPolicy)
    p.mode, p.dev, p.colour, p.ens_k = mode, "cpu", torch.tensor([1]), .01
    p.fb = np.array([.003, -.004, .01], dtype=np.float32)
    p.hb = np.linspace(-.02, .02, 17, dtype=np.float32)
    p.encode = lambda imgs: torch.zeros(1)
    source = iter(chunks)
    p.pol = lambda z, pose, colour: torch.from_numpy(next(source))[None]
    p.reset_policy()
    p.set_speed(speed)
    return p


def random_chunks():
    rng = np.random.default_rng(20261205)
    chunks = rng.normal(size=(36, 10, 24)).astype(np.float32)
    chunks[:, :, 3:7] /= np.linalg.norm(chunks[:, :, 3:7], axis=-1, keepdims=True)
    return chunks


@pytest.mark.parametrize("mode", ["ens", "first"])
def test_speed_one_is_bit_identical_to_old_history(mode):
    chunks = random_chunks()
    p = player(chunks, mode, 1.)
    image = np.zeros((3, 8, 8), dtype=np.float32)
    for t, chunk in enumerate(chunks):
        if mode == "first":
            a = chunk[0].copy()
        else:
            history = [(i, chunks[i]) for i in range(t+1) if t-i < len(chunks[i])]
            for i, c in history:
                assert p.idx(i) == t-i
                assert p.row(c, p.idx(i)).tobytes() == c[t-i].tobytes()
            acts = np.stack([c[t-i] for i, c in history])
            w = np.exp(-p.ens_k * np.arange(len(acts)))
            w /= w.sum()
            q = acts[:, 3:7] * np.sign((acts[:, 3:7] * acts[-1:, 3:7]).sum(-1, keepdims=True))
            a = (w[:, None] * acts).sum(0)
            a[3:7] = (w[:, None] * q).sum(0)
            a[3:7] /= np.linalg.norm(a[3:7])
        arm, hand, raw = p.act(image, image, SEAT, OPEN)
        assert arm.tobytes() == (a[:7].astype(np.float64) - np.r_[p.fb, np.zeros(4)]).tobytes()
        assert hand.tobytes() == (a[7:].astype(np.float64) - p.hb).tobytes()
        np.testing.assert_array_equal(raw, chunk)


@pytest.mark.parametrize("mode", ["first", "ens"])
@pytest.mark.parametrize("speed", [.5, 1.5])
def test_fractional_playback_from_measured_origin_and_expiry(mode, speed):
    chunks = np.tile(np.r_[SEAT, OPEN], (18, 4, 1)).astype(np.float32)
    chunks[:, :, 0] = SEAT[0] + np.arange(1, 5)*.02
    chunks[:, 1::2, 3:7] *= -1
    p = player(chunks, mode, speed)
    p.fb[:] = 0.
    p.hb[:] = 0.
    image = np.zeros((3, 8, 8), dtype=np.float32)
    for t in range(len(chunks)):
        arm, _, _ = p.act(image, image, SEAT, OPEN)
        indices = [(t-t0+1)*speed-1 for t0 in range(t+1) if (t-t0+1)*speed-1 <= 3]
        if mode == "first":
            indices = indices[-1:]
        else:
            assert len(p.hist) == len(indices)
        weights = np.exp(-p.ens_k * np.arange(len(indices)))
        expected = SEAT[0] + .02*np.average(np.array(indices)+1, weights=weights)
        assert arm[0] == pytest.approx(expected, abs=1e-6)
        assert abs(np.dot(arm[3:], SEAT[3:])) == pytest.approx(1.)


@pytest.fixture
def node(monkeypatch):
    # Reuse the repo's ROS-free class loader. The callbacks and publication checks are production code.
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "tests/offline"))
    from test_simple_recording_controls import load_class
    path = root / "experiments/model_inference_node.py"
    cls = load_class(path, "PolicyPlayerAgent", __file__=str(path), np=np, os=os, torch=torch,
                     ROSString=object, Float32MultiArray=object, PoseStamped=object,
                     rclpy=SimpleNamespace(time=SimpleNamespace(Time=SimpleNamespace(from_msg=lambda msg: msg))),
                     numpy_to_float32_multiarray=lambda a: a.copy(), get_policy_from_ckpt=lambda path: path)
    n = cls.__new__(cls)
    n.actions_cfg = {"actions_arm": {}, "actions_hand": {}}
    n.hand_qpos_dim = 17
    n.get_logger = Mock()
    n.get_clock = Mock()
    n.get_clock.return_value.now.return_value.nanoseconds = 1000
    n.get_clock.return_value.now.return_value.to_msg.return_value = SimpleNamespace(nanoseconds=1000)
    n.log_filename = "node.h5"
    n.pose_message = lambda a, stamp: a.copy()
    n.action_pubs = {k: Mock() for k in n.actions_cfg}
    n.control_pubs = {k: Mock() for k in n.actions_cfg}
    return n


def test_node_records_meta_debug_and_commands(node, station, tmp_path):
    from threading import Lock

    s = station()
    node.policy = s.policy
    node.arm_init_deadline = node.policy_stamp = None
    node.running_policy = True
    node.obs_values = {"qpos_arm": SEAT, "qpos_hand": OPEN}
    obs = {**node.obs_values, "side_view_images": IMAGE[0].numpy(), "wrist_view_images": IMAGE[0].numpy()}
    node.get_current_observations = lambda: (obs, {})
    node._last_obs_invalidation_gen = node.obs_invalidation_gen = 0
    node.lock = Lock()
    node.observation_problems = lambda stamps: []
    node.logfile_root = str(tmp_path)
    node.log_images = "none"
    node.step_idx = 0
    with h5py.File(tmp_path / "node.h5", "w") as node.log_file:
        node.run_policy_cb()
    node.log_file = None
    with h5py.File(tmp_path / "node.h5") as log:
        assert set(log["step_0/dbg"]) == {"meta_mode", "meta_colour", "meta_gate", "meta_det"}
        assert log["step_0/dbg/meta_mode"][0] == meta.POLICY
        assert np.isnan(log["step_0/dbg/meta_det"][:]).all()
        np.testing.assert_allclose(log["step_0/actions/actions_arm"][:], SEAT)
        np.testing.assert_allclose(log["step_0/actions/actions_hand"][:], OPEN)
    assert all(pub.publish.call_count == 1 for pub in node.control_pubs.values())


@pytest.mark.parametrize("fault", ["infinite_xyz", "bad_quaternion", "nan_hand", "short_hand"])
def test_node_discards_invalid_child_proposals_before_any_publish(node, station, fault):
    s = station(grip="snap")
    arm, hand = SEAT.copy(), CLOSE.copy()
    if fault == "infinite_xyz":
        arm[0] = np.inf
    elif fault == "bad_quaternion":
        arm[3:] = 0.
    elif fault == "nan_hand":
        hand[6] = np.nan
    else:
        hand = hand[:8]
    node.policy = s.policy
    resets = s.child.resets
    s.child.commands.append((arm, hand))
    result = s.policy.predict_action({"qpos_arm": torch.tensor(SEAT)[None], "qpos_hand": torch.tensor(OPEN)[None],
                                      "side_view_images": IMAGE, "wrist_view_images": IMAGE})
    assert node.publish({k: result[k][0].cpu().numpy() for k in node.actions_cfg}) is False
    assert s.child.resets == resets + 1
    assert all(not pub.publish.called for pub in (*node.action_pubs.values(), *node.control_pubs.values()))


def test_node_uses_one_encoder_for_students_and_ordinary_loader_for_il(node, monkeypatch, tmp_path):
    import t2wm_policy

    encoder = object()
    loads = []
    def student(ckpt, **kwargs):
        loads.append(kwargs["encoder"])
        return SimpleNamespace(enc=encoder)
    monkeypatch.setattr(t2wm_policy, "T2wmPolicy", student)
    node.cube_colour = "red"
    node.get_parameter = lambda key: SimpleNamespace(value="auto")
    for run in ("blue_student", "yellow_student", "il"):
        ckpt = tmp_path / run / "checkpoints" / "student.pth"
        ckpt.parent.mkdir(parents=True)
        ckpt.touch()
        if run == "il":
            assert node.load_policy(str(ckpt)) == str(ckpt)
        else:
            (ckpt.parent.parent / "t2wm.json").write_text("{}")
            assert node.load_policy(str(ckpt)).enc is encoder
    assert loads == [None, encoder]


@pytest.mark.parametrize("meta_episode", [True, False])
def test_node_starts_policy_before_snapshotting_episode(node, meta_episode):
    events = []
    node.policy = SimpleNamespace(reset_policy=lambda: events.append("reset"))
    if meta_episode:
        node.policy.start_episode = lambda: events.append("episode")
    node.arm_init_deadline = None
    node.arm_init_failed = node.running_policy = False
    node.decision_needed = lambda: False
    node.start_episode_recording = lambda: events.append("record")
    node.start_logging = lambda: events.append("log")
    node.publish_state = Mock()
    node.command_callback(SimpleNamespace(data="start"))
    assert events == ["episode" if meta_episode else "reset", "record", "log"]
    assert node.running_policy


@pytest.mark.parametrize("xyz,quat", [([np.nan, 0., .2], SEAT[3:]), (SEAT[:3], [0., 0., 0., 0.])])
def test_invalid_measured_pose_invalidates_observation(node, xyz, quat):
    from threading import Lock

    node.lock = Lock()
    node.obs_stamps = {"qpos_arm": 1}
    node.obs_values = {"qpos_arm": SEAT}
    node.obs_invalidation_gen = 0
    node.arm_command_frame = "world"
    pose = SimpleNamespace(position=SimpleNamespace(**dict(zip("xyz", xyz))),
                           orientation=SimpleNamespace(**dict(zip("xyzw", quat))))
    node.arm_obs_callback(SimpleNamespace(pose=pose, header=SimpleNamespace(frame_id="world")), "qpos_arm")
    assert node.obs_stamps["qpos_arm"] is None and node.obs_values["qpos_arm"] is None
    assert node.obs_invalidation_gen == 1


def carry_spec(**options):
    return {"drop": {c: offset(HOME, [.06, y, -.03]).tolist()
                     for c, y in zip(meta.COLOURS, [0., .12, -.12])}, **options}


def propose_closed(s, flange, measured=CLOSE):
    child = s.children[s.policy.colour] if s.policy.cfg["colour_mode"] == "router" else s.child
    child.commands.append((flange, CLOSE))
    return s.tick(flange, measured)


def test_hybrid_needs_measured_close_then_measured_rise(station):
    s = station(hybrid=True, lift_min_finger_gap=None, carry_colour="wrist", carry=carry_spec(), wrist_votes=1)
    s.policy.det.wrist_colours = deque(["blue"])
    propose_closed(s, SEAT, OPEN)
    high = offset(SEAT, [0., 0., .07])
    propose_closed(s, high, OPEN)
    propose_closed(s, high)                 # first measured closure here, after the early rise
    assert s.policy.mode == meta.POLICY
    propose_closed(s, offset(high, [0., 0., .039]))
    assert s.policy.mode == meta.POLICY and len(s.policy.det.wrist_colours) == 1
    propose_closed(s, offset(high, [0., 0., .042]))
    assert s.policy.mode == meta.CARRY and s.policy.carry.colour == "blue"


@pytest.mark.parametrize(("votes", "selected"), [
    (["yellow", "yellow", "yellow"], "yellow"),
    (["red", None, "red", "red", None], "blue"),
    (["red", "yellow", "red", "yellow", None], "blue"),
    ([None]*5, "blue"),
])
def test_hybrid_votes_and_front_fallback(station, votes, selected):
    s = station(hybrid=True, lift_min_finger_gap=None, carry_colour="wrist", carry=carry_spec(), latch_ticks=1, wrist_votes=3, wrist_wait=5)
    s.tick(detection=hit("blue"))
    propose_closed(s, SEAT)
    s.policy.det.wrist_colours = deque(votes)
    for i in range(len(votes)):
        propose_closed(s, offset(SEAT, [0., 0., .06]))
        if i+1 < len(votes):
            assert s.policy.mode == meta.POLICY
    assert s.policy.mode == meta.CARRY and s.policy.carry.colour == selected


def test_hybrid_travels_to_wrist_drop_then_hands_back(station):
    import scripted_carry as carry

    s = station(mode="router", hybrid=True, lift_min_finger_gap=None, carry_colour="wrist", carry=carry_spec(carry_z=.60, retreat_dz=.3),
                grip="delay", wrist_votes=1, latch_ticks=1)
    s.tick(detection=hit("red"))
    for _ in range(4):
        propose_closed(s, SEAT)
    s.policy.det.wrist_colours = deque(["yellow"])
    arm, hand = propose_closed(s, offset(SEAT, [0., 0., .06]))
    assert s.policy.mode == meta.CARRY
    calls = [c.calls for c in s.children.values()]
    resets = [c.resets for c in s.children.values()]
    phases = []
    while s.policy.mode == meta.CARRY and len(phases) < 150:
        phase = s.policy.carry.phase
        phases.append(phase)
        prev = arm
        arm, hand = s.tick(arm, hand, hit("blue"))
        assert s.dbg["meta_mode"][0] == meta.CARRY
        np.testing.assert_array_equal(s.dbg["meta_carry"], [phase, meta.COLOURS.index("yellow")])
        assert np.all(arm[:3] <= s.policy.box_hi + 1e-8) and np.all(arm[:3] >= s.policy.box_lo - 1e-8)
        assert np.linalg.norm(arm[:3]-prev[:3]) <= .025001
        if phase < carry.OPEN:
            np.testing.assert_allclose(hand, CLOSE)
        else:
            np.testing.assert_allclose(hand, OPEN)
        if phase == carry.OPEN:
            np.testing.assert_allclose(arm[:3], s.policy.carry.drop["yellow"][:3], atol=.03)
    assert set(phases) == set(range(carry.DONE))
    assert phases.count(carry.OPEN) == 6
    assert s.policy.mode == meta.POLICY
    np.testing.assert_allclose(arm[:3], HOME[:3], atol=.03)
    assert [c.calls for c in s.children.values()] == calls
    assert [c.resets for c in s.children.values()] == [n+1 for n in resets]
    s.tick(arm, hand, hit("blue"))
    assert sum(c.calls for c in s.children.values()) == sum(calls)+1


def test_hybrid_never_opens_on_stalled_travel_and_does_not_retry_same_grasp(station):
    s = station(hybrid=True, lift_min_finger_gap=None, carry_colour="wrist", carry=carry_spec(phase_timeout=4, settle_timeout=3), wrist_votes=1)
    s.policy.det.wrist_colours = deque(["red"]*20)
    propose_closed(s, SEAT)
    high = offset(SEAT, [0., 0., .06])
    propose_closed(s, high)
    assert s.policy.mode == meta.CARRY
    for _ in range(30):
        if s.policy.mode == meta.POLICY:
            break
        _, hand = s.tick(high, CLOSE)
        np.testing.assert_allclose(hand, CLOSE)
    assert s.policy.mode == meta.POLICY
    np.testing.assert_allclose(s.policy.carry.act(high)[1], CLOSE)
    for dz in [0., .05, .08]:
        propose_closed(s, offset(high, [0., 0., dz]))
        assert s.policy.mode == meta.POLICY
    s.tick(SEAT, OPEN)
    propose_closed(s, SEAT)
    propose_closed(s, high)
    assert s.policy.mode == meta.CARRY


def test_hybrid_stale_pause_preserves_carry_and_rebases_on_feedback(station, node):
    s = station(hybrid=True, lift_min_finger_gap=None, carry_colour="wrist", carry=carry_spec(), wrist_votes=1)
    s.policy.det.wrist_colours = deque(["yellow"])
    propose_closed(s, SEAT)
    high = offset(SEAT, [0., 0., .08])
    propose_closed(s, high)
    calls = s.child.calls
    node.policy = s.policy
    node.discard_actions("stale wrist")
    shifted = offset(high, [.06, 0., 0.])
    arm, hand = s.tick(shifted, CLOSE)
    assert s.policy.mode == meta.CARRY and s.policy.carry.colour == "yellow"
    assert s.child.calls == calls
    np.testing.assert_allclose(hand, CLOSE)
    assert np.linalg.norm(arm[:3]-shifted[:3]) <= .015001
    s.policy.start_episode()
    assert s.policy.mode == meta.POLICY


def test_hybrid_rejects_invalid_drop_pose(station):
    spec = carry_spec()
    spec["drop"]["blue"][3:] = [0.]*4
    with pytest.raises(ValueError, match="pose"):
        station(hybrid=True, lift_min_finger_gap=None, carry_colour="wrist", carry=spec)


def test_hybrid_checks_orientation_before_releasing(station):
    spec = carry_spec(settle_timeout=5)
    spec["drop"]["red"][3:] = [0., 0., 1., 0.]
    s = station(hybrid=True, lift_min_finger_gap=None, carry_colour="wrist", carry=spec, wrist_votes=1)
    s.policy.det.wrist_colours = deque(["red"])
    propose_closed(s, SEAT)
    arm, _ = propose_closed(s, offset(SEAT, [0., 0., .06]))
    for _ in range(140):
        if s.policy.mode != meta.CARRY:
            break
        measured = np.r_[arm[:3], SEAT[3:]]     # tracks XYZ but wrist ignores the turn
        arm, hand = s.tick(measured, CLOSE)
        np.testing.assert_allclose(hand, CLOSE)
    assert s.policy.mode == meta.POLICY


def test_hybrid_holds_open_at_drop_if_measured_hand_never_opens(station):
    import scripted_carry as carry

    s = station(hybrid=True, lift_min_finger_gap=None, carry_colour="wrist", carry=carry_spec(phase_timeout=35), wrist_votes=1)
    s.policy.det.wrist_colours = deque(["blue"])
    propose_closed(s, SEAT)
    arm, hand = propose_closed(s, offset(SEAT, [0., 0., .06]))
    saw_wait = False
    for _ in range(120):
        phase = s.policy.carry.phase
        arm, hand = s.tick(arm, CLOSE)
        if phase == carry.WAIT:
            saw_wait = True
            np.testing.assert_allclose(hand, OPEN)
            np.testing.assert_allclose(arm[:3], s.policy.carry.drop["blue"][:3], atol=.03)
        assert phase not in (carry.RETREAT, carry.HOME)
        if s.policy.mode == meta.POLICY:
            break
    assert saw_wait and s.policy.carry.aborted and s.policy.mode == meta.POLICY


def test_hybrid_discarded_open_tick_cannot_release_away_from_drop(station, node):
    import scripted_carry as carry

    s = station(hybrid=True, lift_min_finger_gap=None, carry_colour="wrist", carry=carry_spec(), wrist_votes=1)
    s.policy.det.wrist_colours = deque(["blue"])
    propose_closed(s, SEAT)
    arm, hand = propose_closed(s, offset(SEAT, [0., 0., .06]))
    for _ in range(100):
        phase = s.policy.carry.phase
        arm, hand = s.tick(arm, hand)
        if phase == carry.OPEN:
            break
    assert phase == carry.OPEN
    node.policy = s.policy
    node.discard_actions("first opening action discarded after inference")
    arm, hand = s.tick(SEAT, CLOSE)
    np.testing.assert_allclose(arm, SEAT)
    np.testing.assert_allclose(hand, CLOSE)
    assert s.policy.mode == meta.POLICY and s.policy.carry.aborted


def test_hybrid_drop_outside_box_fails_at_load(station):
    spec = carry_spec()
    spec["drop"]["red"][1] = .9
    with pytest.raises(ValueError, match="workspace"):
        station(carry=spec, hybrid=True, lift_min_finger_gap=None, carry_colour="wrist")


def test_hybrid_falls_back_to_operator_without_a_front_latch(station):
    s = station(hybrid=True, lift_min_finger_gap=None, carry_colour="wrist", carry=carry_spec(), wrist_wait=3)
    s.policy.set_colour("yellow")
    s.policy.det.wrist_colours = deque([None]*3)
    propose_closed(s, SEAT)
    for _ in range(3):
        propose_closed(s, offset(SEAT, [0., 0., .06]))
    assert s.policy.latched is None
    assert s.policy.mode == meta.CARRY and s.policy.carry.colour == "yellow"


def test_hybrid_does_not_mix_wrist_votes_from_separate_grasps(station):
    s = station(hybrid=True, lift_min_finger_gap=None, carry_colour="wrist", carry=carry_spec())
    s.policy.det.wrist_colours = deque(["red", "red", "blue", "blue", "blue"])
    high = offset(SEAT, [0., 0., .06])
    propose_closed(s, SEAT)
    for _ in range(2):
        propose_closed(s, high)
    s.tick(high, CLOSE)       # child requests open while measured fingers still lag
    assert s.policy.mode == meta.POLICY
    propose_closed(s, high)
    higher = offset(high, [0., 0., .06])
    for _ in range(2):
        propose_closed(s, higher)
        assert s.policy.mode == meta.POLICY
    propose_closed(s, higher)
    assert s.policy.mode == meta.CARRY and s.policy.carry.colour == "blue"


def test_carry_quaternion_is_bounded_and_sign_aligned():
    from scripted_carry import ScriptedCarry

    start = HOME.copy()
    goal = HOME.copy()
    goal[3:] = [-np.cos(.55), 0., 0., -np.sin(.55)]  # opposite representation of the short arc
    c = ScriptedCarry({"blue": goal}, HOME, OPEN)
    c.start("blue", start, CLOSE)
    arm = start.copy()
    saw_rotation = False
    for _ in range(130):
        prev = arm
        arm, _ = c.act(prev, hand_is_open=True)
        assert np.dot(prev[3:], arm[3:]) >= 0
        step = meta.quat_angle(prev[3:], arm[3:])
        assert step <= c.rot_step + 1e-7
        assert np.linalg.norm(arm[3:]) == pytest.approx(1.)
        saw_rotation |= step > .01
        if c.done:
            break
    assert c.done and not c.aborted and saw_rotation


def test_hybrid_front_then_wrist_prefers_a_fresh_front_detection(station):
    """Default carry_colour: a fresh open-hand front detection beats a (wrong) wrist vote; a stale one does not."""
    s = station(hybrid=True, lift_min_finger_gap=None, carry=carry_spec(), latch_ticks=1, wrist_votes=1, wrist_wait=5)
    s.tick(detection=hit("yellow"))
    propose_closed(s, SEAT)
    s.policy.det.wrist_colours = deque(["red"] * 5)          # e.g. the red ramp filling the wrist view
    propose_closed(s, offset(SEAT, [0., 0., .06]))
    assert s.policy.mode == meta.CARRY and s.policy.carry.colour == "yellow"


def test_hybrid_front_then_wrist_falls_back_to_wrist_when_front_is_stale(station):
    s = station(hybrid=True, lift_min_finger_gap=None, carry=carry_spec(), latch_ticks=1, wrist_votes=1, wrist_wait=5, front_fresh_ticks=2)
    s.tick(detection=hit("yellow"))
    for _ in range(3):
        s.tick(detection=None)
    propose_closed(s, SEAT)
    s.policy.det.wrist_colours = deque(["blue"] * 5)
    propose_closed(s, offset(SEAT, [0., 0., .06]))
    assert s.policy.mode == meta.CARRY and s.policy.carry.colour == "blue"


def test_drop_follow_tray_shifts_and_caps_the_drop(station):
    s = station(hybrid=True, lift_min_finger_gap=None, carry=carry_spec(), drop_follow_tray=True, drop_follow_max=0.05)
    p = s.policy
    p.meta["geometry"]["demo_tray_median"] = [0.0, 0.0, 0.0]
    p.tray_pose = np.array([0.02, -0.01, 0.0])
    assert np.allclose(p.drop_offset(), [0.02, -0.01])
    p.tray_pose = np.array([0.30, 0.40, 0.0])
    assert np.isclose(np.linalg.norm(p.drop_offset()), 0.05)
    p.cfg["drop_follow_tray"] = False
    assert p.drop_offset() is None


def test_hybrid_finger_gap_gate_blocks_an_empty_grip_and_passes_a_held_cube(station):
    """Measured fingers at the commanded close (empty grip): no carry. Fingers held open by a cube: carry."""
    s = station(hybrid=True, carry=carry_spec(), latch_ticks=1, wrist_votes=1, wrist_wait=5)
    s.tick(detection=hit("blue"))
    propose_closed(s, SEAT)
    for dz in (.05, .06, .07, .08):
        propose_closed(s, offset(SEAT, [0., 0., dz]))          # measured == commanded CLOSE -> gap 0
    assert s.policy.mode == meta.POLICY
    s = station(hybrid=True, carry=carry_spec(), latch_ticks=1, wrist_votes=1, wrist_wait=5)
    s.tick(detection=hit("blue"))
    blocked = np.asarray(CLOSE, float) - 0.15                  # the cube stops the fingers 0.15 rad short
    propose_closed(s, SEAT, blocked)
    for dz in (.05, .06):
        propose_closed(s, offset(SEAT, [0., 0., dz]), blocked)
    assert s.policy.mode == meta.CARRY and s.policy.carry.colour == "blue"


def test_colour_obs_child_injects_the_latched_colour_onehot():
    import meta_policy as mp
    seen = []

    class Il:
        def reset_policy(self):
            pass

        def predict_action(self, obs, dbg=None):
            seen.append(obs["cube_colour"].tolist())
            return {}
    c = mp.ColourObsChild(Il(), colour="red")
    c.predict_action({"qpos_arm": torch.zeros(1, 7)})
    c.set_colour("yellow")
    c.predict_action({"qpos_arm": torch.zeros(1, 7)})
    assert seen == [[[1.0, 0.0, 0.0]], [[0.0, 0.0, 1.0]]]


def test_scripted_carry_without_return_home_finishes_after_the_retreat():
    import scripted_carry as sc
    q = [1.0, 0.0, 0.0, 0.0]
    drop = {c: np.r_[0.6, 0.0, 0.33, q] for c in ("red", "blue", "yellow")}
    carry = sc.ScriptedCarry(drop, np.r_[0.45, 0.0, 0.34, q], np.zeros(17), return_home=False, log=lambda *a: None)
    flange = np.r_[0.45, 0.0, 0.22, q]
    carry.start("red", flange, np.ones(17))
    phases = []
    for _ in range(400):
        arm, hand = carry.act(flange, hand_is_open=True) if "hand_is_open" in sc.ScriptedCarry.act.__code__.co_varnames \
            else carry.act(flange)
        flange = arm.copy()                      # ideal arm: reaches each command
        phases.append(carry.phase)
        if carry.done:
            break
    assert carry.done and sc.HOME not in phases and sc.RETREAT in phases


def test_prefer_default_colour_ignores_the_operator_colour_until_a_latch(station):
    s = station(mode="router", default_colour="yellow", prefer_default_colour=True, latch_ticks=1)
    assert s.policy.colour == "yellow"
    s.policy.set_colour("red")
    assert s.policy.colour == "yellow"
    s.tick(detection=hit("blue"))
    assert s.policy.colour == "blue"


def test_drop_nudge_after_a_real_drop_but_not_after_a_failed_grab(station):
    s = station(drop_nudge=True, stall_ticks=1000, unseen_ticks=1000)
    # failed grab: closes briefly at the seat, no lift, opens -> no nudge
    for _ in range(5):
        s.tick(SEAT, CLOSE)
    s.tick(SEAT, OPEN)
    assert s.policy.mode == meta.POLICY
    # real drop: hold 20 ticks while lifting 8 cm, then open -> nudge (rise, then part of the way home)
    for k in range(20):
        s.tick(offset(SEAT, [0., 0., 0.004 * k]), CLOSE)
    top = offset(SEAT, [0., 0., 0.08])
    s.tick(top, OPEN)
    assert s.policy.mode == meta.RECOVER and s.policy.nudging and len(s.policy.waypoints) == 2
    rise, part = s.policy.waypoints
    assert np.isclose(rise[2], top[2] + 0.05)
    assert np.linalg.norm(part[:3] - rise[:3]) <= 0.15 + 1e-9
    # follow the commands until it hands back
    arm = top
    for _ in range(200):
        arm, _ = s.tick(arm, OPEN)
        if s.policy.mode == meta.POLICY:
            break
    assert s.policy.mode == meta.POLICY and not s.policy.nudging


@pytest.mark.parametrize(("colour", "scripted"), [("blue", True), ("red", False)])
def test_hybrid_colours_only_scripts_the_listed_colours(station, colour, scripted):
    s = station(hybrid=True, carry=carry_spec(), latch_ticks=1, wrist_votes=1, wrist_wait=5, hybrid_colours=["blue"],
                lift_min_finger_gap=None)
    s.tick(detection=hit(colour))
    propose_closed(s, SEAT)
    propose_closed(s, offset(SEAT, [0., 0., .06]))
    assert (s.policy.mode == meta.CARRY) is scripted
    if not scripted:                                   # the learned child keeps control and is not re-checked
        propose_closed(s, offset(SEAT, [0., 0., .08]))
        assert s.policy.mode == meta.POLICY and s.policy.carry_needs_release


def _stall_then_push(station, det, region):
    s = station(recover=True, push_toward_cube=True, push_region=region, stall_ticks=8, near_cube_xy=0.02, near_cube_dz=0.02,
                unseen_ticks=1000, recover_timeout=4, recover_step=0.025)
    far = offset(SEAT, [-0.10, 0.10, 0.12])          # hovering away from the cube, hand open
    s.child.commands.extend([(far, OPEN)] * 40)
    for _ in range(30):
        s.tick(far, OPEN, detection=det)
        if s.policy.mode == meta.RECOVER:
            break
    return s, far


def test_directional_push_goes_toward_a_cube_inside_the_region(station):
    s, far = _stall_then_push(station, hit("red"), [0.0, -1.0, 1.0, 1.0])
    assert s.policy.mode == meta.RECOVER
    w = s.policy.waypoints[0]
    cube = np.array(CUBE[:2]) + np.asarray(s.policy.geometry.real_offset_xy)
    held = far[:3] + Rotation.from_quat(far[3:]).apply(s.policy.geometry.die_in_flange)
    d = (cube - held[:2]) / np.linalg.norm(cube - held[:2])
    assert np.allclose(w[:2], far[:2] + 0.10 * d) and np.isclose(w[2], far[2]) and np.allclose(w[3:], far[3:])


def test_directional_push_falls_back_home_when_the_target_leaves_the_region(station):
    s, far = _stall_then_push(station, hit("red"), [0.0, 0.5, 0.1, 0.6])   # region excludes the push target
    assert s.policy.mode == meta.RECOVER and np.allclose(s.policy.waypoints[0][:3], np.clip(s.policy.home[:3], s.policy.box_lo, s.policy.box_hi))


FAKE_COLOUR_NET = '''
import numpy as np
INPUT_FORMAT = "bgr"
QUEUE = []
SEEN = []
def load(path, device):
    return {"path": path, "device": device}
def predict(model, front, wrist=None):
    SEEN.append((front.shape, front.dtype, None if wrist is None else wrist.shape, front[0, 0].tolist()))
    p = QUEUE.pop(0) if QUEUE else (1/3, 1/3, 1/3)
    return {"red": p[0], "blue": p[1], "yellow": p[2]}
'''


def make_colour_net(root, name="cnet"):
    run = root / name
    (run / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run / "colour_net.py").write_text(FAKE_COLOUR_NET)
    (run / "checkpoints" / "colour_net.pth").touch()
    return run


@pytest.mark.parametrize("det,probs,cfg,vote", [
    (None, None, {}, None),
    ("red", None, {}, "red"),
    (None, (.1, .85, .05), {}, "blue"),
    (None, (.2, .7, .1), {}, None),                                   # net unsure, detector blind
    ("red", (.05, .9, .05), {}, "red"),                               # prefer detector unless very sure
    ("red", (.01, .98, .01), {}, "blue"),
    ("red", (.05, .9, .05), {"prefer": "net"}, "blue"),
    ("red", (.3, .4, .3), {"prefer": "net"}, "red"),                   # unsure net falls back to the detector
])
def test_fuse_colour(det, probs, cfg, vote):
    assert meta.fuse_colour(det, None if probs is None else np.array(probs), cfg) == vote


def test_colour_net_module_loads_and_gets_bgr_when_it_asks_for_it(tmp_path):
    net = meta.ColourNet(make_colour_net(tmp_path), device="cpu", use_wrist=True)
    net.mod.QUEUE.append((2., 1., 1.))
    rgb = np.zeros((224, 224, 3), np.uint8)
    rgb[0, 0] = (10, 20, 30)
    p = net(rgb, rgb)
    assert p == pytest.approx([.5, .25, .25])
    shape, dtype, wrist_shape, px = net.mod.SEEN[-1]
    assert shape == (224, 224, 3) and dtype == np.uint8 and wrist_shape == (224, 224, 3) and px == [30, 20, 10]


def test_colour_net_latches_without_a_detection_and_only_with_an_open_hand(station, tmp_path):
    make_colour_net(tmp_path)
    s = station(mode="router", latch_ticks=2, relatch_ticks=2, colour_net={"run": "cnet", "min_conf": .8})
    mod = s.policy.colour_net.mod
    mod.QUEUE.extend([(.05, .9, .05), (.05, .9, .05)])
    s.tick()
    assert s.policy.latched is None and s.dbg["meta_colour_net"] == pytest.approx([.05, .9, .05])
    s.tick()
    assert s.policy.latched == "blue" and s.children["blue"].calls == 1
    calls = len(mod.SEEN)
    s.tick(hand=CLOSE)                                                # closed hand: the net is not even asked
    assert len(mod.SEEN) == calls and np.isnan(s.dbg["meta_colour_net"]).all()


def test_colour_net_unsure_does_not_override_the_detector(station, tmp_path):
    make_colour_net(tmp_path)
    s = station(mode="router", latch_ticks=2, colour_net={"run": "cnet"})
    s.policy.colour_net.mod.QUEUE.extend([(.05, .9, .05)] * 2)
    s.tick(detection=hit("red"))
    s.tick(detection=hit("red"))
    assert s.policy.latched == "red"


def test_without_colour_net_the_policy_has_none(station):
    s = station(mode="router", latch_ticks=1)
    s.tick(detection=hit("yellow"))
    assert s.policy.colour_net is None and "meta_colour_net" not in s.dbg and s.policy.latched == "yellow"


def test_colour_net_none_class_lowers_confidence(tmp_path):
    net = meta.ColourNet(make_colour_net(tmp_path), device="cpu")
    net.mod.QUEUE.append((.2, .05, .05))
    orig = net.mod.predict
    net.mod.predict = lambda model, front, wrist=None: {**orig(model, front, wrist), "none": .7}
    p = net(np.zeros((224, 224, 3), np.uint8))
    assert p == pytest.approx([.2, .05, .05]) and meta.fuse_colour(None, p, {"min_conf": .85}) is None


def test_colour_net_rejects_negative_probabilities(tmp_path):
    net = meta.ColourNet(make_colour_net(tmp_path), device="cpu")
    net.mod.QUEUE.append((-.01, 1.01, 0.))
    p = net(np.zeros((224, 224, 3), np.uint8))
    assert p is None and meta.fuse_colour("red", p, {"prefer": "net", "min_conf": .9}) == "red"


def test_partial_colour_net_bundle_is_fetched(station, tmp_path, monkeypatch):
    run = make_colour_net(tmp_path)
    (run / "checkpoints" / "colour_net.pth").unlink()             # code present, weights missing
    calls = []
    def fake_fetch(net_dir, runs_root, repo, log):
        calls.append(net_dir.name)
        (net_dir / "checkpoints" / "colour_net.pth").touch()
    monkeypatch.setattr(meta, "fetch_run", fake_fetch)
    orig = meta.MetaPolicy.__init__
    monkeypatch.setattr(meta.MetaPolicy, "__init__",
                        lambda self, *a, **k: orig(self, *a, **{**k, "fetch": lambda *x, **y: None}))
    s = station(mode="router", colour_net={"run": "cnet"})
    assert calls == ["cnet"] and s.policy.colour_net is not None
