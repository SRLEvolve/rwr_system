"""Home controls and trajectory tests with synthetic feedback, no robot IO."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock
import json

import numpy as np
from scipy.spatial.transform import Rotation
import pytest

from test_simple_recording_controls import ROOT, load_class, response, runner


def arm(tmp_path):
    clock = SimpleNamespace(now=0.)
    states = SimpleNamespace(UNREADY=0, PAUSED=1, RUNNING=2)
    cls = load_class(ROOT / 'experiments/run_teleop_rokoko.py', 'RokokoCoilDemo',
                     HandChirality=SimpleNamespace(RIGHT='right'), TeleopState=states,
                     PoseStamped=object, np=np, Rotation=Rotation, deepcopy=deepcopy,
                     json=json, time=SimpleNamespace(monotonic=lambda: clock.now))
    obj = cls.__new__(cls)
    obj._state = states.PAUSED
    obj.X_W_fEE = np.eye(4)
    obj._arm_pose_received_at = 0.
    obj._home_pose = np.eye(4)
    obj._home_pose[0, 3] = .1
    obj._home_pose[:3, :3] = Rotation.from_euler('z', .6).as_matrix()
    obj._home_path = tmp_path / 'home.json'
    obj.publish_target_pose = Mock()
    obj.get_logger = lambda: Mock()
    return obj, clock, states


def test_home_trajectory_bounded_and_finishes_paused(tmp_path):
    obj, clock, states = arm(tmp_path)
    assert obj.home_callback(None, response()).success
    assert not obj.resume_callback(None, response()).success
    duration = obj._home_motion['duration']
    previous = obj.X_W_fEE.copy()
    for tick in range(int(duration/.02) + 5):
        clock.now = tick*.02
        obj._arm_pose_received_at = clock.now
        obj._step_home()
        target = obj.publish_target_pose.call_args.args[0]
        assert np.linalg.norm(target[:3, 3] - previous[:3, 3]) <= .05*.02 + 1e-9
        assert Rotation.from_matrix(target[:3, :3] @ previous[:3, :3].T).magnitude() <= .3*.02 + 1e-9
        obj.X_W_fEE = target.copy()
        previous = target.copy()
        if obj._home_motion is None:
            break
    assert obj._home_motion is None
    assert obj._state == states.PAUSED
    np.testing.assert_allclose(previous, obj._home_pose, atol=1e-9)


@pytest.mark.parametrize('reason', ['locked', 'running', 'stale', 'missing'])
def test_home_rejects_unready_conditions(tmp_path, reason):
    obj, clock, states = arm(tmp_path)
    if reason == 'locked': obj._restart_locked = True
    if reason == 'running': obj._state = states.RUNNING
    if reason == 'stale': clock.now = 2
    if reason == 'missing': obj._home_pose = None
    assert not obj.home_callback(None, response()).success
    assert obj._home_motion is None
    obj.publish_target_pose.assert_not_called()


def test_pause_and_stale_feedback_cancel_home(tmp_path):
    obj, clock, states = arm(tmp_path)
    obj.home_callback(None, response())
    obj.pause_callback(None, response())
    assert obj._home_motion is None
    np.testing.assert_array_equal(obj.publish_target_pose.call_args.args[0], obj.X_W_fEE)
    obj.home_callback(None, response())
    obj.publish_target_pose.reset_mock()
    clock.now = 2
    obj._step_home()
    assert obj._home_motion is None
    obj.publish_target_pose.assert_not_called()


def test_save_home_persists_current_pose_without_moving(tmp_path):
    obj, clock, states = arm(tmp_path)
    assert obj.save_home_callback(None, response()).success
    saved = json.loads(obj._home_path.read_text())
    assert saved['position'] == [0., 0., 0.]
    assert saved['quaternion_xyzw'] == [0., 0., 0., 1.]
    obj.publish_target_pose.assert_not_called()


@pytest.mark.parametrize('key,service', [('h','home'), ('H','save_home')])
def test_keyboard_pauses_and_saves_before_home(key, service):
    obj = runner()
    obj.home_clients = ['home']
    obj.save_home_clients = ['save_home']
    obj.recording = True
    obj.handle_recording_key(key)
    assert obj.events == ['pause', 'retargeter', 'stop_recording', 'save_recording', service]
    assert not obj.teleop_running and not obj.recording


def test_failed_recording_save_prevents_home():
    obj = runner()
    obj.home_clients = ['home']
    obj.save_home_clients = ['save_home']
    obj.recording = True
    obj.responses['save_recording'] = False
    obj.handle_recording_key('h')
    assert 'home' not in obj.events
