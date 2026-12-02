"""Restart interlock and keyboard sequencing; no robot/SSH/ROS processes started."""
from copy import deepcopy
import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import subprocess
import time

import pytest

from test_simple_recording_controls import ROOT, load_class, response


def runner(code=0, fail=None):
    request = SimpleNamespace(Request=lambda **kw: SimpleNamespace(**kw))
    process = Mock()
    process.__enter__ = Mock(return_value=process)
    process.__exit__ = Mock(return_value=False)
    process.wait.return_value = code
    popen = Mock(return_value=process)
    cls = load_class(ROOT / 'experiments/keyboard_runner.py', 'RunnerNode',
                     Trigger=request, SetBool=request, TELEOP_RETARGETER=True,
                     DEMO_LOGGER=True, RIGHT_HAND=True, LEFT_HAND=False,
                     RUN_POLICY_INFERENCE=False, TELEOP_PAUSE_AND_RESUME=True,
                     Path=Path, __file__=str(ROOT / 'experiments/keyboard_runner.py'),
                     subprocess=SimpleNamespace(Popen=popen, DEVNULL=subprocess.DEVNULL,
                                                TimeoutExpired=subprocess.TimeoutExpired))
    obj = cls.__new__(cls)
    obj.teleop_running = True
    obj.recording = True
    obj.pending_save = False
    obj.pause_clients = ['pause']
    obj.resume_clients = ['resume']
    obj.restart_lock_clients = ['lock']
    obj.retargeter_set_enable_clients = ['retargeter']
    obj.stop_recording_client = 'stop'
    obj.save_recording_client = 'save'
    obj.events = []
    def call(client, req):
        obj.events.append((client, getattr(req, 'data', None)))
        return client != fail
    obj.checked_call = call
    return obj, popen


def test_restart_pauses_saves_locks_then_unlocks_without_resuming():
    obj, popen = runner()
    obj.handle_recording_key('r')
    assert obj.events == [('pause', None), ('retargeter', False), ('stop', None),
                          ('save', None), ('lock', True), ('lock', False)]
    assert not obj.teleop_running and not obj.recording and not obj.pending_save
    assert popen.call_args.args[0][-1] == '--teleop-paused'


@pytest.mark.parametrize('failure', ['pause', 'retargeter', 'stop', 'save', 'lock'])
def test_failed_prerequisite_never_runs_restart(failure):
    obj, popen = runner(fail=failure)
    if failure in ('pause', 'retargeter'):
        with pytest.raises(RuntimeError):
            obj.restart_arm()
    else:
        obj.restart_arm()
    popen.assert_not_called()


def test_controller_failure_leaves_arm_locked():
    obj, popen = runner(code=2)
    obj.restart_arm()
    popen.assert_called_once()
    assert ('lock', True) in obj.events and ('lock', False) not in obj.events
    assert not obj.teleop_running


def teleop():
    states = SimpleNamespace(UNREADY=0, PAUSED=1, RUNNING=2)
    cls = load_class(ROOT / 'experiments/run_teleop_rokoko.py', 'RokokoCoilDemo',
                     TeleopState=states, HandChirality=SimpleNamespace(RIGHT='right'),
                     PoseStamped=object, time=time, deepcopy=deepcopy)
    obj = cls.__new__(cls)
    obj._state = states.RUNNING
    obj.chirality = 'right'
    obj.get_fully_qualified_name = lambda: '/arm_teleop_node'
    obj.get_logger = lambda: Mock()
    obj.arm_publisher = Mock()
    obj.destroy_publisher = Mock(return_value=True)
    obj.create_publisher = Mock(return_value=Mock())
    obj.X_W_fEE = obj.X_W_fEE_init = obj.X_bCP_G = obj.X_bCP_G_init = object()
    return obj, states


def test_lock_blocks_every_command_path_and_drops_feedback():
    obj, states = teleop()
    publisher = obj.arm_publisher
    assert obj.restart_lock_callback(SimpleNamespace(data=True), response()).success
    assert obj.restart_ready_callback(None, response()).success
    assert not obj.resume_callback(None, response()).success
    assert not obj.move2init_callback(None, response()).success
    obj.publish_target_pose(None)
    obj.main_loop_cb()
    obj.arm_pose_callback(None)
    obj.rokoko_pose_callback(None)
    publisher.publish.assert_not_called()
    obj.destroy_publisher.assert_called_once_with(publisher)
    assert obj.arm_publisher is None
    assert obj.X_W_fEE is None and obj.X_bCP_G is None
    assert obj.pause_callback(None, response()).success
    assert obj._restart_locked


def test_unlock_requires_new_feedback_and_explicit_resume():
    obj, states = teleop()
    obj.restart_lock_callback(SimpleNamespace(data=True), response())
    obj.restart_lock_callback(SimpleNamespace(data=False), response())
    obj.create_publisher.assert_called_once_with(object, '/right/arm/end_effector_pose_cmd', 10)
    assert obj.arm_publisher is not None
    assert not obj.restart_ready_callback(None, response()).success
    assert obj._state == states.UNREADY
    assert not obj.resume_callback(None, response()).success
    assert obj._arm_pose_received_at is None and obj._glove_pose_received_at is None
    obj._state = states.PAUSED
    obj._arm_pose_received_at = time.monotonic() - 2
    assert 'stale' in obj.resume_callback(None, response()).message
    obj._arm_pose_received_at = time.monotonic()
    obj._glove_pose_received_at = time.monotonic() - 2
    assert 'glove feedback is stale' in obj.resume_callback(None, response()).message


def test_repeated_lock_is_idempotent_and_removal_failure_stays_locked():
    obj, _ = teleop()
    obj.destroy_publisher.return_value = False
    assert not obj.restart_lock_callback(SimpleNamespace(data=True), response()).success
    assert obj._restart_locked
    assert not obj.restart_ready_callback(None, response()).success
    obj.destroy_publisher.return_value = True
    assert obj.restart_lock_callback(SimpleNamespace(data=True), response()).success
    count = obj.destroy_publisher.call_count
    assert obj.restart_lock_callback(SimpleNamespace(data=True), response()).success
    assert obj.destroy_publisher.call_count == count


@pytest.mark.parametrize('locked,names,left,accepted', [
    (True, [], False, True),
    (True, ['_NODE_NAMESPACE_UNKNOWN_/_NODE_NAME_UNKNOWN_'], False, False),
    (True, ['/arm_teleop_node'], False, False),
    (False, ['/arm_teleop_node'], False, False),
    (False, [], False, False),
    (True, ['/other_node'], False, False),
    (True, ['/arm_teleop_node', '/policy'], False, False),
    (True, [], True, False),
])
def test_shell_preflight_requires_lock_and_no_publishers(locked, names, left, accepted):
    path = ROOT / 'experiments/arm_restart_guard.py'
    tree = ast.parse(path.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'verify')
    env = dict(rclpy=Mock(), time=SimpleNamespace(monotonic=Mock(side_effect=[0, 6])),
               Trigger=SimpleNamespace(Request=lambda: None))
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), 'exec'), env)
    node = Mock()
    future = node.create_client.return_value.call_async.return_value
    future.result.return_value = SimpleNamespace(success=locked, message='/arm_teleop_node')
    node.get_publishers_info_by_topic.side_effect = [
        [SimpleNamespace(node_namespace='/', node_name=name[1:]) for name in names],
        [object()] if left else [],
    ]
    if accepted:
        env['verify'](node)
    else:
        with pytest.raises(RuntimeError):
            env['verify'](node)
