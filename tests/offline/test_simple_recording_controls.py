"""Offline controller tests: no ROS services or robot hardware are started."""
import ast
import hashlib
import importlib.util
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import threading

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location('save_queue', ROOT / 'src/logger/save_recordings.py')
_queue = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_queue)


def load_class(path, name, **namespace):
    tree = ast.parse(path.read_text())
    definition = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    env = {'Node': object, **namespace}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), 'exec'), env)
    return env[name]


def runner():
    request = SimpleNamespace(Request=lambda **kw: SimpleNamespace(**kw))
    cls = load_class(ROOT / 'experiments/keyboard_runner.py', 'RunnerNode',
                     Trigger=request, SetBool=request, TELEOP_RETARGETER=True, DEMO_LOGGER=True)
    obj = cls.__new__(cls)
    obj.recording = obj.pending_save = False
    obj.teleop_running = True
    obj.events = []
    obj.responses = {}
    for action in ('start_recording', 'stop_recording', 'save_recording',
                   'discard_recording', 'delete_last_recording'):
        setattr(obj, action + '_client', action)
    obj.resume_clients = ['resume']
    obj.pause_clients = ['pause']
    obj.retargeter_set_enable_clients = ['retargeter']
    def call(client, req):
        obj.events.append(client)
        return obj.responses.get(client, True)
    obj.checked_call = call
    return obj


def test_s_starts_then_saves_and_waits():
    r = runner()
    r.handle_recording_key('s')
    assert r.recording
    r.handle_recording_key('s')
    assert r.events == ['start_recording', 'stop_recording', 'save_recording']
    assert not r.recording and not r.pending_save and r.teleop_running
    r.handle_recording_key('d')
    assert r.events[-1] == 'delete_last_recording'
    r.handle_recording_key('s')
    assert r.recording


def test_enter_pauses_saves_then_resumes_without_recording():
    r = runner()
    r.handle_recording_key('s')
    r.events.clear()
    r.handle_recording_key('\n')
    assert r.events == ['pause', 'retargeter', 'stop_recording', 'save_recording']
    assert not r.teleop_running and not r.recording
    r.handle_recording_key('s')
    assert r.events[-1] == 'save_recording'  # no new start while paused
    r.handle_recording_key('\n')
    assert r.teleop_running and not r.recording


def test_failed_save_retries_without_overwriting_or_restarting():
    r = runner()
    r.handle_recording_key('s')
    r.responses['save_recording'] = False
    r.handle_recording_key('s')
    assert r.pending_save and not r.recording
    r.responses['save_recording'] = True
    r.handle_recording_key('s')
    assert not r.pending_save and not r.recording
    assert r.events.count('start_recording') == 1


def test_discard_active_recording_and_resume_failure():
    r = runner()
    r.handle_recording_key('s')
    r.handle_recording_key('d')
    assert not r.recording and r.events[-1] == 'discard_recording'
    r.teleop_running = False
    r.responses['resume'] = False
    r.handle_recording_key('\n')
    assert not r.teleop_running
    assert r.events[-1] == 'pause'


def logger(tmp_path, convert):
    cls = load_class(ROOT / 'src/logger/logger_node.py', 'DemoLogger',
                     datetime=datetime, hashlib=hashlib,
                     ParameterType=SimpleNamespace(PARAMETER_STRING=4))
    obj = cls.__new__(cls)
    obj.logger_state = 'idle'
    obj.last_saved_episode = None
    obj.save_failed = False
    obj.file_operation_lock = threading.Lock()
    obj.task_folder = tmp_path
    obj.task_folder_bag = tmp_path / 'rosbag2'
    obj.task_folder_bag.mkdir()
    (obj.task_folder_bag / 'data.db3').write_bytes(b'raw recording')
    obj.get_logger = lambda: Mock()
    obj.get_parameter = lambda name: SimpleNamespace(value='')  # offline logger: no remote repository
    obj.save_queue = _queue.SaveQueue(tmp_path)
    obj.poll_save_queue = Mock()  # unit test owns worker execution explicitly
    return obj


def response():
    return SimpleNamespace(success=False, message='')


def test_save_delete_only_latest_session_episode_and_no_double_delete(tmp_path):
    previous = tmp_path / 'older.h5'
    previous.write_bytes(b'keep')
    def convert(input_bag_path, output_h5_path):
        Path(output_h5_path).write_bytes(b'converted')
    obj = logger(tmp_path, convert)
    result = obj.save_recording_cb(None, response())
    assert result.success and not obj.last_saved_episode.exists()
    saved = obj.last_saved_episode
    obj.save_queue.process_job(obj.save_queue.root / saved.stem, convert)
    assert saved.exists()
    assert obj.delete_last_recording_cb(None, response()).success
    assert not saved.exists() and previous.exists()
    assert not obj.delete_last_recording_cb(None, response()).success
    assert previous.exists()


def test_enqueue_failure_keeps_raw_data_and_blocks_new_recording(tmp_path):
    def fail(**kwargs):
        raise OSError('disk full')
    obj = logger(tmp_path, fail)
    obj.save_queue.enqueue = Mock(side_effect=OSError('disk full'))
    assert not obj.save_recording_cb(None, response()).success
    assert obj.save_failed and obj.logger_state == 'idle'
    assert (obj.task_folder_bag / 'data.db3').exists()
    assert not obj.start_recording_cb(None, response()).success
    assert obj.discard_recording_cb(None, response()).success
    assert not obj.save_failed


def test_resume_without_robot_pose_explains_failure_and_pause_is_safe():
    states = SimpleNamespace(UNREADY=0, PAUSED=1, RUNNING=2)
    cls = load_class(ROOT / 'experiments/run_teleop_rokoko.py', 'RokokoCoilDemo',
                     HandChirality=SimpleNamespace(RIGHT='right'), TeleopState=states,
                     PoseStamped=object)
    obj = cls.__new__(cls)
    obj._state = states.UNREADY
    obj.chirality = 'right'
    obj.get_logger = lambda: Mock()
    result = obj.resume_callback(None, response())
    assert not result.success
    assert '/right/arm/end_effector_pose' in result.message
    assert obj.pause_callback(None, response()).success
    assert obj._state == states.UNREADY
