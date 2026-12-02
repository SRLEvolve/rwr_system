import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from test_simple_recording_controls import logger, runner, response


def test_append_notes_to_queued_and_saved_episode_and_delete(tmp_path):
    obj = logger(tmp_path, None)
    assert obj.save_recording_cb(None, response()).success
    target = obj.last_saved_episode
    note = obj.save_queue.add_note(target, 'First note — blue cube')
    target.write_bytes(b'unchanged HDF5')
    obj.save_queue.add_note(target, 'Second note')
    saved = json.loads(note.read_text())
    assert saved['episode'] == target.name
    assert [n['text'] for n in saved['notes']] == ['First note — blue cube', 'Second note']
    assert target.read_bytes() == b'unchanged HDF5'
    assert obj.delete_last_recording_cb(None, response()).success
    assert not note.exists()
    with pytest.raises(ValueError, match='discarded'):
        obj.save_queue.add_note(target, 'must not resurrect')


def test_note_service_requires_a_queued_episode(tmp_path):
    obj = logger(tmp_path, None)
    request = SimpleNamespace(parameters=[SimpleNamespace(name='note', value=SimpleNamespace(type=4, string_value='slipped'))])
    reply = lambda: SimpleNamespace(result=SimpleNamespace(successful=False, reason=''))
    assert not obj.add_note_cb(request, reply()).result.successful
    obj.save_recording_cb(None, response())
    assert obj.add_note_cb(request, reply()).result.successful
    request.parameters[0].value.string_value = ' '
    assert not obj.add_note_cb(request, reply()).result.successful


def test_n_pauses_saves_then_sends_note_and_restores_terminal(monkeypatch):
    obj = runner()
    obj.recording = True
    obj.note_client = 'note'
    obj._normal_terminal = ['normal']
    terminal = Mock(TCSADRAIN=1)
    terminal.tcgetattr.return_value = ['cbreak']
    env = obj.add_episode_note.__globals__
    make = lambda **kwargs: SimpleNamespace(**kwargs)
    env.update(sys=SimpleNamespace(stdin=SimpleNamespace(fileno=lambda: 0)), termios=terminal,
               SetParametersAtomically=SimpleNamespace(Request=make), Parameter=make,
               ParameterValue=make, ParameterType=SimpleNamespace(PARAMETER_STRING=4))
    monkeypatch.setattr('builtins.input', lambda _: 'good grasp')
    obj.handle_recording_key('n')
    assert obj.events == ['pause', 'retargeter', 'stop_recording', 'save_recording', 'note']
    assert not obj.teleop_running and not obj.recording
    assert terminal.tcsetattr.call_args.args == (0, 1, ['cbreak'])


def test_notes_do_not_open_prompt_when_save_fails():
    obj = runner()
    obj.recording = True
    obj.responses['save_recording'] = False
    obj.handle_recording_key('n')  # no terminal access or note submission
    assert obj.pending_save and not obj.teleop_running
