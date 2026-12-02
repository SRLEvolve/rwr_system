import importlib.util
import ast
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('dataset_labels', ROOT / 'experiments/dataset_labels.py')
labels = importlib.util.module_from_spec(spec)
spec.loader.exec_module(labels)


def choose(tmp_path, answers, **kwargs):
    iterator = iter(answers)
    return labels.select_dataset_label(tmp_path, 'blue', input_fn=lambda _: next(iterator),
                                       output_fn=lambda _: None, interactive=True, **kwargs)


def test_select_existing_or_new_or_default(tmp_path):
    (tmp_path / 'blue').mkdir()
    (tmp_path / 'red').mkdir()
    assert choose(tmp_path, ['2']) == 'red'
    assert choose(tmp_path, ['green_quarters']) == 'green_quarters'
    assert choose(tmp_path, ['new 123']) == '123'
    assert choose(tmp_path, ['']) == 'blue'


def test_invalid_choices_reprompt_without_creating_paths(tmp_path):
    assert choose(tmp_path, ['3', '../outside', '/tmp/elsewhere', 'two words', 'valid_label']) == 'valid_label'
    assert list(tmp_path.iterdir()) == []


def test_list_hides_files_hidden_folders_and_outside_links(tmp_path):
    (tmp_path / 'red').mkdir()
    (tmp_path / '.cache').mkdir()
    (tmp_path / 'file').write_text('not a dataset')
    (tmp_path / 'outside').symlink_to(tmp_path.parent, target_is_directory=True)
    assert labels.existing_labels(tmp_path) == ['red']
    with pytest.raises(ValueError):
        labels.validate_label('outside', tmp_path)


def test_no_prompt_mode_and_noninteractive_mode(tmp_path):
    def unexpected(_):
        raise AssertionError('Unexpected input prompt')
    assert labels.select_dataset_label(tmp_path, 'red', prompt=False, input_fn=unexpected) == 'red'
    assert labels.select_dataset_label(tmp_path, 'red', interactive=False, input_fn=unexpected) == 'red'


def test_aborting_prompt_does_not_select_or_create_dataset(tmp_path):
    def abort(_):
        raise EOFError()
    with pytest.raises(EOFError):
        labels.select_dataset_label(tmp_path, 'red', interactive=True, input_fn=abort)
    assert not list(tmp_path.iterdir())


def test_launch_uses_selected_label_for_logger_keyboard_and_uploader(tmp_path):
    path = ROOT / 'experiments/launch/record_demonstration.launch.py'
    tree = ast.parse(path.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'launch_setup')
    config = dict(storage_base_path=str(tmp_path), dataset_name='old_label', prompt_dataset='true',
                  oakd_config='', zed_config='', enable_hand_controller='false', enable_keyboard_runner='true',
                  logger_config='config.yaml', hf_repo='org/repo', coil_yaw_deg='180', rotation_flip_axes='roll,pitch',
                  simple_recording='true', hf_upload='true', hf_video_crf='23', hf_include_existing='true')
    order = []
    def choose_label(*args, **kwargs):
        order.append('choose')
        return 'chosen_label'
    def node(**kwargs):
        order.append('node')
        return SimpleNamespace(kind='node', **kwargs)
    env = dict(Path=Path, os=os, select_dataset_label=choose_label,
               LaunchConfiguration=lambda key: SimpleNamespace(perform=lambda _: config[key]),
               Node=node, ParameterValue=lambda value, **kw: value,
               ExecuteProcess=lambda **kw: SimpleNamespace(kind='uploader', **kw),
               spawn_hand_nodes=lambda _: [])
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), 'exec'), env)
    with patch.dict(sys.modules, {'ament_index_python.packages': SimpleNamespace(get_package_prefix=lambda _: '/install/logger')}):
        actions = env['launch_setup'](None)
    assert order[0] == 'choose'
    logger = next(a for a in actions if getattr(a, 'name', None) == 'logger_node')
    assert logger.parameters[0]['data_name'] == 'chosen_label'
    assert logger.parameters[0]['storage_base_path'] == str(tmp_path)
    upload = next(a for a in actions if a.kind == 'uploader')
    assert upload.cmd[upload.cmd.index('--directory') + 1] == str(tmp_path / 'chosen_label')
    keyboard = next(a for a in actions if getattr(a, 'name', None) == 'keyboard_runner_node')
    assert keyboard.arguments[keyboard.arguments.index('--dataset_label') + 1] == 'chosen_label'
