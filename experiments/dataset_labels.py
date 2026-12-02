"""Select a recording dataset before launching any recording or upload nodes."""
from pathlib import Path
import re
import sys


def validate_label(label, base):
    label = label.strip()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', label):
        raise ValueError('Use 1–128 letters, numbers, underscores, hyphens or dots; start with a letter or number.')
    base = Path(base).expanduser().resolve()
    target = base / label
    if target.resolve().parent != base or (target.exists() and not target.is_dir()):
        raise ValueError('The dataset must be a folder directly inside the recording storage directory.')
    return label


def existing_labels(base):
    base = Path(base).expanduser().resolve()
    if not base.exists():
        return []
    result = []
    for path in sorted(base.iterdir(), key=lambda p: p.name.casefold()):
        if not path.is_dir():
            continue
        try:
            result.append(validate_label(path.name, base))
        except ValueError:
            continue
    return result


def select_dataset_label(base, default, prompt=True, input_fn=None, output_fn=print, interactive=None):
    base = Path(base).expanduser().resolve()
    default = validate_label(default, base)
    interactive = sys.stdin.isatty() if interactive is None else interactive
    if not prompt or not interactive:
        if prompt and not interactive:
            output_fn(f'No interactive terminal; using configured dataset: {default}')
        return default
    read = input if input_fn is None else input_fn
    labels = existing_labels(base)
    output_fn(f'\nChoose a dataset label\nRecording storage: {base}')
    for index, label in enumerate(labels, 1):
        suffix = ' (configured default)' if label == default else ''
        output_fn(f'  {index}. {label}{suffix}')
    if not labels:
        output_fn('  No existing datasets in this storage directory.')
    output_fn('Enter a number, type a label, or use "new LABEL" to create one.')
    while True:
        answer = read(f'Dataset [{default}]: ').strip()
        if not answer:
            selected = default
        elif answer.startswith('new '):
            selected = answer[4:].strip()
        elif answer.isdecimal():
            index = int(answer)
            if not 1 <= index <= len(labels):
                output_fn('Choose a listed number, or use "new LABEL" for a new label.')
                continue
            selected = labels[index - 1]
        else:
            selected = answer
        try:
            selected = validate_label(selected, base)
        except ValueError as exc:
            output_fn(str(exc))
            continue
        output_fn(f'Dataset selected: {selected}\nLocal folder: {base / selected}\n')
        return selected
