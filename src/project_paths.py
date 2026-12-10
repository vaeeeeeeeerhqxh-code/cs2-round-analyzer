"""Project locations, including explicit relocations of historical artifacts.

The training snapshot and the executing source are deliberately separate:
frozen_input verifies past evidence; source_file always identifies active code.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
ASSETS = ROOT / 'assets'


def _relative(root, relative):
    root = Path(root).resolve()
    path = Path(relative)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('Expected a relative path within the project')
    result = (root / path).resolve()
    if not result.is_relative_to(root):
        raise ValueError('Path leaves the project')
    return result


def _layout(root):
    path = Path(root) / 'archive/layout_manifest.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}


def project_file(root, relative):
    """Resolve moved assets/results; isolated old-layout fixtures still work."""
    name = Path(relative).as_posix()
    _relative(root, name)
    return _relative(root, _layout(root).get('data_files', {}).get(name, name))


def source_file(root, relative):
    """Return current source, never a historical snapshot, for training checks."""
    name = Path(relative).as_posix()
    direct = _relative(root, name)
    if (Path(root) / 'src').is_dir() and not name.startswith('src/'):
        return _relative(root, 'src/' + name)
    return direct


def frozen_input(root, relative):
    """Locate the unchanged implementation/data used for an existing result."""
    name = Path(relative).as_posix()
    _relative(root, name)
    historical = _layout(root).get('frozen_sources', {}).get(name)
    return _relative(root, historical) if historical else project_file(root, name)
