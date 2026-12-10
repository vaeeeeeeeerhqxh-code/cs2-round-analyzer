"""Make active source and shared test fixtures available to unittest discovery."""

from pathlib import Path
import sys

_TESTS = Path(__file__).resolve().parent
_ROOT = _TESTS.parent
for _directory in reversed((_ROOT / 'src', _TESTS)):
    _path = str(_directory)
    if _path not in sys.path:
        sys.path.insert(0, _path)
