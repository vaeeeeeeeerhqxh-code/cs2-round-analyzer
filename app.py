"""Start the CS2 interface; implementation lives in src/."""
from pathlib import Path
import runpy
import sys

source = Path(__file__).resolve().parent / 'src'
if str(source) not in sys.path:
    sys.path.insert(0, str(source))
runpy.run_path(str(source / 'app.py'), run_name='__main__')
