"""Read-only verification of saved evidence and the source archive."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from project_paths import frozen_input, project_file


def verify():
    manifest = json.loads((ROOT / 'archive/preservation_manifest.json').read_text(encoding='utf-8'))
    failures = []
    counts = {}
    for group in ('saved_evidence', 'archived_sources', 'frozen_sources'):
        items = manifest[group]
        counts[group] = len(items)
        for relative, expected in items.items():
            path = (frozen_input(ROOT, relative) if group == 'frozen_sources'
                    else project_file(ROOT, relative))
            if not path.is_relative_to(ROOT) or not path.is_file():
                failures.append(relative + ': missing or outside project')
                continue
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if digest != expected:
                failures.append(relative + ': changed')
    print(json.dumps({'passed': not failures, 'checked': counts, 'failures': failures}, indent=2))
    return bool(failures)


if __name__ == '__main__':
    sys.exit(verify())
