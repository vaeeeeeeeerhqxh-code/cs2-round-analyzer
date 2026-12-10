"""Archived evidence validates old results without authorizing changed training."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import evaluate_models_100 as evaluator
import train_models_100 as trainer
from tuning_common import digest, write_json


class ProjectLayoutTests(unittest.TestCase):
    def test_archived_source_verifies_results_but_changed_active_source_blocks_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / 'data/models'
            output.mkdir(parents=True)
            active = root / 'src/train_models_100.py'
            snapshot = root / 'archive/frozen_sources/train_models_100.py'
            asset = root / 'assets/mirage_zones.json'
            for path in (active, snapshot, asset):
                path.parent.mkdir(parents=True, exist_ok=True)
            snapshot.write_bytes(b'original training implementation\n')
            active.write_bytes(b'changed active training implementation\n')
            asset.write_bytes(b'{"zones": "unchanged geometry"}\n')
            write_json(root / 'archive/layout_manifest.json', {
                'frozen_sources': {'train_models_100.py': 'archive/frozen_sources/train_models_100.py'},
                'data_files': {'mirage_zones.json': 'assets/mirage_zones.json'},
            })
            weights = output / 'model.joblib'
            weights.write_bytes(b'unchanged saved weights')
            plan = {'inputs': {'train_models_100.py': digest(snapshot),
                               'mirage_zones.json': digest(asset)}}
            write_json(output / 'plan.json', plan)
            freeze = {'artifacts': {'data/models/model.joblib': digest(weights)},
                      'plan_sha256': digest(output / 'plan.json')}

            with patch.object(evaluator, 'ROOT', root), patch.object(evaluator, 'OUT', output), \
                 patch.object(trainer, 'ROOT', root):
                evaluator.assert_frozen(freeze)
                with self.assertRaisesRegex(ValueError, 'Frozen training input changed: train_models_100.py'):
                    trainer.assert_plan(plan)

                # Matching active code can authorize fitting; an archived copy alone cannot.
                active.write_bytes(snapshot.read_bytes())
                trainer.assert_plan(plan)

                # Relocation must retain source, asset, and model tamper checks.
                for path in (snapshot, asset, weights):
                    with self.subTest(tampered=path.relative_to(root).as_posix()):
                        before = path.read_bytes()
                        try:
                            path.write_bytes(b'tampered')
                            with self.assertRaises(ValueError):
                                evaluator.assert_frozen(freeze)
                        finally:
                            path.write_bytes(before)


if __name__ == '__main__':
    unittest.main()
