"""Resume a publication interruption from synthetic cached predictions only."""

from contextlib import ExitStack
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

import evaluate_models_100 as runner
from models_100_common import metrics, cohort_fingerprint
from tuning_common import digest, prediction_rows, read_json


class EvaluationResumeTests(unittest.TestCase):
    def test_finalize_after_interruption_never_loads_or_reruns_a_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output, old_calibration = root / "models", root / "calibration70"
            output.mkdir()
            definitions = {}
            pieces = {}
            for cohort in runner.COHORT_KEYS:
                pieces[cohort] = pd.DataFrame({"demo_filename": [cohort + ".dem"] * 4,
                    "demo_sha256": [cohort] * 4, "split": ["holdout"] * 4, "cohort": [cohort] * 4,
                    "round": [1, 1, 2, 2], "tick": [1, 2, 3, 4], "ct_win": [0, 0, 1, 1]})
            probability = [.1, .3, .6, .9]
            counts = {key: cohort_fingerprint(frame) for key, frame in pieces.items()}
            freeze = {"default_family": "lr", "cohorts": counts, "created_utc": "2026-01-01T00:00:00+00:00"}
            runner.write_json(output / "freeze.json", freeze)
            for size in (70, 100):
                for family in runner.FAMILIES:
                    directory = root / f"{family}{size}"
                    directory.mkdir()
                    definitions[f"{family}{size}"] = {"family": family, "size": size, "directory": directory, "calibrated": False}
                    if size == 70:
                        for cohort, name in [("control9", "test_predictions"), ("control5", "reused5_predictions")]:
                            prediction_rows(pieces[cohort], probability).to_parquet(directory / f"{name}.parquet", index=False)
            for size in (70, 100):
                definitions[f"lr{size}_calibrated"] = {"family": "lr", "size": size, "directory": root / f"cal{size}", "calibrated": True}
            for cohort, frame in pieces.items():
                folder = output / "evaluation" / cohort
                folder.mkdir(parents=True)
                for name in definitions:
                    path = folder / f"{name}.parquet"
                    prediction_rows(frame, probability).to_parquet(path, index=False)
                    runner.write_json(folder / f"{name}.json", {"freeze_sha256": digest(output / "freeze.json"),
                        "prediction_sha256": digest(path), "metrics": metrics(frame, probability)})
            validation = metrics(pieces["control9"], probability)
            for family in runner.FAMILIES:
                runner.write_json(output / family / "training_complete.json", {"validation": validation})
            runner.write_json(output / "calibration/selection.json", {"calibrated": validation, "selected_for_use": False})
            runner.write_json(old_calibration / "selection.json", {"selected_for_use": True})
            protocol = {"features": ["feature"], "limitations": ["Synthetic fixture"], "parameters": {family: {} for family in runner.FAMILIES}}
            before = {path: digest(path) for path in (output / "evaluation").rglob("*.parquet")}
            original_writer = runner.write_json

            def interrupt_final_marker(path, value):
                if Path(path) == output / "evaluation/complete.json":
                    raise OSError("Simulated interruption after comparison publication")
                original_writer(path, value)

            with ExitStack() as stack:
                for name, value in [("ROOT", root), ("OUT", output), ("CALIBRATION_70", old_calibration)]:
                    stack.enter_context(patch.object(runner, name, value))
                stack.enter_context(patch.object(runner, "prepare_protocol", return_value=protocol))
                stack.enter_context(patch.object(runner, "assert_frozen"))
                stack.enter_context(patch.object(runner, "assert_old_preserved"))
                stack.enter_context(patch.object(runner, "load_dataset", return_value=(None, pieces)))
                stack.enter_context(patch.object(runner, "definitions", return_value=definitions))
                no_predict = stack.enter_context(patch.object(runner, "predictor", side_effect=AssertionError("Cached finalization must not load a predictor")))
                stack.enter_context(patch("sys.stdout", new=io.StringIO()))
                with patch.object(runner, "write_json", side_effect=interrupt_final_marker):
                    with self.assertRaises(OSError):
                        runner.evaluate_once()
                self.assertTrue((output / "comparison.json").exists())
                self.assertFalse((output / "evaluation/complete.json").exists())
                comparison_sha = digest(output / "comparison.json")
                runner.evaluate_once()
                completed = read_json(output / "evaluation/complete.json")
                self.assertEqual(completed["comparison_sha256"], comparison_sha)
                self.assertTrue(completed["fresh_inference_completed"])
                self.assertFalse(completed["refitting_performed"])
                no_predict.assert_not_called()
                with self.assertRaises(ValueError):
                    runner.evaluate_once()
            self.assertEqual(before, {path: digest(path) for path in before})
            self.assertFalse(list(output.rglob("*.tmp")))

    def test_atomic_writer_leaves_prior_valid_json_on_serialization_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "marker.json"
            runner.write_json(path, {"valid": 1})
            before = path.read_bytes()
            with self.assertRaises(ValueError):
                runner.write_json(path, {"invalid": float("nan")})
            self.assertEqual(path.read_bytes(), before)
            self.assertFalse(list(path.parent.glob("*.tmp")))


if __name__ == "__main__":
    unittest.main()
