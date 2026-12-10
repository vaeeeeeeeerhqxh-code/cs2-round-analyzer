"""Release-gating and real replay parity without evaluating any new match.

The isolated 100-release fixture deliberately reuses copied 70-demo weights;
its invented metrics test metadata routing only, never model quality.
"""

import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import demo_import
import equipment_replay as legacy
import models_100_replay as api
from equipment_features import PLAYER_COUNT_FIELDS
from probability_calibration import SigmoidMapper
from project_paths import project_file
from tactical_features import TACTICAL_FEATURES

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data/sample_replay"
OLD_KEYS = {"lr100": legacy.TUNED_POSITION_70, "hgb100": legacy.HGB_REGULARIZED_70, "mlp100": legacy.TUNED_MLP_70}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


class Models100Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(dir=ROOT / "report_work", prefix="replay100_tests_")
        cls.root = Path(cls.temporary.name)
        cls.folder = cls.root / api.RELEASE
        cls.folder.mkdir(parents=True)
        shutil.copyfile(project_file(ROOT, "mirage_zones.json"), cls.root / "mirage_zones.json")
        cls.index = json.loads((SAMPLE / "index.json").read_text(encoding="utf-8"))
        cls.replays = {r["round"]: json.loads((SAMPLE / r["file"]).read_text(encoding="utf-8")) for r in cls.index["rounds"]}
        cls.meta, _ = legacy.replay_requests(ROOT, cls.index, cls.replays, 70)
        cls.sample = cls.root / "data/sample_replay"
        shutil.copytree(SAMPLE, cls.sample)
        dataset = cls.root / "data/position_dataset_100"
        write(dataset / "position_demos.json", [cls.meta])
        write(dataset / "events/event_manifest.json", {"files": [cls.meta]})
        events = pd.read_parquet(ROOT / "data/position_dataset_70/events/events.parquet",
                                 filters=[("demo_sha256", "==", cls.meta["sha256"])])
        events.to_parquet(dataset / "events/events.parquet", index=False)
        cls.protected = {}
        models = {}
        for key, oldkey in OLD_KEYS.items():
            family = key.removesuffix("100")
            old = legacy.equipment_model_path(ROOT, oldkey)
            cls.protected[old] = legacy._sha(old)
            directory = cls.folder / family
            directory.mkdir()
            if family == "mlp":
                names = ["model.keras", "state_scaler.npz", "feature_schema.json"]
                for name in names:
                    shutil.copyfile(old.parent / name, directory / name)
            else:
                names = ["position_model.joblib"]
                bundle = joblib.load(old)
                joblib.dump({**bundle, "experiment": "fixed100", "train_demos": 76}, directory / names[0])
            models[key] = {"family": family, "label": family.upper() + " · 100 демо (test fixture)",
                           "kind": "mlp" if family == "mlp" else "joblib",
                           "directory": directory.relative_to(cls.root).as_posix(),
                           "artifacts": [(directory / name).relative_to(cls.root).as_posix() for name in names],
                           "metrics_path": (directory / "evaluation.json").relative_to(cls.root).as_posix(),
                           "oof": {"accuracy": .7}, "parameters": {}}
        mapper = SigmoidMapper(.85, .12)
        write(cls.folder / "calibration/mapper.json", vars(mapper))
        shutil.copyfile(cls.folder / "lr/position_model.joblib", cls.folder / "calibration/position_model.joblib")
        write(cls.folder / "calibration/selection.json", {"selected_for_use": True, "checks": {"fixture_guard": True},
                                                          "monitoring_used_for_selection": False})
        cohorts = {key: {"demos": value} for key, value in api.COHORTS.items()}
        cls.registry = {"schema_version": 1, "dataset_demos": 100, "train_demos": 76, "features": TACTICAL_FEATURES,
                        "default_model": "lr100", "main_model_keys": list(api.MODEL_KEYS), "cohorts": cohorts, "models": models,
                        "calibration": {"base_key": "lr100", "accepted": True,
                                        "mapper_path": (api.RELEASE / "calibration/mapper.json").as_posix(),
                                        "artifact": (api.RELEASE / "calibration/position_model.joblib").as_posix()}}
        write(cls.folder / "registry.json", cls.registry)
        manifest = dataset / "tactical/feature_manifest.json"
        write(manifest, {"features": TACTICAL_FEATURES, "zones_sha256": legacy._sha(cls.root / "mirage_zones.json")})
        write(cls.folder / "plan.json", {"inputs": {manifest.relative_to(cls.root).as_posix(): legacy._sha(manifest)}})
        cls.freeze = {"default_family": "lr", "cohorts": cohorts, "plan_sha256": legacy._sha(cls.folder / "plan.json"),
                      "artifacts": {p.relative_to(cls.root).as_posix(): legacy._sha(p) for p in cls.folder.rglob("*") if p.is_file()}}
        write(cls.folder / "freeze.json", cls.freeze)
        scores = {key: {"accuracy": .73, "brier": .17} for key in (*api.MODEL_KEYS, "lr100_calibrated")}
        scores["lr100_calibrated"] = {"accuracy": .72, "brier": .16}
        comparison = {"dataset_demos": 100, "train_demos": 76, "features": 136, "threshold": .5,
                      "fresh_holdout_used_for_selection": False, "monitoring_used_for_selection": False,
                      "default_model": "lr100", "counts": cohorts, "calibration_accepted_100": True,
                      "cohorts": {name: scores for name in ("control9", "control5", "fresh10")}}
        write(cls.folder / "comparison.json", comparison)
        for key in api.MODEL_KEYS:
            write(cls.root / models[key]["metrics_path"], {"dataset_demos": 100, "train_demos": 76, "test_demos": 9,
                  "features": TACTICAL_FEATURES, "fresh_holdout_used_for_selection": False,
                  "cohorts": {name: scores[key] for name in ("control9", "control5", "fresh10")}})
        write(cls.folder / "calibration/evaluation.json", {"dataset_demos": 100, "train_demos": 76, "selected_for_use": True,
              "cohorts": {name: scores["lr100_calibrated"] for name in ("control9", "control5", "fresh10")}})
        evidence = {"freeze_sha256": legacy._sha(cls.folder / "freeze.json"),
                    "comparison_sha256": legacy._sha(cls.folder / "comparison.json")}
        write(cls.folder / "verification.json", {**evidence, "passed": True})
        write(cls.folder / "evaluation/complete.json", {**evidence, "fresh_inference_completed": True, "refitting_performed": False})

        cls.imported = cls.root / "data/local_replays/unknown_match"
        shutil.copytree(cls.sample, cls.imported)
        cls.unknown_sha = "b" * 64
        cls.import_index = {**cls.index, "import_schema_version": 1, "source_demo": "unknown_match.dem", "source_sha256": cls.unknown_sha}
        events["demo_sha256"] = cls.unknown_sha
        events["demo_filename"] = "unknown_match.dem"
        events.to_parquet(cls.imported / "events.parquet", index=False)
        sidecar = json.loads((cls.sample / "equipment_manifest.json").read_text(encoding="utf-8"))
        names = ["equipment.parquet", "radar.png", "events.parquet", *[r["file"] for r in cls.index["rounds"]]]
        write(cls.imported / "import_manifest.json", {**cls.meta, "file": "unknown_match.dem", "sha256": cls.unknown_sha,
              "map": "de_mirage", "complete": True, "schema_version": 1,
              "equipment_schema_version": sidecar["equipment_schema_version"], "requests_sha256": sidecar["requests_sha256"],
              "files_sha256": {name: legacy._sha(cls.imported / name) for name in names}})
        write(cls.imported / "index.json", cls.import_index)

    @classmethod
    def tearDownClass(cls):
        for path, expected in cls.protected.items():
            assert legacy._sha(path) == expected, path
        cls.temporary.cleanup()

    def test_available_only_after_completed_verified_release_without_loading_weights(self):
        with patch.object(api.joblib, "load", side_effect=AssertionError("Availability must not load weights")):
            available = api.available_models100(self.root)
        self.assertEqual(list(available), list(api.MODEL_KEYS))
        self.assertTrue(available["lr100"]["default"])
        self.assertTrue(available["lr100"]["calibrated_available"])
        self.assertEqual(available["hgb100"]["metrics"]["train_matches"], 76)
        self.assertEqual(available["hgb100"]["metrics"]["test_cohort"], "control9")
        for relative in ("freeze.json", "comparison.json", "verification.json", "evaluation/complete.json"):
            path = self.folder / relative
            original = path.read_bytes()
            try:
                path.unlink()
                self.assertEqual(api.available_models100(self.root), {})
                with self.assertRaises(legacy.EventReplayUnavailable), patch.object(api.joblib, "load", side_effect=AssertionError("Do not load")):
                    api.predict100(self.root, self.index, copy.deepcopy(self.replays), "lr100", self.sample)
            finally:
                path.write_bytes(original)

    def test_model_hash_zones_schema_and_verification_tampering_fail_closed(self):
        cases = [(self.folder / "hgb/position_model.joblib", b"tampered weights"),
                 (self.root / "mirage_zones.json", b"{}"),
                 (self.folder / "mlp/feature_schema.json", b'{"features": []}'),
                 (self.folder / "verification.json", b'[]'),
                 (self.folder / "verification.json", b'{"passed": true, "freeze_sha256": "stale"}'),
                 (self.folder / "lr/evaluation.json", b'{}')]
        for path, changed in cases:
            original = path.read_bytes()
            try:
                path.write_bytes(changed)
                self.assertEqual(api.available_models100(self.root), {})
            finally:
                path.write_bytes(original)

    def test_three_copied_weights_match_legacy_on_exact_sample_and_unknown_import(self):
        with threadpool_limits(limits=4):
            for key, oldkey in OLD_KEYS.items():
                original = legacy.predict_equipment_match(ROOT, self.index, copy.deepcopy(self.replays), oldkey, replay_dir=SAMPLE)
                current = api.predict100(self.root, self.index, copy.deepcopy(self.replays), key, self.sample)
                with patch.object(legacy, "equipment_source_metadata", side_effect=AssertionError("Import needs no registry")):
                    imported = api.predict100(self.root, self.import_index, copy.deepcopy(self.replays), key, self.imported)
                for number in original:
                    expected = [f["ct_probability"] for f in original[number]["frames"]]
                    for result in (current, imported):
                        self.assertEqual([f["ct_probability"] for f in result[number]["frames"]], expected)
                        self.assertEqual(result[number]["duration"], original[number]["duration"])
                        self.assertEqual(result[number]["model_metrics"]["train_matches"], 76)
                        self.assertEqual(result[number]["model_metrics"]["test_matches"], 9)
                        self.assertEqual(result[number]["model_release"]["key"], key)
                        self.assertTrue(result[number]["equipment_context"]["exact_ticks"])

    def test_equipment_display_uses_exact_live_inventory_and_freezes_after_outcome(self):
        with threadpool_limits(limits=4):
            replay = api.predict100(self.root, self.index, copy.deepcopy(self.replays),
                                    'lr100', self.sample)[2]
        active = [frame for frame in replay['frames'] if frame['time'] < replay['outcome_time']]
        terminal = [frame for frame in replay['frames'] if frame['time'] >= replay['outcome_time']]
        first = active[0]
        self.assertEqual(first['equipment']['CT']['value'], 20500)
        self.assertEqual(first['equipment']['T']['value'], 2650)
        self.assertEqual(first['equipment']['CT']['rifles'], 3)
        self.assertEqual(first['equipment']['CT']['smgs'], 2)
        self.assertEqual(first['equipment']['T']['pistols'], 5)
        self.assertEqual(first['equipment']['CT']['armored'], 5)
        self.assertEqual(first['equipment']['T']['armored'], 1)

        later = next(frame for frame in active if any(player['hp'] <= 0 for player in frame['players']))
        self.assertTrue(any(event['type'] == 'kill' and event['time'] < later['time']
                            for event in replay['events']))
        # A dead player's stale frame value makes accidentally counting all players observable.
        self.assertGreater(sum(player['equipment_value'] for player in later['players']
                               if player['hp'] <= 0), 0)
        sidecar = pd.read_parquet(self.sample / 'equipment.parquet')
        boundary = next(item for item in self.meta['round_boundaries'] if item['round'] == 2)
        for frame in (first, later):
            tick = frame.get('tick', int(boundary['start_tick']) + round(frame['time'] * self.meta['tick_rate']))
            native = sidecar.loc[sidecar['round'].eq(2) & sidecar['tick'].eq(tick)].copy()
            native.index = native['steamid'].astype(str)
            self.assertEqual(len(native), 10)
            self.assertEqual(set(frame['player_loadouts']), {player['id'] for player in frame['players']})
            for player in frame['players']:
                row = native.loc[player['id']]
                loadout = frame['player_loadouts'][player['id']]
                for field in ('primary_weapon', 'secondary_weapon', 'armor', 'helmet',
                              'inventory_known', *PLAYER_COUNT_FIELDS):
                    self.assertEqual(loadout[field], row[field], (frame['time'], player['id'], field))
            for side in ('CT', 'T'):
                live = [player for player in frame['players'] if player['side'] == side and player['hp'] > 0]
                native_live = native.loc[[player['id'] for player in live]]
                expected = {
                    'value': sum(player['equipment_value'] for player in live),
                    'alive': len(live), 'armored': int(native_live['armor'].gt(0).sum()),
                    'armor': int(native_live['armor'].sum()), 'helmets': int(native_live['helmet'].sum()),
                    'kits': sum(bool(player['defuse_kit']) for player in live),
                    'inventory_complete': bool(native_live['inventory_known'].all()),
                    **{field: int(native_live[field].sum()) for field in PLAYER_COUNT_FIELDS},
                }
                for field, value in expected.items():
                    self.assertEqual(frame['equipment'][side][field], value, (frame['time'], side, field))

        for frame in active:
            self.assertEqual(frame['equipment_time'], frame['time'])
            self.assertIs(frame['equipment_frozen'], False)
        self.assertTrue(terminal)
        for frame in terminal:
            self.assertEqual(frame['equipment'], active[-1]['equipment'])
            self.assertEqual(frame['player_loadouts'], active[-1]['player_loadouts'])
            self.assertEqual(frame['equipment_time'], active[-1]['time'])
            self.assertIs(frame['equipment_frozen'], True)

    def test_calibration_precedes_rounding_and_rejects_other_models(self):
        captured = []
        real = api._predictor
        def recording_predictor(root, registry, key):
            predict = real(root, registry, key)
            def record(frame):
                values = predict(frame)
                captured.append(values.copy())
                return values
            return record
        with threadpool_limits(limits=4), patch.object(api, "_predictor", side_effect=recording_predictor):
            result = api.predict100(self.root, self.index, copy.deepcopy(self.replays), "lr100", self.sample, calibrated=True)
        raw = captured[0]
        self.assertTrue(np.any(np.abs(raw - np.round(raw, 4)) > 1e-8))
        expected = np.round(SigmoidMapper(.85, .12).transform(raw), 4)
        actual = [f["ct_probability"] for r in result.values() for f in r["frames"] if f["time"] < r["outcome_time"]]
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(result[2]["model_metrics"]["test_brier"], .16)
        self.assertTrue(result[2]["model_metrics"]["calibrated"])
        with self.assertRaisesRegex(legacy.EventReplayUnavailable, "калибровка"):
            api.predict100(self.root, self.index, copy.deepcopy(self.replays), "hgb100", self.sample, calibrated=True)
        rejected = api.load_registry100(self.root)
        rejected["calibration"]["accepted"] = False
        with patch.object(api, "load_registry100", return_value=rejected), \
             patch.object(api, "_predictor", side_effect=AssertionError("Rejected calibration must not load a model")), \
             self.assertRaisesRegex(legacy.EventReplayUnavailable, "калибровка"):
            api.predict100(self.root, self.index, copy.deepcopy(self.replays), "lr100", self.sample, calibrated=True)

    def test_reserved_source_never_reaches_predictor_even_with_completed_release(self):
        path = self.root / "data/position_dataset_100/demo_sources.json"
        write(path, {"demos": [{"filename": "unknown_match.dem", "expected_sha256": self.unknown_sha, "split": "holdout"}]})
        try:
            with self.assertRaisesRegex(legacy.EventReplayUnavailable, "зарезервированные"), \
                 patch.object(api, "_predictor", side_effect=AssertionError("No fresh inference")):
                api.predict100(self.root, self.import_index, copy.deepcopy(self.replays), "lr100", self.imported)
        finally:
            path.unlink()


if __name__ == "__main__":
    unittest.main()
