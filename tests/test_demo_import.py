"""User imports: unknown source identity, exact predictions and job failures."""

import copy
import io
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import demo_import as importer
import equipment_replay as api

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data/sample_replay"


class DemoImport(unittest.TestCase):
    def setUp(self):
        # These tiny fixtures test import behavior independently of host capacity.
        capacity = patch.object(importer.shutil, 'disk_usage',
                                return_value=SimpleNamespace(free=2 * 1024**3))
        self.disk_usage = capacity.start()
        self.addCleanup(capacity.stop)

    @classmethod
    def setUpClass(cls):
        (ROOT / "report_work").mkdir(exist_ok=True)
        cls.temporary = tempfile.TemporaryDirectory(dir=ROOT / "report_work", prefix="import_tests_")
        cls.root = Path(cls.temporary.name)
        cls.package = cls.root / "data/local_replays/example"
        cls.package.mkdir(parents=True)
        cls.index = json.loads((SAMPLE / "index.json").read_text(encoding="utf-8"))
        cls.replays = {r["round"]: json.loads((SAMPLE / r["file"]).read_text(encoding="utf-8")) for r in cls.index["rounds"]}
        meta, _ = api.replay_requests(ROOT, cls.index, cls.replays, 70)
        cls.source = cls.root / "unregistered.dem"
        cls.source.write_bytes(b"PBDEMS2\x00" + b"Synthetic input for identity test; no native extraction" * 2)
        cls.digest = importer.file_sha256(cls.source)
        for name in ["radar.png", "equipment.parquet", *[r["file"] for r in cls.index["rounds"]]]:
            shutil.copyfile(SAMPLE / name, cls.package / name)
        events = pd.read_parquet(ROOT / "data/position_dataset_70/events/events.parquet",
                                 filters=[("demo_sha256", "==", meta["sha256"])])
        events["demo_sha256"] = cls.digest
        events["demo_filename"] = "unregistered.dem"
        events.to_parquet(cls.package / "events.parquet", index=False)
        sidecar = json.loads((SAMPLE / "equipment_manifest.json").read_text(encoding="utf-8"))
        cls.local_index = {**cls.index, "import_schema_version": 1, "source_sha256": cls.digest,
                           "source_demo": "unregistered.dem"}
        names = ["radar.png", "equipment.parquet", "events.parquet", *[r["file"] for r in cls.index["rounds"]]]
        cls.manifest = {**meta, "sha256": cls.digest, "file": "unregistered.dem", "map": "de_mirage", "complete": True,
                        "schema_version": 1, "equipment_schema_version": sidecar["equipment_schema_version"],
                        "requests_sha256": sidecar["requests_sha256"],
                        "files_sha256": {name: importer.file_sha256(cls.package / name) for name in names}}
        importer._json(cls.package / "index.json", cls.local_index)
        importer._json(cls.package / "import_manifest.json", cls.manifest)
        cls.protected = {api.equipment_model_path(ROOT, key): api._sha(api.equipment_model_path(ROOT, key))
                         for key in [api.TUNED_POSITION_70, api.HGB_REGULARIZED_70, api.TUNED_MLP_70]}

    @classmethod
    def tearDownClass(cls):
        for path, expected in cls.protected.items():
            assert api._sha(path) == expected, path
        cls.temporary.cleanup()

    def test_unknown_source_and_all_three_model_parity(self):
        self.assertTrue(importer.imported_package_ready(self.package))
        for key in [api.TUNED_POSITION_70, api.HGB_REGULARIZED_70, api.TUNED_MLP_70]:
            with threadpool_limits(limits=4):
                original = api.predict_equipment_match(ROOT, self.index, copy.deepcopy(self.replays), key, replay_dir=SAMPLE)
                with patch.object(api, "equipment_source_metadata", side_effect=AssertionError("No registry lookup allowed")):
                    imported = api.predict_equipment_match(ROOT, self.local_index, copy.deepcopy(self.replays), key,
                                                           replay_dir=self.package)
            for number in original:
                np.testing.assert_array_equal([f["ct_probability"] for f in original[number]["frames"]],
                                              [f["ct_probability"] for f in imported[number]["frames"]])
                self.assertEqual(original[number]["summary"], imported[number]["summary"])
                self.assertEqual(imported[number]["equipment_context"]["source_sha256"], self.digest)
                self.assertEqual(imported[number]["duration"], self.replays[number]["duration"])

    def test_modified_sidecar_and_unsafe_round_path_rejected(self):
        bad = copy.deepcopy(self.local_index)
        bad["rounds"][0]["file"] = "../example/round_2.json"
        # Parent traversal spelling still resolves within package; an actual escape is rejected.
        bad["rounds"][0]["file"] = "../../../../unregistered.dem"
        self.assertFalse(importer.imported_package_ready(self.package, bad))
        broken = copy.deepcopy(self.manifest)
        broken["files_sha256"]["equipment.parquet"] = "0" * 64
        importer._json(self.package / "import_manifest.json", broken)
        try:
            with self.assertRaises(ValueError):
                importer.local_import_metadata(self.package, self.local_index)
        finally:
            importer._json(self.package / "import_manifest.json", self.manifest)

    def test_calibration_hook_uses_unrounded_probability_and_metrics(self):
        class Mapper:
            def transform(self, probability):
                self.raw = np.asarray(probability).copy()
                return .1 + .8 * self.raw
        mapper = Mapper()
        metrics = {"algorithm": "test calibrated LR", "test_accuracy": .5, "test_brier": .2,
                   "test_matches": 9, "train_matches": 56}
        with threadpool_limits(limits=4):
            result = api.predict_equipment_match(ROOT, self.local_index, copy.deepcopy(self.replays),
                                                 api.TUNED_POSITION_70, replay_dir=self.package,
                                                 probability_mapper=mapper, metrics_override=metrics)
        active = [f for replay in result.values() for f in replay["frames"] if f["time"] < replay["outcome_time"]]
        self.assertTrue(np.any(np.abs(mapper.raw - np.round(mapper.raw, 4)) > 1e-8))
        np.testing.assert_array_equal([f["ct_probability"] for f in active], np.round(.1 + .8 * mapper.raw, 4))
        self.assertEqual(result[2]["model_metrics"], metrics)
        bad = type("BadMapper", (), {"transform": lambda self, p: np.full(len(p), np.nan)})()
        with self.assertRaises(api.EventReplayUnavailable):
            api.predict_equipment_match(ROOT, self.local_index, copy.deepcopy(self.replays), api.TUNED_POSITION_70,
                                         replay_dir=self.package, probability_mapper=bad)

    def test_completed_job_reused_without_parse_or_process(self):
        status = {"job_id": self.digest, "state": "complete", "output_dir": str(self.package),
                  "created_at": importer._now(), "updated_at": importer._now(), "progress": 1.0, "message": "done"}
        importer._json(importer._job_dir(self.root, self.digest) / "status.json", status)
        with patch.object(importer.subprocess, "Popen", side_effect=AssertionError("Should reuse completed import")):
            result = importer.start_import(self.root, source_path=self.source)
        self.assertEqual(result["state"], "complete")
        self.assertEqual(result["output_dir"], str(self.package))

    def test_unsupported_map_and_non_demo_rejected(self):
        bad = self.root / "not_demo.dem"
        bad.write_bytes(b"not a CS2 demo" * 3)
        with self.assertRaisesRegex(ValueError, "CS2"):
            importer.start_import(self.root, source_path=bad)
        fake = type("OtherMap", (), {"header": {"map_name": "de_dust2"}})()
        with patch("awpy.Demo", return_value=fake):
            with self.assertRaisesRegex(ValueError, "Mirage"):
                importer.prepare_import(self.source, self.root / "wrong_map", self.root)
        self.assertFalse((self.root / "wrong_map/index.json").exists())

    def test_low_disk_space_preserves_source_and_leaves_no_upload_or_job(self):
        self.disk_usage.return_value.free = 128 * 1024**2
        original = self.source.read_bytes()
        jobs = importer._job_root(self.root)
        before_jobs = set(jobs.glob('*/status.json'))
        uploads = self.root / 'data/local_replays/.uploads'
        before_uploads = set(uploads.iterdir()) if uploads.exists() else set()
        with self.assertRaisesRegex(ValueError, '512'):
            importer.start_import(self.root, source_path=self.source)
        with self.assertRaisesRegex(ValueError, 'Недостаточно места'):
            importer.start_import(self.root, upload=io.BytesIO(original), filename='low_space.dem')
        self.assertEqual(self.source.read_bytes(), original)
        self.assertEqual(set(jobs.glob('*/status.json')), before_jobs)
        self.assertEqual(set(uploads.iterdir()), before_uploads)

    def test_rejected_uploads_leave_no_orphan_copies_and_preserve_originals(self):
        upload_root = self.root / 'data/local_replays/.uploads'
        upload_root.mkdir(parents=True, exist_ok=True)
        existing = upload_root / 'existing_job'
        existing.mkdir(exist_ok=True)
        previous_source = existing / 'kept.dem'
        previous_source.write_bytes(self.source.read_bytes())
        before = {path: path.read_bytes() for path in upload_root.rglob('*.dem')}
        for content in (b'', b'not a CS2 recording' * 5):
            with self.assertRaises(ValueError):
                importer.start_import(self.root, upload=io.BytesIO(content), filename='bad.dem')
            self.assertEqual({path: path.read_bytes() for path in upload_root.rglob('*.dem')}, before)
        original = self.source.read_bytes()
        with patch.object(importer, 'reserved_import_source', return_value=True):
            with self.assertRaisesRegex(ValueError, 'зарезервирована'):
                importer.start_import(self.root, upload=io.BytesIO(original), filename='reserved.dem')
            with self.assertRaisesRegex(ValueError, 'зарезервирована'):
                importer.start_import(self.root, source_path=self.source)
        self.assertEqual(self.source.read_bytes(), original)
        self.assertEqual({path: path.read_bytes() for path in upload_root.rglob('*.dem')}, before)
        self.assertEqual(list(upload_root.iterdir()), [existing])

    def test_sealed_dataset_roles_and_job_paths(self):
        registry = self.root / "data/position_dataset_100/position_demos.json"
        importer._json(registry, [{"file": self.source.name, "sha256": self.digest, "split": "sealed_test"}])
        try:
            with self.assertRaisesRegex(ValueError, "зарезервирована"):
                importer.start_import(self.root, source_path=self.source)
            self.assertTrue(importer.reserved_import_source(self.root, "renamed.dem", self.digest))
        finally:
            registry.unlink()
        with self.assertRaises(ValueError):
            importer.read_job(self.root, "../private")

    def test_frozen_source_manifest_blocks_holdout_before_registry_exists(self):
        dataset = self.root / "data/position_dataset_100"
        registry = dataset / "position_demos.json"
        self.assertFalse(registry.exists())
        source_manifest = dataset / "demo_sources.json"
        importer._json(source_manifest, {"demos": [{"filename": "12345__" + self.source.name,
                                                    "expected_sha256": self.digest,
                                                    "split": "holdout", "cohort": "fresh_holdout_100"}]})
        try:
            self.assertTrue(importer.reserved_import_source(self.root, "renamed.dem", self.digest))
            self.assertTrue(importer.reserved_import_source(self.root, self.source.name, None))
            with self.assertRaisesRegex(ValueError, "зарезервирована"):
                importer.start_import(self.root, source_path=self.source)
            self.assertFalse(importer.reserved_import_source(self.root, "unrelated.dem", "9" * 64))
        finally:
            source_manifest.unlink()

    def test_cooperative_cancel_publishes_no_index(self):
        digest = "a" * 64
        directory = importer._job_dir(self.root, digest)
        status = {"job_id": digest, "state": "queued", "source_path": str(self.source),
                  "source_name": self.source.name, "output_dir": str(self.root / "cancelled"),
                  "created_at": importer._now(), "updated_at": importer._now(), "progress": 0.0, "pid": None}
        importer._json(directory / "status.json", status)
        returned = importer.cancel_import(self.root, digest)
        self.assertEqual(returned["state"], "cancel_requested")
        importer._worker(self.root, digest)
        final = importer.read_job(self.root, digest)
        self.assertEqual(final["state"], "cancelled")
        self.assertFalse((self.root / "cancelled/index.json").exists())


if __name__ == "__main__":
    unittest.main()
