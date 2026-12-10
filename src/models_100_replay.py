"""Read-only replay adapter for the independently verified 100-demo release.

Availability never trains, opens outcome tables, or predicts a reserved match.
Missing/incomplete releases stay invisible; direct prediction fails closed.
"""

import json
from pathlib import Path

import joblib
import numpy as np

from equipment_replay import EventReplayUnavailable, _sha, predict_equipment_match, TACTICAL_POSITION_70
from probability_calibration import SigmoidMapper
from project_paths import project_file
from tactical_features import TACTICAL_FEATURES, load_zones

MODEL_KEYS = ("lr100", "hgb100", "mlp100")
RELEASE = Path("data/position_dataset_100/models")
COHORTS = {"train": 76, "control9": 9, "control5": 5, "fresh10": 10}


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _require(condition, message):
    if not condition:
        raise EventReplayUnavailable("Модели 100 демо пока недоступны: " + message)


def _inside(root, relative):
    relative = Path(relative)
    _require(not relative.is_absolute() and ".." not in relative.parts, "некорректный путь артефакта")
    resolved = (root / relative).resolve()
    _require(resolved.is_relative_to(root), "артефакт находится вне проекта")
    return resolved


def _frozen(root, freeze, relative):
    path = _inside(root, relative)
    expected = freeze["artifacts"].get(path.relative_to(root).as_posix())
    _require(expected is not None and _sha(path) == expected, "изменён замороженный артефакт " + path.name)
    return path


def _score(score):
    for name in ("accuracy", "brier"):
        value = score.get(name)
        _require(isinstance(value, (int, float)) and np.isfinite(value) and 0 <= value <= 1,
                 "некорректная оценка " + name)


def _metrics(registry, key, calibrated=False):
    item = registry["models"][key]
    score_key = key + ("_calibrated" if calibrated else "")
    scores = registry["_release"]["comparison"]["cohorts"]["control9"][score_key]
    return {"algorithm": item["label"] + (" · калибровка" if calibrated else ""),
            "test_accuracy": scores["accuracy"], "test_brier": scores["brier"],
            "train_matches": 76, "test_matches": 9, "dataset_demos": 100,
            "test_cohort": "control9", "test_label": "9 прежних контрольных матчей",
            "model_key": key, "calibrated": calibrated}


def load_registry100(root):
    """Return verified registry metadata or raise; never deserialize models here."""
    root = Path(root).resolve()
    folder = root / RELEASE
    try:
        freeze = _read(folder / "freeze.json")
        freeze_sha = _sha(folder / "freeze.json")
        registry = _read(_frozen(root, freeze, RELEASE / "registry.json"))
        comparison = _read(folder / "comparison.json")
        comparison_sha = _sha(folder / "comparison.json")
        verification = _read(folder / "verification.json")
        complete = _read(folder / "evaluation/complete.json")
        _require(verification.get("passed") is True
                 and verification.get("freeze_sha256") == freeze_sha
                 and verification.get("comparison_sha256") == comparison_sha,
                 "итоговая проверка отсутствует или относится к другой версии")
        _require(complete.get("freeze_sha256") == freeze_sha
                 and complete.get("comparison_sha256") == comparison_sha
                 and complete.get("fresh_inference_completed") is True
                 and complete.get("refitting_performed") is False,
                 "контрольная оценка ещё не завершена")
        _require(registry.get("schema_version") == 1 and registry.get("dataset_demos") == 100
                 and registry.get("train_demos") == 76 and registry.get("features") == TACTICAL_FEATURES
                 and registry.get("main_model_keys") == list(MODEL_KEYS)
                 and set(registry["models"]) == set(MODEL_KEYS), "не совпала схема реестра")
        _require(comparison.get("dataset_demos") == 100 and comparison.get("train_demos") == 76
                 and comparison.get("features") == 136 and comparison.get("threshold") == .5
                 and comparison.get("fresh_holdout_used_for_selection") is False
                 and comparison.get("monitoring_used_for_selection") is False,
                 "не совпал протокол контрольной оценки")
        _require(registry.get("default_model") in MODEL_KEYS
                 and registry["default_model"] == comparison.get("default_model")
                 and registry["default_model"] == freeze.get("default_family", "") + "100",
                 "не совпала модель, выбранная на обучающих матчах")
        for cohort, count in COHORTS.items():
            _require(registry["cohorts"][cohort]["demos"] == count
                     and registry["cohorts"][cohort] == freeze["cohorts"][cohort]
                     and registry["cohorts"][cohort] == comparison["counts"][cohort],
                     "не совпали разбиения матчей")

        plan = _read(_frozen(root, freeze, RELEASE / "plan.json"))
        _require(freeze.get("plan_sha256") == _sha(folder / "plan.json"), "изменён план эксперимента")
        manifest_relative = "data/position_dataset_100/tactical/feature_manifest.json"
        manifest_path = root / manifest_relative
        _require(plan["inputs"].get(manifest_relative) == _sha(manifest_path), "изменена схема тактических признаков")
        manifest = _read(manifest_path)
        zones_sha = _sha(project_file(root, "mirage_zones.json"))
        _require(manifest.get("features") == TACTICAL_FEATURES and manifest.get("zones_sha256") == zones_sha,
                 "не совпали 136 признаков или разметка зон Mirage")
        load_zones(project_file(root, "mirage_zones.json"))

        for key in MODEL_KEYS:
            item = registry["models"][key]
            family = key.removesuffix("100")
            directory = RELEASE / family
            expected = ([directory / "model.keras", directory / "state_scaler.npz", directory / "feature_schema.json"]
                        if family == "mlp" else [directory / "position_model.joblib"])
            _require(item.get("family") == family and item.get("kind") == ("mlp" if family == "mlp" else "joblib")
                     and item.get("directory") == directory.as_posix()
                     and item.get("artifacts") == [p.as_posix() for p in expected]
                     and item.get("metrics_path") == (directory / "evaluation.json").as_posix(),
                     "не совпали файлы модели " + key)
            for path in expected:
                _frozen(root, freeze, path)
            if family == "mlp":
                schema = _read(root / directory / "feature_schema.json")
                _require(schema.get("features") == TACTICAL_FEATURES and schema.get("state_width") == 136,
                         "не совпала схема MLP")
            report = _read(root / item["metrics_path"])
            _require(report.get("dataset_demos") == 100 and report.get("train_demos") == 76
                     and report.get("test_demos") == 9 and report.get("features") == TACTICAL_FEATURES
                     and report.get("fresh_holdout_used_for_selection") is False,
                     "не совпал отчёт модели " + key)
            for cohort in ("control9", "control5", "fresh10"):
                _require(report["cohorts"][cohort] == comparison["cohorts"][cohort][key],
                         "оценки модели не совпали с проверенным сравнением")
                _score(report["cohorts"][cohort])

        calibration = registry["calibration"]
        _require(calibration.get("base_key") == "lr100" and isinstance(calibration.get("accepted"), bool),
                 "не совпала схема калибровки")
        selection = _read(_frozen(root, freeze, RELEASE / "calibration/selection.json"))
        _require(selection.get("selected_for_use") == calibration["accepted"]
                 and selection.get("monitoring_used_for_selection") is False
                 and comparison.get("calibration_accepted_100") == calibration["accepted"],
                 "не совпало решение о калибровке")
        if calibration["accepted"]:
            _require(bool(selection.get("checks")) and all(v is True for v in selection["checks"].values()),
                     "калибровка не прошла проверки на обучающих матчах")
            _require(calibration.get("mapper_path") == (RELEASE / "calibration/mapper.json").as_posix()
                     and calibration.get("artifact") == (RELEASE / "calibration/position_model.joblib").as_posix(),
                     "не совпали файлы калибровки")
            _frozen(root, freeze, calibration["mapper_path"])
            _frozen(root, freeze, calibration["artifact"])
            calibrated_report = _read(folder / "calibration/evaluation.json")
            _require(calibrated_report.get("selected_for_use") is True
                     and calibrated_report.get("dataset_demos") == 100 and calibrated_report.get("train_demos") == 76,
                     "нет проверенных оценок калибровки")
            for cohort in ("control9", "control5", "fresh10"):
                _require(calibrated_report["cohorts"][cohort] == comparison["cohorts"][cohort]["lr100_calibrated"],
                         "не совпали оценки калибровки")
                _score(calibrated_report["cohorts"][cohort])
        registry["_release"] = {"comparison": comparison, "zones_sha256": zones_sha,
                                "revision": (freeze_sha, comparison_sha, _sha(folder / "verification.json"), zones_sha)}
        return registry
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
        if isinstance(error, EventReplayUnavailable):
            raise
        raise EventReplayUnavailable("Модели 100 демо пока недоступны: " + str(error)) from error


def available_models100(root):
    """Return key -> UI metadata; incomplete or changed releases return {}."""
    try:
        registry = load_registry100(root)
    except EventReplayUnavailable:
        return {}
    return {key: {**registry["models"][key], "default": registry["default_model"] == key,
                  "metrics": _metrics(registry, key), "calibrated_available": key == "lr100" and registry["calibration"]["accepted"],
                  "revision": registry["_release"]["revision"]} for key in MODEL_KEYS}


def model_revision100(root):
    return load_registry100(root)["_release"]["revision"]


def _predictor(root, registry, key):
    item = registry["models"][key]
    directory = root / item["directory"]
    if item["family"] == "mlp":
        from state_mlp import StateMLPPredictor
        predictor = StateMLPPredictor(directory).load()
        function = predictor.predict
    else:
        bundle = joblib.load(directory / "position_model.joblib")
        _require(bundle.get("features") == TACTICAL_FEATURES and bundle.get("experiment") == "fixed100"
                 and bundle.get("train_demos") == 76, "не совпала схема сохранённой модели")
        model = bundle["model"]
        _require(set(model.classes_) == {0, 1}, "не совпали классы модели")
        function = lambda states: model.predict_proba(states[TACTICAL_FEATURES])[:, list(model.classes_).index(1)]

    def predict(states):
        _require(np.isfinite(states[TACTICAL_FEATURES].to_numpy(dtype=float)).all(), "в кадре есть нечисловые признаки")
        return function(states)
    return predict


def predict100(root, index, replays, key, replay_dir=None, calibrated=False):
    """Use verified saved weights on an ordinary replay, preserving legacy paths."""
    root = Path(root).resolve()
    _require(key in MODEL_KEYS, "неизвестный ключ модели")
    registry = load_registry100(root)
    _require(index.get("map") == "de_mirage", "поддерживается только Mirage")
    from demo_import import reserved_import_source
    _require(not reserved_import_source(root, index.get("source_demo", ""), index.get("source_sha256")),
             "зарезервированные контрольные демки не открываются для интерактивного разбора")
    mapper = None
    if calibrated:
        _require(key == "lr100" and registry["calibration"]["accepted"], "калибровка не принята для этой модели")
        mapper = SigmoidMapper(**_read(root / registry["calibration"]["mapper_path"]))
        _require(np.isfinite([mapper.slope, mapper.intercept]).all() and mapper.slope >= 0,
                 "некорректный калибратор")
    report = {"zones_sha256": registry["_release"]["zones_sha256"], "state_features": TACTICAL_FEATURES}
    result = predict_equipment_match(root, index, replays, TACTICAL_POSITION_70, replay_dir=replay_dir,
                                    state_predictor=_predictor(root, registry, key), dataset_stage=100,
                                    tactical_report_override=report, metrics_override=_metrics(registry, key, calibrated),
                                    probability_mapper=mapper)
    for replay in result.values():
        replay["model_release"] = {"dataset_demos": 100, "train_demos": 76, "key": key, "calibrated": calibrated,
                                    "freeze_sha256": registry["_release"]["revision"][0], "metric_cohort": "control9"}
    return result
