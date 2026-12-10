"""Assemble the defense evidence from saved predictions; never train or replace models."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from train_position_model import evaluate, round_weights
from tactical_features import TACTICAL_FEATURES

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'reports/2026-12-07/evidence'
DEFINITIONS = [
    ('lr', 'Логистическая регрессия', 'Логистикалық регрессия', 'tuning/classic',
     'position_model_metrics.json', 'position_model.joblib', 'tuned_position_70',
     'Прозрачная базовая модель и наибольшая сохранённая OOF accuracy среди выбранных моделей.',
     'Түсіндіруге ыңғайлы базалық модель; таңдалған модельдердің OOF accuracy көрсеткіші ең жоғары.'),
    ('hgb', 'HGB с регуляризацией', 'Регуляризациясы бар HGB', 'hgb_regularized',
     'position_model_metrics.json', 'position_model.joblib', 'hgb_regularized_70',
     'Нелинейные взаимодействия табличных признаков, ограниченная сложность и работа без TensorFlow.',
     'Кестелік белгілердің сызықтық емес байланыстарын үйренеді; күрделілігі шектелген, TensorFlow қажет емес.'),
    ('mlp', 'MLP', 'MLP', 'tuning/mlp', 'metrics.json', 'model.keras', 'tuned_mlp_70',
     'Сильный нейросетевой вариант для тех же136 чисел; сравнение без дополнительного журнала событий.',
     'Сол136 сандық белгіге арналған нейрондық желі; қосымша оқиғалар тізбегінсіз салыстыру.'),
]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def phases(frame, probability):
    pre = frame.bomb_planted.eq(0).to_numpy()
    five = (frame.ct_alive.eq(5) & frame.t_alive.eq(5)).to_numpy()
    return {name: evaluate(frame.loc[mask, 'ct_win'], probability[mask], round_weights(frame.loc[mask]))
            for name, mask in [('five_v_five_preplant', pre & five),
                              ('losses_preplant', pre & ~five), ('postplant', ~pre)]}


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    data = ROOT / 'data/position_dataset_70'
    states = pd.read_parquet(data / 'tactical/position_states.parquet')
    key_columns = ['demo_filename', 'demo_sha256', 'split', 'cohort', 'round', 'tick', 'ct_win']
    train = states[states.split.eq('train')].reset_index(drop=True)
    if len(states) != 29090 or len(train) != 22808 or states.demo_sha256.nunique() != 70:
        raise ValueError('Expected the frozen70-demo population')
    if states.duplicated(['demo_sha256', 'round', 'tick']).any():
        raise ValueError('Duplicate snapshot keys')
    inputs = {str((data / 'tactical/position_states.parquet').relative_to(ROOT)).replace('\\', '/'): sha(data / 'tactical/position_states.parquet')}
    models, joined = {}, {}
    for key, ru, kk, directory, metrics_name, model_name, replay_key, why_ru, why_kk in DEFINITIONS:
        folder = data / 'tactical' / directory
        report = read(folder / metrics_name)
        result = report['models']['С позициями']
        oof_expected = result['validation']
        model = {'label_ru': ru, 'label_kk': kk, 'replay_key': replay_key,
            'reason_ru': why_ru, 'reason_kk': why_kk, 'features': 136,
            'model_path': (folder / model_name).relative_to(ROOT).as_posix(),
            'metrics_path': (folder / metrics_name).relative_to(ROOT).as_posix(),
            'selected_candidate': report.get('selected_candidate'),
            'selected_parameters': report.get('selected_parameters', {}),
            'metrics': {}, 'phases': {}, 'artifacts': {}}
        names = [metrics_name, model_name, 'selection.json', 'validation_predictions.parquet',
                 'test_predictions.parquet', 'reused5_predictions.parquet']
        if key == 'mlp':
            names += ['state_scaler.npz', 'feature_schema.json']
        for name in names:
            p = folder / name
            rel = p.relative_to(ROOT).as_posix()
            inputs[rel] = model['artifacts'][rel] = sha(p)
        for cohort, split, name in [('oof', 'train', 'validation_predictions.parquet'),
                                    ('control9', 'test', 'test_predictions.parquet'),
                                    ('control5', 'holdout', 'reused5_predictions.parquet')]:
            frame = states[states.split.eq(split)].reset_index(drop=True)
            saved = pd.read_parquet(folder / name)
            pd.testing.assert_frame_equal(saved[key_columns], frame[key_columns], check_exact=True)
            probability = saved.ct_probability.to_numpy()
            metrics = evaluate(frame.ct_win, probability, round_weights(frame))
            expected = oof_expected if cohort == 'oof' else result if cohort == 'control9' else report['reused5_metrics']
            for metric in ['accuracy', 'brier', 'round_weighted_brier']:
                if not np.isclose(metrics[metric], expected[metric], atol=1e-12, rtol=0):
                    raise ValueError('Stored metrics differ: ' + key + '/' + cohort)
            model['metrics'][cohort] = metrics
            model['phases'][cohort] = phases(frame, probability)
            if cohort not in joined:
                joined[cohort] = frame[key_columns].copy()
            joined[cohort][key + '_ct_probability'] = probability
        models[key] = model
    counts = {str(split): {'demos': int(group.demo_sha256.nunique()),
        'rounds': len(group[['demo_sha256', 'round']].drop_duplicates()), 'states': len(group),
        'class_states': {str(k): int(v) for k, v in group.ct_win.value_counts().sort_index().items()}}
        for split, group in states.groupby('split', sort=False)}
    history = read(ROOT / 'experiment_history.json')
    manifest = {'schema_version': 1, 'release_date': '2026-12-07', 'title': 'CS2 Round Analyzer',
        'title_kk': 'CS2 раундтарын машиналық оқыту арқылы талдау',
        'authors': ['Койшыман Нурдаулет', 'Мукашев Аядиль'], 'group': 'ВТ-24-А',
        'presentation_minutes': '7–8', 'teacher': None, 'model_order': ['lr', 'hgb', 'mlp'],
        'default_model': 'lr', 'models': models, 'counts': counts,
        'dataset': {'demos': 70, 'rounds': 1613, 'states': len(states), 'player_rows': 290900,
            'events': 124512, 'map': 'Mirage', 'sample_interval_seconds': 5,
            'missing_requested_frames': 8, 'features': 136,
            'missing_feature_values': int(states[TACTICAL_FEATURES].isna().sum().sum()),
            'duplicate_state_keys': 0, 'class_states': {str(k): int(v) for k, v in states.ct_win.value_counts().sort_index().items()}},
        'evaluation': {'folds': 5, 'group': 'whole demo', 'seed': 42, 'threshold': .5,
            'all_original_states_kept': True, 'fresh_holdout': False,
            'selection': 'Saved train-only model selection; main product retains interpretable linear baseline, regularized tree model and compact neural model. Not the top3 by a single test metric.',
            'controls_used_repeatedly': True,
            'limitation_kk': '9 және5 бақылау матчы бұрын да қаралған; жаңа тәуелсіз тест емес. OOF параметрлерді таңдауға қолданылған.'},
        'history_runs': len(history['runs']), 'source_hashes': inputs,
        'practical_use_kk': 'Ойыншы, жаттықтырушы және талдаушы демоны қарап, ықтималдық қатты өзгерген эпизодтарды таңдай алады.',
        'limitations_kk': ['80% жалпы accuracy алынған жоқ.',
            'Болжам кепілдік емес; көрерменнің толық жағдайы қолданылады.',
            'Оқиға жанындағы ықтималдық өзгерісі себеп-салдарды дәлелдемейді.',
            'Mirage және кәсіби матчтар; басқа карталар мен әуесқойларға тасымал тексерілмеген.'],
        'contributions_kk': {'Койшыман Нурдаулет': 'Негізгі іске асыру: деректерді дайындау, модельдерді салыстыру және прототипті біріктіру.',
                            'Мукашев Аядиль': 'Қате болжамдарды талдау шаблоны; оның негізінде эпизодты түсіндіру.'},
        'sample': {'folder': 'data/sample_replay', 'match': 'Aurora — Spirit', 'round': 2},
        'repository_url': 'https://github.com/vaeeeeeeeerhqxh-code/cs2-round-analyzer'}
    for cohort, frame in joined.items():
        frame.to_parquet(OUT / (cohort + '_predictions.parquet'), index=False)
    encoded = json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False)
    (ROOT / 'defense_release.json').write_text(encoded, encoding='utf-8')
    (OUT / 'defense_release.json').write_text(encoded, encoding='utf-8')
    print({'models': {k: {c: v['accuracy'] for c, v in m['metrics'].items()} for k, m in models.items()},
           'history_runs': len(history['runs']), 'source_files': len(inputs)}, flush=True)
    return manifest


if __name__ == '__main__':
    build()
