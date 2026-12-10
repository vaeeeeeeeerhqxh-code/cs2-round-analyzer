"""Explain selected confident errors with observed Mirage snapshots, without fitting.

The six examples are deliberately selected errors, not a representative sample.
Future event rows appear only in a clearly separated retrospective explanation.
"""

import hashlib
import json
import math
import re
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data/position_dataset_70'
OUT = ROOT / 'reports/2026-12-06/hgb_diagnostics'
KEYS = ['demo_sha256', 'round', 'tick']
RADAR = ROOT / 'data/sample_replay/radar.png'
COLORS = {'CT': '#45c3ff', 'T': '#ffb752'}


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def title_for(filename):
    value = re.sub(r'^\d+__', '', filename)
    value = re.sub(r'-m\d+-mirage\.dem$', '', value)
    return value.replace('-vs-', ' — ').replace('-', ' ').title()


def select_cases(table):
    wrong = table[(table.ct_probability.ge(.5).astype(int) != table.ct_win)].copy()
    wrong['confidence'] = np.maximum(wrong.ct_probability, 1 - wrong.ct_probability)
    wrong = wrong.sort_values(['confidence', 'demo_filename', 'round', 'tick'], ascending=[False, True, True, True])
    chosen = []
    for pool in [wrong[wrong.ct_probability.ge(.5)], wrong[wrong.ct_probability.lt(.5)],
                 wrong[wrong.elapsed.le(20)], wrong, wrong, wrong]:
        pool = pool[~pool.demo_filename.isin([row.demo_filename for row in chosen])]
        if pool.empty:
            raise ValueError('Cannot satisfy the preregistered diverse-case rules')
        chosen.append(pool.iloc[0])
    assert len({row.demo_filename for row in chosen}) == 6
    assert all(row.confidence >= .9 for row in chosen)
    return chosen


def slot_roster(frame):
    """Match the event extractor: sorted SteamIDs, CT slots1..5 and T6..10."""
    roster, names = {}, {0: 'окружение'}
    for side, first in [('CT', 1), ('T', 6)]:
        side_rows = frame[frame.side.eq(side)].sort_values('steamid')
        if len(side_rows) != 5:
            raise ValueError('Expected full ten-player snapshot for event roster')
        for i, row in enumerate(side_rows.itertuples()):
            slot = first + i
            roster[str(row.steamid)] = slot
            names[slot] = row.name
    return roster, names


def c4_state(state):
    if state.c4_conflict:
        return {'status': 'conflict', 'label': 'C4: конфликт наблюдений', 'position_known': False}
    if state.c4_planted:
        return {'status': 'planted', 'label': f'C4 установлена {state.c4_seconds_since_plant:.1f} с назад',
                'position_known': bool(state.c4_plant_position_known),
                'x': float(state.c4_plant_x * 1024), 'y': float(state.c4_plant_y * 1024),
                'age_seconds': float(state.c4_seconds_since_plant)}
    if state.c4_carried:
        return {'status': 'carried', 'label': 'C4 у живого игрока T', 'position_known': True,
                'x': float(state.c4_carrier_x * 1024), 'y': float(state.c4_carrier_y * 1024)}
    if state.c4_dropped_observed:
        return {'status': 'last_drop', 'label': f'C4: последнее наблюдение сброса {state.c4_seconds_since_drop:.1f} с назад',
                'position_known': bool(state.c4_drop_position_known),
                'x': float(state.c4_drop_last_x * 1024), 'y': float(state.c4_drop_last_y * 1024),
                'age_seconds': float(state.c4_seconds_since_drop), 'position_is_current': False}
    return {'status': 'unknown', 'label': 'C4: положение неизвестно', 'position_known': False}


def future_events(events, row, names):
    later = events[(events.tick > row.tick) & events.event_type.isin(['KILL', 'BOMB_PLANT'])]
    result = []
    for e in later.sort_values(['tick', 'event_type'], kind='stable').itertuples():
        actor, target = names[int(e.actor_slot)], names[int(e.target_slot)]
        text = f'{actor} → {target} ({e.weapon})' if e.event_type == 'KILL' else f'{actor}: установка C4'
        result.append({'elapsed': float(e.elapsed), 'event_type': e.event_type,
                       'actor': actor, 'target': target, 'weapon': e.weapon,
                       'tick': int(e.tick), 'text': text})
    return result


def make_case(number, row, state, player_frame, round_players, events, probability, tick_rate):
    roster, names = slot_roster(player_frame)
    living = player_frame[player_frame.hp.gt(0)].copy()
    players = []
    for p in living.sort_values(['side', 'steamid']).to_dict('records'):
        slot = roster[str(p['steamid'])]
        label = f"{p['side']}{slot if slot <= 5 else slot - 5}"
        entries = {name: p[name] for name in ['name', 'side', 'x', 'y', 'world_z', 'hp', 'armor',
                    'primary_weapon', 'secondary_weapon', 'defuse_kit', 'helmet', 'inventory',
                    'fire_grenades', 'smoke_grenades', 'he_grenades', 'flashbangs']}
        entries.update(steamid=str(p['steamid']), slot=slot, label=label, past=[])
        for lag in (10, 5):
            eligible = round_players[round_players.tick.le(row.tick - lag * tick_rate)]
            if eligible.empty:
                continue
            past_tick = int(eligible.tick.max())
            if row.tick - lag * tick_rate - past_tick > 5 * tick_rate:
                continue
            previous = eligible[eligible.tick.eq(past_tick) & eligible.steamid.astype(str).eq(str(p['steamid']))
                                & eligible.hp.gt(0) & eligible.side.eq(p['side'])]
            if len(previous) == 1:
                old = previous.iloc[0]
                entries['past'].append({'tick': past_tick, 'seconds_ago': (row.tick - past_tick) / tick_rate,
                                        'x': float(old.x), 'y': float(old.y)})
        players.append(entries)
    pred_side, actual = ('CT' if row.ct_probability >= .5 else 'T'), ('CT' if row.ct_win else 'T')
    c4 = c4_state(state)
    later = future_events(events, row, names)
    first_kills = events[events.event_type.eq('KILL')]
    first_combat = events[events.event_type.isin(['KILL', 'DAMAGE'])]
    known = events[events.tick.le(row.tick)]
    facts = [f'На момент прогноза: CT {int(state.ct_alive)} против T {int(state.t_alive)}; '
             f'суммарное HP {int(state.ct_hp)} против {int(state.t_hp)}.',
             c4['label'] + '.',
             f'До прогноза уже наблюдалось {int(known.event_type.eq("KILL").sum())} убийств. '
             'Ожидание первого убийства этот кадр не исключает.' if not first_kills.empty and first_kills.tick.min() <= row.tick
             else 'До прогноза убийств ещё нет.',
             'Все три версии HGB ошибаются на этом же кадре: '
             + ', '.join(f'{count} признаков — P(CT) {probability[key]:.1%}'
                         for key, count in [('baseline', 136), ('interactions', 180), ('motion', 224)]) + '.']
    hypotheses = []
    filename = str(row.demo_filename)
    if filename == 'spirit-vs-furia-m3-mirage.dem':
        ct = [p for p in players if p['side'] == 'CT']
        dist = math.hypot(ct[0]['x'] - ct[1]['x'], ct[0]['y'] - ct[1]['y'])
        facts.append(f'Два CT разделены на радаре расстоянием {dist:.1f} пикселя; у обоих есть комплект разминирования.')
        hypotheses.append('Численное преимущество 2v1 не означает одновременный бой двух CT: проверить локальные пары и геометрию доступных маршрутов. Само расстояние не доказывает причину поражения.')
    elif 'vitality-vs-natus-vincere' in filename:
        facts.append('Оба оставшихся CT имеют комплект разминирования; T уже установили бомбу. Журнал затем фиксирует три убийства со стороны CT и одно со стороны T.')
        hypotheses.append('Проверить раздельные ошибки после установки C4: время до возможного разминирования, доступный маршрут и локальные столкновения. Это кандидаты на проверку, а не доказанная причина ошибки.')
    elif 'falcons-vs-furia' in filename:
        facts.append('После этого кадра один T, kyousuke, делает три убийства между 22,80 и 31,94 секунды.')
        hypotheses.append('Будущая серия выигранных дуэлей меняет исход несмотря на преимущество CT 4v2. Стоит проверить ошибки в локальных столкновениях и калибровку уверенности; общее число игроков не гарантирует победу.')
    elif 'the-mongolz-vs-aurora' in filename:
        ct = [p for p in players if p['side'] == 'CT']
        dist = math.hypot(ct[0]['x'] - ct[1]['x'], ct[0]['y'] - ct[1]['y'])
        height = abs(ct[0]['world_z'] - ct[1]['world_z'])
        facts.append(f'Два CT близки на 2D-радаре ({dist:.1f} пикселя), но их высоты отличаются на {height:.1f} игровых единиц. Высота не входит в 136/180/224 признака.')
        hypotheses.append('Проверить признак уровня/высоты и расстояния по доступным маршрутам. Совпадение 2D-позиций может скрывать разную геометрию; этот пример не доказывает, что именно высота решила раунд.')
    elif 'eyeballers-vs-faze' in filename:
        facts.append('После прогноза CT теряют четырёх игроков за 8,64 секунды; последняя из этих четырёх смертей — на 103,64 с. У живых CT на кадре нет комплектов разминирования.')
        hypotheses.append('Проверить локальное численное соотношение и возможность размена по карте: суммарные 5v3 и HP не описывают отдельные столкновения. Видимость и направления взгляда сейчас не моделируются.')
    elif 'spirit-vs-falcons' in filename:
        facts.append('У трёх CT есть комплекты разминирования; C4 установлена 14,25 секунды назад. Затем kyousuke убивает двух CT на 98,11 и 102,23 с.')
        hypotheses.append('Проверить пространственные условия разминирования и индивидуальных дуэлей после установки. Суммарные HP, оружие и комплекты уже присутствуют в признаках, но исход серии дуэлей не определяется ими полностью.')
    return {'case_id': f'case_{number:02d}', 'title': f'{title_for(filename)} · раунд {int(row["round"])} · {row.elapsed:g} с',
            'demo_filename': filename, 'demo_sha256': row.demo_sha256, 'split': row.split,
            'round': int(row['round']), 'tick': int(row.tick), 'elapsed': float(row.elapsed),
            'predicted_side': pred_side, 'actual_winner': actual,
            'ct_probability': float(row.ct_probability), 'predicted_confidence': float(row.confidence),
            'probabilities': probability, 'map_file': f'reports/2026-12-06/hgb_diagnostics/maps/case_{number:02d}.png',
            'observed_facts': facts, 'hypotheses': hypotheses,
            'limitations': ['Это специально выбранная уверенная ошибка, а не случайный пример и не оценка частоты ошибок.',
                'Карта двухмерная; видимость, стены, направления взгляда и реальная доступность размена не вычислялись.',
                'Последующие события показаны только для разбора; они не были входом модели. Терминальные события в журнал не включены.'],
            'players': players, 'c4': c4, 'after_prediction_events': later,
            'first_kill_elapsed': None if first_kills.empty else float(first_kills.elapsed.min()),
            'first_combat_elapsed': None if first_combat.empty else float(first_combat.elapsed.min()),
            'after_first_kill': bool(not first_kills.empty and first_kills.tick.min() <= row.tick),
            'state_summary': {name: float(state[name]) for name in ['ct_alive', 't_alive', 'ct_hp', 't_hp',
                'ct_equipment', 't_equipment', 'ct_defuse_kits', 'ct_awps', 't_awps', 'c4_seconds_since_plant']}}


def render_case(case):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
    fig = plt.figure(figsize=(15.5, 10.0), facecolor='#101722')
    grid = fig.add_gridspec(1, 2, width_ratios=[1.22, 1], left=.025, right=.985, top=.86, bottom=.13, wspace=.055)
    ax = fig.add_subplot(grid[0, 0])
    info = fig.add_subplot(grid[0, 1])
    info.axis('off')
    img = Image.open(RADAR)
    if img.size != (1024, 1024):
        raise ValueError('Expected 1024-pixel Mirage radar matching player coordinates')
    ax.imshow(img, extent=(0, 1024, 1024, 0), origin='upper')
    ax.set(xlim=(0, 1024), ylim=(1024, 0), xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_color('#36475d')
    placed = []
    for p in case['players']:
        color = COLORS[p['side']]
        path = p['past'] + [{'x': p['x'], 'y': p['y']}]
        if len(path) > 1:
            ax.plot([q['x'] for q in path], [q['y'] for q in path], color=color, linewidth=1.7, alpha=.72, linestyle='--')
            ax.scatter([q['x'] for q in p['past']], [q['y'] for q in p['past']], s=27, facecolors='none', edgecolors=color, alpha=.75)
            before = path[-2]
            ax.annotate('', xy=(p['x'], p['y']), xytext=(before['x'], before['y']),
                        arrowprops={'arrowstyle': '->', 'color': color, 'alpha': .8, 'lw': 1.6})
        ax.scatter(p['x'], p['y'], s=160, c=color, edgecolors='white', linewidths=.8, zorder=5)
        candidates = [(18, -18), (18, 20), (-48, -18), (-48, 20), (18, -40), (-48, 42)]
        dx, dy = next(((dx, dy) for dx, dy in candidates if all(math.hypot(p['x'] + dx - x, p['y'] + dy - y) > 40 for x, y in placed)), candidates[-1])
        labelxy = (p['x'] + dx, p['y'] + dy)
        placed.append(labelxy)
        ax.annotate(p['label'], xy=(p['x'], p['y']), xytext=labelxy, fontsize=9, color='white', weight='bold',
                    bbox={'boxstyle': 'round,pad=.22', 'facecolor': '#152033', 'alpha': .9, 'edgecolor': color},
                    arrowprops={'arrowstyle': '-', 'color': 'white', 'alpha': .65}, zorder=7)
    c4 = case['c4']
    if c4.get('position_known'):
        ax.scatter(c4['x'], c4['y'], marker='*', s=250, c='#ffe854', edgecolors='black', zorder=8)
        ax.annotate('C4' + (' ?' if c4['status'] == 'last_drop' else ''), (c4['x'], c4['y']),
                    xytext=(10, 18), textcoords='offset points', color='#ffe854', fontsize=10, weight='bold',
                    bbox={'facecolor': '#101722', 'edgecolor': 'none', 'alpha': .9})
    ax.set_title('Снимок в момент прогноза · только живые игроки', color='#dbe7f6', fontsize=11, pad=12)
    ax.text(.0, -.035, 'Синий — CT · оранжевый — T · пунктир — прошлые 10/5 с\nПунктир соединяет наблюдения, это не полный путь.',
            transform=ax.transAxes, fontsize=9, color='#aebed3', va='top')
    info.text(0, 1, 'Что известно на выбранном кадре', color='white', fontsize=13, weight='bold')
    s = case['state_summary']
    info.text(0, .95, f"CT {int(s['ct_alive'])} vs T {int(s['t_alive'])}  |  HP {int(s['ct_hp'])} : {int(s['t_hp'])}", color='#dbe7f6', fontsize=12)
    info.text(0, .91, '\n'.join(textwrap.wrap(c4['label'], 67)), color='#ffe854', fontsize=10, va='top')
    table_rows = [[p['label'], p['name'], str(int(p['hp'])), str(int(p['armor'])),
                   p['primary_weapon'] or p['secondary_weapon'] or '—', 'да' if p['defuse_kit'] else '—'] for p in case['players']]
    table_h = .043 * (len(table_rows) + 1)
    tbl = info.table(cellText=table_rows, colLabels=['ID', 'Игрок', 'HP', 'Броня', 'Оружие', 'Kit'],
                     colWidths=[.12, .22, .08, .12, .35, .08], cellLoc='left', bbox=[0, .85-table_h, 1, table_h])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor('#2b3c53')
        cell.set_facecolor('#22324a' if r == 0 else '#172335')
        cell.get_text().set_color('#eaf0f7' if r == 0 or c != 0 else COLORS[case['players'][r-1]['side']])
    y = .85-table_h-.05
    info.text(0, y, 'ПОСЛЕ прогноза — только разбор ошибки', color='#ffb5ad', fontsize=11, weight='bold', va='top')
    y -= .045
    later = case['after_prediction_events'][:6]
    for event in later:
        lines = textwrap.wrap(f"{event['elapsed']:.2f} с  {event['text']}", 68)
        info.text(0, y, '\n'.join(lines), color='#c8d4e5', fontsize=9, va='top')
        y -= .032 * len(lines) + .009
    if len(case['after_prediction_events']) > len(later):
        info.text(0, y, 'Полный журнал выбранных событий — в JSON/интерфейсе.', color='#91a3bb', fontsize=9, va='top')
        y -= .04
    info.text(0, y-.025, 'Эти события не подавались модели при данном прогнозе.', color='#ffb5ad', fontsize=9, va='top')
    fig.suptitle(case['title'], color='white', fontsize=19, weight='bold', y=.965)
    fig.text(.5, .911, f"Прогноз HGB136: победа {case['predicted_side']} — {case['predicted_confidence']:.2%}   |   Факт: победа {case['actual_winner']}",
             color='#ffb5ad', ha='center', fontsize=15)
    fig.text(.5, .025, 'Специально выбранный уверенный промах. По одному примеру нельзя установить причину или частоту ошибок.\n'
             '2D-радар не показывает видимость, направление взгляда и все ограничения маршрутов.', ha='center', color='#aebed3', fontsize=10)
    destination = ROOT / case['map_file']
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    if (OUT / 'error_cases.json').exists():
        raise ValueError('Completed error diagnosis exists; preserve it')
    source_paths = [DATA / 'tactical/position_states.parquet', DATA / 'equipment/player_equipment.parquet',
                    DATA / 'events/events.parquet', DATA / 'position_demos.json', RADAR]
    predictions = {}
    for variant, folder in [('baseline', DATA / 'tactical/hgb'),
                             ('interactions', DATA / 'interactions/hgb_ablation/interactions'),
                             ('motion', DATA / 'interactions/hgb_ablation/motion')]:
        paths = [folder / 'test_predictions.parquet', folder / 'reused5_predictions.parquet']
        source_paths.extend(paths)
        predictions[variant] = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
    hashes = {path.relative_to(ROOT).as_posix(): digest(path) for path in source_paths}
    states = pd.read_parquet(source_paths[0])
    players = pd.read_parquet(source_paths[1])
    events = pd.read_parquet(source_paths[2])
    state_keys = states[states.split.isin(['test', 'holdout'])][KEYS + ['ct_win']]
    for variant, table in predictions.items():
        aligned = table[KEYS + ['ct_win']].merge(state_keys, on=KEYS, suffixes=('_p', '_s'), validate='1:1')
        if len(aligned) != len(table) or not aligned.ct_win_p.eq(aligned.ct_win_s).all():
            raise ValueError('Prediction metadata/labels differ from source states')
    joined = predictions['baseline'].merge(states[KEYS + ['elapsed']], on=KEYS, validate='1:1')
    selection = select_cases(joined)
    rates = {item['sha256']: float(item['tick_rate']) for item in read_json(DATA / 'position_demos.json')}
    cases = []
    for number, row in enumerate(selection, 1):
        state = states[(states.demo_sha256 == row.demo_sha256) & states['round'].eq(row['round']) & states.tick.eq(row.tick)].iloc[0]
        rp = players[(players.demo_sha256 == row.demo_sha256) & players['round'].eq(row['round'])]
        current = rp[rp.tick.eq(row.tick)]
        revents = events[(events.demo_sha256 == row.demo_sha256) & events['round'].eq(row['round'])]
        probability = {variant: float(table[(table.demo_sha256 == row.demo_sha256) & table['round'].eq(row['round'])
                                           & table.tick.eq(row.tick)].ct_probability.iloc[0]) for variant, table in predictions.items()}
        case = make_case(number, row, state, current, rp, revents, probability, rates[row.demo_sha256])
        assert all(past['tick'] <= row.tick - 5 * rates[row.demo_sha256] for p in case['players'] for past in p['past'])
        assert all(e['tick'] > row.tick for e in case['after_prediction_events'])
        assert all(int(probability[v] >= .5) != int(row.ct_win) for v in probability)
        render_case(case)
        case['map_sha256'] = digest(ROOT / case['map_file'])
        cases.append(case)
    if hashes != {path.relative_to(ROOT).as_posix(): digest(path) for path in source_paths}:
        raise ValueError('A source artifact changed during read-only diagnosis')
    result = {'schema_version': 1, 'experiment': 'confident_hgb_error_maps',
              'selection_policy': 'Among wrong HGB136 predictions on reused9+5: highest-confidence CT error, highest-confidence T error, highest-confidence error at elapsed<=20s, then next highest-confidence errors until6; at most1perdemo. Ties:filename,round,tick.',
              'selection_warning': 'Deliberately selected errors, not a representative sample; no causal proof or statistical calibration estimate from these six cases.',
              'source_hashes': hashes, 'code_sha256': digest(Path(__file__)),
              'radar_coordinates': '1024x1024 image; x=(world_x-pos_x)/scale, y=(pos_y-world_y)/scale; same pinned Mirage asset2000950 as extract_replay.py',
              'map_asset_version': 2000950, 'fit_performed': False, 'models_changed': False,
              'all_six_after_first_kill': all(case['after_first_kill'] for case in cases),
              'all_six_wrong_in_all_three_models': True, 'cases': cases}
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / 'error_cases.json', result)
    pd.DataFrame([{key: case[key] for key in ['case_id', 'demo_filename', 'split', 'round', 'tick', 'elapsed',
                  'ct_probability', 'predicted_side', 'actual_winner', 'predicted_confidence', 'after_first_kill', 'map_file']}
                  for case in cases]).to_csv(OUT / 'error_cases.csv', index=False, encoding='utf-8-sig')
    print(json.dumps({'cases': len(cases), 'all_after_first_kill': result['all_six_after_first_kill'],
                     'all_wrong_in_all_three_models': True, 'source_files_unchanged': len(hashes)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
