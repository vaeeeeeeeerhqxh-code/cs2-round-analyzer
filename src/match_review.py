"""Deterministic, retrospective review of predicted replay frames.

Episode selection compares only observed frames before the recorded outcome.
It describes nearby events, not their causal contribution to the round result.
"""

from bisect import bisect_left
from html import escape
import base64
import math
from pathlib import Path


REVIEW_VERSION = 1
CAUTION = ("Эпизоды выбраны по изменению оценки модели между соседними кадрами. "
           "Несколько событий могут попасть в один интервал; это не доказательство "
           "ошибки игрока или причинного влияния отдельного события.")
PROBABILITY_NOTE = ("Проценты — оценки выбранной модели, а не гарантия исхода. "
                    "Эта запись используется для разбора; её просмотр не является независимой оценкой accuracy.")
END_EVENTS = {"defuse", "explode", "bomb_defused", "bomb_exploded", "round_end", "round_officially_ended"}


def _number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _probability(frame):
    value = _number(frame.get("ct_probability"))
    return value if value is not None and 0 <= value <= 1 else None


def _time(value):
    value = max(0.0, float(value))
    return f"{int(value) // 60}:{int(value) % 60:02d}"


def _winner(value):
    return {"counter-terrorist": "CT", "terrorist": "T", "CT": "CT", "T": "T"}.get(value)


def _bomb_state(frame, events):
    if any(bool(p.get("defusing")) and (_number(p.get("hp")) or 0) > 0 for p in frame.get("players", [])):
        return "Обезвреживание"
    if any(e.get("type") in {"finish_plant", "bomb_planted", "BOMB_PLANT"}
           and (_number(e.get("time")) or 0) <= frame["time"] for e in events):
        return "Установлена"
    if any(bool(p.get("bomb")) and (_number(p.get("hp")) or 0) > 0 for p in frame.get("players", [])):
        return "У игрока T"
    return "Не установлена / носитель не виден в кадре"


def _state(frame, events):
    players = frame.get("players", [])
    result = {"time": float(frame["time"]), "ct_probability": _probability(frame),
              "bomb": _bomb_state(frame, events), "players": []}
    for side, key in (("CT", "ct"), ("T", "t")):
        alive = [p for p in players if p.get("side") == side and (_number(p.get("hp")) or 0) > 0]
        result[key + "_alive"] = len(alive)
        result[key + "_hp"] = sum(max(0, _number(p.get("hp")) or 0) for p in alive)
    for p in players:
        x, y = _number(p.get("x")), _number(p.get("y"))
        if x is None or y is None or p.get("side") not in {"CT", "T"}:
            continue
        result["players"].append({"name": str(p.get("name", "Игрок")), "side": p["side"],
                                  "x": x, "y": y, "hp": max(0, _number(p.get("hp")) or 0)})
    return result


def _round_review(number, replay):
    outcome = _number(replay.get("outcome_time", replay.get("duration")))
    winner = _winner(replay.get("winner"))
    events = [e for e in replay.get("events", []) if _number(e.get("time")) is not None]
    frames = sorted((f for f in replay.get("frames", []) if _number(f.get("time")) is not None
                     and outcome is not None and 0 <= float(f["time"]) < outcome), key=lambda f: f["time"])
    # Do not bridge a missing/invalid prediction and describe that larger gap as a local event response.
    times = [float(f["time"]) for f in frames]
    initial = _probability(frames[0]) if frames else None
    candidates = {}
    for event in sorted(events, key=lambda e: (float(e["time"]), str(e.get("type")), str(e.get("text")))):
        at = float(event["time"])
        if outcome is None or not 0 <= at < outcome or event.get("type") in END_EVENTS:
            continue
        pos = bisect_left(times, at)
        if not 0 < pos < len(frames):
            continue
        before, after = frames[pos - 1], frames[pos]
        p0, p1 = _probability(before), _probability(after)
        gap = float(after["time"]) - float(before["time"])
        if p0 is None or p1 is None or not 0 < gap <= 2.1:
            continue
        key = (float(before["time"]), float(after["time"]))
        if key in candidates:
            continue
        delta = (p1 - p0) * 100
        # Changes below display precision are not presented as a meaningful highlight.
        if round(abs(delta), 1) == 0:
            continue
        nearby = []
        for other in sorted(events, key=lambda e: (float(e["time"]), str(e.get("type")), str(e.get("text")))):
            if key[0] < float(other["time"]) <= key[1] and other.get("type") not in END_EVENTS:
                label = str(other.get("text") or other.get("type") or "Событие")
                if label not in nearby:
                    nearby.append(label)
        candidates[key] = {"round": number, "time": key[1], "event_time": at,
                           "before_time": key[0], "after_time": key[1], "delta_pp": round(delta, 2),
                           "before": _state(before, events), "after": _state(after, events),
                           "events": nearby, "winner": winner, "outcome_time": outcome,
                           "direction": "CT" if delta > 0 else "T"}
    best = min(candidates.values(), key=lambda c: (-abs(c["delta_pp"]), c["time"]), default=None)
    favored = "CT" if initial is not None and initial >= .5 else "T" if initial is not None else None
    return {"round": number, "winner": winner, "reason": str(replay.get("reason", "")),
            "duration": outcome, "initial_time": times[0] if times else None,
            "initial_ct_probability": initial, "initial_favored": favored,
            "initial_correct": favored == winner if favored and winner else None,
            "active_frames": len(frames), "predicted_frames": sum(_probability(f) is not None for f in frames),
            "largest_episode": best, "candidate_windows": len(candidates)}


def build_match_review(index, replays, model_label, *, model_key="", max_episodes=5):
    """Return a JSON-safe review; input frames/events and their summaries are not changed.

    At most one episode per round, ordered by absolute probability change then
    round/time. Each bracket is at most 2.1 seconds and strictly pre-outcome.
    """
    max_episodes = max(1, min(5, int(max_episodes)))
    normalized = {int(number): replay for number, replay in replays.items()}
    expected = sorted({int(item["round"]) for item in index.get("rounds", [])} | set(normalized))
    rounds = [_round_review(number, normalized[number]) for number in sorted(normalized)]
    episodes = sorted((r["largest_episode"] for r in rounds if r["largest_episode"]),
                      key=lambda e: (-abs(e["delta_pp"]), e["round"], e["time"]))[:max_episodes]
    digest = index.get("source_sha256")
    if not digest:
        digests = {r.get("equipment_context", r.get("event_context", {})).get("source_sha256")
                   for r in replays.values()}
        digests.discard(None)
        digest = next(iter(digests)) if len(digests) == 1 else None
    return {"schema_version": REVIEW_VERSION, "source_demo": str(index.get("source_demo", "Локальная запись")),
            "source_sha256": digest, "map": str(index.get("map", "de_mirage")),
            "model_label": str(model_label), "model_key": str(model_key),
            "selection_rule": "До 5 крупнейших сдвигов рядом с событиями, не более одного эпизода на раунд",
            "caution": CAUTION, "probability_note": PROBABILITY_NOTE,
            "rounds": rounds, "episodes": episodes,
            "coverage": {"listed_rounds": len(expected), "available_rounds": len(rounds),
                         "predicted_rounds": sum(r["initial_ct_probability"] is not None for r in rounds),
                         "rounds_with_measured_events": sum(r["largest_episode"] is not None for r in rounds),
                         "missing_rounds": sorted(set(expected) - set(normalized))}}


def _e(value):
    return escape(str(value), quote=True)


def _percent(value):
    return f"{float(value) * 100:.1f}%" if value is not None else "Нет прогноза"


def _map_svg(state, radar_data=None):
    image = f'<image href="data:image/png;base64,{radar_data}" width="1024" height="1024"/>' if radar_data else ''
    dots = []
    for player in state["players"]:
        if player["hp"] <= 0:
            continue
        x, y = max(0, min(1024, player["x"])), max(0, min(1024, player["y"]))
        color = "#4cc7ff" if player["side"] == "CT" else "#ffc05b"
        dots.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="13" fill="{color}" stroke="#ffffff" stroke-width="3">'
                    f'<title>{_e(player["name"])}: {_e(player["side"])}, {player["hp"]:.0f} HP</title></circle>')
    return f'<svg class="map" viewBox="0 0 1024 1024" role="img" aria-label="Живые игроки в конце интервала">{image}{"".join(dots)}</svg>'


def export_match_review_html(review, *, radar_path=None):
    """Self-contained, escaped HTML report. No scripts or remote resources."""
    radar_data = None
    if radar_path and Path(radar_path).is_file():
        content = Path(radar_path).read_bytes()
        if content.startswith(b"\x89PNG\r\n\x1a\n"):
            radar_data = base64.b64encode(content).decode("ascii")
    cards = []
    for i, episode in enumerate(review["episodes"], 1):
        a, b = episode["before"], episode["after"]
        events = ''.join(f'<li>{_e(event)}</li>' for event in episode["events"])
        cards.append(f'''<article class="episode" id="episode-{i}">
<div><p class="eyebrow">ЭПИЗОД {i} / РАУНД {episode["round"]} / {_time(episode["time"])}</p>
<h2>Оценка CT: {_percent(a["ct_probability"])} → {_percent(b["ct_probability"])}</h2>
<p class="delta">{episode["delta_pp"]:+.1f} п.п. CT <span>за {episode["after_time"]-episode["before_time"]:.2f} с</span></p>
<ul>{events}</ul><dl><dt>Живые CT / T</dt><dd>{a["ct_alive"]} / {a["t_alive"]} → {b["ct_alive"]} / {b["t_alive"]}</dd>
<dt>HP живых CT / T</dt><dd>{a["ct_hp"]:.0f} / {a["t_hp"]:.0f} → {b["ct_hp"]:.0f} / {b["t_hp"]:.0f}</dd>
<dt>C4</dt><dd>{_e(a["bomb"])} → {_e(b["bomb"])}</dd>
<dt>Фактический победитель раунда</dt><dd>{_e(episode["winner"] or "Не записан")}</dd></dl>
<p class="muted">Интервал кадров: {episode["before_time"]:.2f}–{episode["after_time"]:.2f} с от начала раунда. Карта показывает живых игроков в конце интервала.</p></div>
{_map_svg(b,radar_data)}</article>''')
    rows = []
    for r in review["rounds"]:
        event = r["largest_episode"]
        event_text = f"{event['delta_pp']:+.1f} п.п. в {_time(event['time'])}" if event else "Нет измеренного эпизода"
        rows.append(f'<tr><td>{r["round"]}</td><td>{_percent(r["initial_ct_probability"])}</td>'
                    f'<td>{_e(r["winner"] or "—")}</td><td>{_time(r["duration"]) if r["duration"] is not None else "—"}</td>'
                    f'<td>{event_text}</td></tr>')
    count = review["coverage"]
    source_hash = _e(review.get("source_sha256") or "Не указан в подготовленной записи")
    warning = (f'<p class="warning">Не загружены раунды: {_e(", ".join(map(str,count["missing_rounds"])))}</p>'
               if count["missing_rounds"] else '')
    return f'''<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Разбор CS2 — {_e(review["source_demo"])}</title><style>
:root{{color-scheme:dark;--bg:#0c1420;--card:#132235;--line:#31445e;--text:#edf5ff;--muted:#abc0d5;--ct:#4cc7ff;--t:#ffc05b}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--text);font:16px/1.55 Arial,sans-serif}}main{{max-width:1120px;margin:auto;padding:42px 28px}}
h1{{font-size:36px;line-height:1.15;margin:10px 0 18px}}h2{{font-size:24px;line-height:1.25;margin:8px 0}}.eyebrow{{color:var(--ct);letter-spacing:.12em;font-size:12px;font-weight:bold}}
.muted,dt{{color:var(--muted)}}.intro{{max-width:900px}}.summary{{display:flex;gap:16px;flex-wrap:wrap;margin:28px 0}}.stat{{border:1px solid var(--line);padding:16px 24px;border-radius:12px;min-width:180px}}.stat strong{{font-size:32px;display:block;color:var(--ct)}}
.episode{{display:grid;grid-template-columns:1.35fr 1fr;gap:24px;padding:24px;background:var(--card);border:1px solid var(--line);border-radius:16px;margin:22px 0;break-inside:avoid}}.map{{width:100%;height:auto;align-self:center;background:#0a111c;border-radius:12px}}.delta{{color:var(--ct);font-size:22px;font-weight:bold}}.delta span{{color:var(--muted);font-size:14px;font-weight:normal}}dl{{display:grid;grid-template-columns:1fr 1fr;gap:10px}}dd{{margin:0}}ul{{padding-left:22px}}table{{width:100%;border-collapse:collapse;margin-top:20px}}th,td{{padding:12px;text-align:left;border-bottom:1px solid var(--line)}}th{{color:var(--muted)}}.table-wrap{{overflow:auto}}.warning{{color:var(--t)}}.note{{border-left:3px solid var(--t);padding:8px 18px;background:#ffc05b0b}}.source{{overflow-wrap:anywhere;font-size:13px}}a{{color:var(--ct)}}
@media(max-width:700px){{main{{padding:22px 16px}}h1{{font-size:28px}}.episode{{grid-template-columns:1fr;padding:18px}}dl{{grid-template-columns:1fr}}.map{{max-height:420px}}}}
@media print{{:root{{color-scheme:light;--bg:white;--card:white;--text:#172335;--muted:#4a5568;--line:#b5bfcd;--ct:#006b99;--t:#8d5400}}main{{padding:0}}.episode{{break-before:auto}}.map{{max-height:300px}}.note{{background:white}}}}
</style></head><body><main><p class="eyebrow">CS2 ROUND ANALYZER / РАЗБОР ЗАПИСИ</p>
<h1>{_e(review["source_demo"])}</h1><p class="intro">Карта: {_e(review["map"])}. Модель: <strong>{_e(review["model_label"])}</strong>.</p>
<div class="summary"><div class="stat"><strong>{count["available_rounds"]}</strong>раундов доступно</div><div class="stat"><strong>{count["predicted_rounds"]}</strong>со стартовым прогнозом</div><div class="stat"><strong>{len(review["episodes"])}</strong>эпизодов для просмотра</div></div>{warning}
<p>{_e(review["selection_rule"])}. Доступный фрагмент может содержать только часть матча.</p><p class="note">{_e(review["caution"])} {_e(review["probability_note"])}</p>
{''.join(cards) or '<p>В доступных кадрах нет измеренного изменения рядом с событием до исхода раунда.</p>'}
<h2>Все доступные раунды</h2><p class="muted">Старт — первый доступный кадр до исхода. CT/T обозначают стороны в каждом раунде; стороны команд могут меняться.</p>
<div class="table-wrap"><table><thead><tr><th>Раунд</th><th>Старт CT</th><th>Победитель</th><th>До исхода</th><th>Крупнейший сдвиг CT</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<p class="source muted">SHA-256 исходной записи: {source_hash}<br>Версия формата разбора: {REVIEW_VERSION}. Отчёт сохранён локально; исходная демка и полный журнал игроков сюда не включены.</p>
</main></body></html>'''
