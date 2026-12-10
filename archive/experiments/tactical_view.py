"""Saved tactical experiments and an optional causal C4 replay overlay."""

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from equipment_replay import EQUIPMENT_GRU, EQUIPMENT_MLP, equipment_folder
from equipment_view import _same_test, read_equipment_report
from state_mlp_view import read_state_mlp_report


def tactical_folder(root, tuned=False):
    path = Path(root) / "data/position_dataset_70/tactical"
    return path / "tuning" if tuned else path


def read_tactical_report(root, kind, tuned=False):
    name = ("event_gru/metrics.json" if kind == EQUIPMENT_GRU else
            "mlp/metrics.json" if kind == EQUIPMENT_MLP else "classic/position_model_metrics.json")
    path = tactical_folder(root, tuned) / name
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _table(rows, stage_column):
    frame = pd.DataFrame(rows)
    st.dataframe(frame, hide_index=True, width="stretch", column_config={
        "Accuracy, %": st.column_config.NumberColumn(format="%.2f"),
        "Brier ↓": st.column_config.NumberColumn(format="%.5f"),
        "Accuracy по раундам, %": st.column_config.NumberColumn(format="%.2f"),
        "Brier по раундам ↓": st.column_config.NumberColumn(format="%.5f"),
        "Log loss ↓": st.column_config.NumberColumn(format="%.5f"),
    })
    deltas = []
    for family in ("LR", "GRU", "MLP"):
        pair = frame.loc[frame["Семейство"].eq(family)].set_index(stage_column)
        if not {"Позиции + экипировка", "Зоны + C4"}.issubset(pair.index):
            continue
        before, after = pair.loc["Позиции + экипировка"], pair.loc["Зоны + C4"]
        deltas.append({"Тактика · семейство": family,
                       "Δ Accuracy, п.п.": after["Accuracy, %"] - before["Accuracy, %"],
                       "Δ Brier": after["Brier ↓"] - before["Brier ↓"],
                       "Δ Brier по раундам": after["Brier по раундам ↓"] - before["Brier по раундам ↓"]})
    if deltas:
        st.dataframe(pd.DataFrame(deltas), hide_index=True, width="stretch", column_config={
            "Δ Accuracy, п.п.": st.column_config.NumberColumn(format="%+.2f"),
            "Δ Brier": st.column_config.NumberColumn(format="%+.5f"),
            "Δ Brier по раундам": st.column_config.NumberColumn(format="%+.5f"),
        })
    return frame


def _row(stage, family, score, column):
    return {column: stage, "Семейство": family, "Алгоритм": score["algorithm"],
            "Accuracy, %": 100 * score["accuracy"], "Brier ↓": score["brier"],
            "Accuracy по раундам, %": 100 * score["round_weighted_accuracy"],
            "Brier по раундам ↓": score["round_weighted_brier"], "Log loss ↓": score.get("log_loss")}


def render_tactical_comparison(root):
    new = [read_tactical_report(root, kind) for kind in ("equipment_position", EQUIPMENT_GRU, EQUIPMENT_MLP)]
    if not any(new):
        return
    st.subheader("Зоны Mirage и C4: дополнительный набор признаков")
    if not all(new):
        st.info("Сравнение появится после готовности LR, GRU и MLP с тактическими признаками.")
        return
    old = [read_equipment_report(root, stage=70), read_equipment_report(root, neural=True, stage=70),
           read_state_mlp_report(root, stage=70)]
    paths = [equipment_folder(root, 70) / "position_states.parquet", tactical_folder(root) / "position_states.parquet"]
    if not all(old) or not all(path.is_file() for path in paths):
        st.info("Таблицы для сравнения тактических признаков ещё готовятся.")
        return
    same, states, demos = _same_test(str(paths[0]), str(paths[1]),
                                     paths[0].stat().st_mtime_ns, paths[1].stat().st_mtime_ns)
    if not same:
        st.warning("Тестовые состояния различаются; сравнение тактических признаков недоступно.")
        return
    st.markdown(f"**Прежний мониторинг: {demos} матчей, {states:,} состояний**")
    variants = [("LR", "С позициями"), ("GRU", "События + позиции"), ("MLP", "С позициями")]
    rows = []
    for label, reports in (("Позиции + экипировка", old), ("Зоны + C4", new)):
        for (family, variant), report in zip(variants, reports):
            if report.get("test_states") != states or report.get("test_demos") != demos:
                st.warning("Метрики относятся к разным тестовым состояниям.")
                return
            rows.append(_row(label, family, report["models"][variant], "Тактика · мониторинг 9"))
    frame = _table(rows, "Тактика · мониторинг 9")
    left, right = st.columns(2)
    for panel, metric, title in ((left, "Accuracy, %", "Верные исходы: больше — лучше"),
                                (right, "Brier ↓", "Ошибка вероятностей: меньше — лучше")):
        scale = alt.Scale(domain=[0, 100]) if metric == "Accuracy, %" else alt.Scale(zero=True)
        chart = alt.Chart(frame).mark_bar().encode(
            x=alt.X("Семейство:N", sort=["LR", "GRU", "MLP"], title=None),
            xOffset=alt.XOffset("Тактика · мониторинг 9:N", sort=["Позиции + экипировка", "Зоны + C4"]),
            y=alt.Y(f"{metric}:Q", scale=scale),
            color=alt.Color("Тактика · мониторинг 9:N", title=None,
                            scale=alt.Scale(domain=["Позиции + экипировка", "Зоны + C4"], range=["#8395ab", "#ad8bfa"])),
            tooltip=["Семейство", "Тактика · мониторинг 9", alt.Tooltip("Accuracy, %:Q", format=".2f"),
                     alt.Tooltip("Brier ↓:Q", format=".5f")],
        ).properties(height=280, title=title)
        with panel:
            st.altair_chart(chart, width="stretch")
    st.caption("Те же 70 демо и те же контрольные ticks/исходы. К прежним 74 признакам добавлены "
               "ручные 2D-зоны и причинно доступное состояние C4. Параметры выбирались на обучающих матчах. "
               "Эти 9 матчей уже использовались при развитии проекта.")
    _render_reused_five(root)
    with st.expander("Что означают зоны и положение C4"):
        st.write("Зоны — широкие области на радаре Mirage: плент A/B, мид, коннектор, окно, шорт и другие. "
                 "Это приближённая ручная 2D-разметка: она не различает этажи, стены и видимость.")
        st.write("Носитель C4 подтверждается инвентарём текущего кадра. Позиция сброшенной бомбы — "
                 "последнее уже наблюдавшееся место события, а не гарантированная текущая координата. "
                 "Подбор и установка отменяют прежнюю отметку сброса. Будущие события не используются.")
        st.caption("Brier по раундам даёт каждому раунду одинаковый суммарный вес. "
                   "В дельтах отрицательный Brier означает улучшение; рост accuracy означает улучшение.")
        image = tactical_folder(root) / "zones_overlay.png"
        if image.is_file():
            st.image(str(image), caption="Ручные приблизительные зоны, без различения высоты")


def _render_reused_five(root):
    path = tactical_folder(root) / "monitoring_evaluation.json"
    if not path.is_file():
        return
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        st.info("Отчёт повторного мониторинга пока недоступен.")
        return
    expected = {f"{experiment}/{family}" for experiment in ("equipment", "tactical") for family in ("classic", "gru", "mlp")}
    if (set(report.get("models", {})) != expected or report.get("previously_evaluated") is not True
            or report.get("fresh_holdout") is not False):
        st.warning("Отчёт не подтверждает состав повторно используемого мониторинга.")
        return
    st.markdown(f"**Повторно используемый мониторинг: {report['monitoring_demos']} матчей, "
                f"{report['monitoring_rounds']} раундов, {report['monitoring_states']:,} состояний**")
    st.caption("Эти 5 матчей уже оценивались на предыдущем этапе. Они больше не являются свежим holdout. "
               "Здесь отдельно сравниваются прежние и тактические модели; результат не объединяется с тестом на 9 матчах. "
               "Страница читает сохранённые метрики и не запускает прогнозы на этих матчах.")
    rows = []
    for experiment, label in (("equipment", "Позиции + экипировка"), ("tactical", "Зоны + C4")):
        for family, name in (("classic", "LR"), ("gru", "GRU"), ("mlp", "MLP")):
            rows.append(_row(label, name, report["models"][f"{experiment}/{family}"], "Тактика · повторный мониторинг 5"))
    _table(rows, "Тактика · повторный мониторинг 5")


def add_tactical_overlay(html):
    """Extend only the tactical HTML payload; the original replay file stays intact."""
    style = """
    .tacticalZones{position:absolute;pointer-events:none;z-index:1}.tacticalZones polygon{fill:#bd9dff;fill-opacity:.055;stroke:#d4c0ff;stroke-width:1.5;stroke-opacity:.55}.tacticalZones text{fill:#e0d2ff;font:11px Arial;paint-order:stroke;stroke:#111827;stroke-width:3px}
    .tacticalC4{position:absolute;transform:translate(-50%,-50%);border:2px solid #ffd263;background:#171826;color:#ffd263;border-radius:5px;padding:3px 5px;font:800 10px Arial;white-space:nowrap;z-index:5}.tacticalC4.observation{border-style:dashed;opacity:.8}.tacticalLegend{position:absolute;left:12px;top:10px;z-index:4;max-width:85%;padding:6px 8px;background:#111827e8;border:1px solid #635780;border-radius:5px;color:#dfd0ff;font:10px Arial}
    """
    html = html.replace("</style>", style + "</style>", 1)
    html = html.replace('<div class="stage" id="stage">',
                        '<svg id="tacticalZones" class="tacticalZones" viewBox="0 0 1024 1024"></svg><div id="tacticalLegend" class="tacticalLegend"></div><div class="stage" id="stage">', 1)
    html = html.replace("if(p.bomb&&!planted)", "if(p.bomb&&!planted&&!replay.tactical_context)", 1)
    drawing = """
  if(replay.tactical_context&&f.tactical){
    const overlay=$('tacticalZones');overlay.style.left=xpad+'px';overlay.style.top=ypad+'px';overlay.style.width=mapSize+'px';overlay.style.height=mapSize+'px';
    if(!overlay.childNodes.length){for(const zone of replay.tactical_zones.zones){const pg=document.createElementNS('http://www.w3.org/2000/svg','polygon');pg.setAttribute('points',zone.polygon.map(p=>p.join(',')).join(' '));const tt=document.createElementNS('http://www.w3.org/2000/svg','title');tt.textContent=zone.label;pg.appendChild(tt);overlay.appendChild(pg);const tx=document.createElementNS('http://www.w3.org/2000/svg','text');tx.setAttribute('x',zone.polygon.reduce((s,p)=>s+p[0],0)/zone.polygon.length);tx.setAttribute('y',zone.polygon.reduce((s,p)=>s+p[1],0)/zone.polygon.length);tx.setAttribute('text-anchor','middle');tx.textContent=zone.name;overlay.appendChild(tx)}}
    const c4=f.tactical.c4;let point=null,label='C4: неизвестно',approx=false;
    if(c4.conflict){label='C4: противоречивые наблюдения'}else if(c4.plant){label=c4.plant.position_known?'C4: наблюдавшаяся установка':'C4: установлена · координаты неизвестны';if(c4.plant.position_known)point=c4.plant}else if(c4.carrier_id&&Number.isFinite(c4.carrier_x)&&Number.isFinite(c4.carrier_y)){point={x:c4.carrier_x,y:c4.carrier_y};label='C4: носитель подтверждён инвентарём'}else if(c4.drop_observation){approx=true;label='C4: последний наблюдавшийся сброс ('+Math.round(c4.drop_observation.age_seconds)+' с назад)'+(c4.drop_observation.position_known?'':' · координаты неизвестны');if(c4.drop_observation.position_known)point=c4.drop_observation}
    $('tacticalLegend').textContent='ПРИБЛИЗИТЕЛЬНЫЕ 2D-ЗОНЫ · '+(ended?'раунд завершён':label);if(!ended)$('bombState').textContent=label;
    if(point&&!ended){const pin=document.createElement('div');pin.className='tacticalC4'+(approx?' observation':'');pin.style.left=(xpad+point.x/1024*mapSize)+'px';pin.style.top=(ypad+point.y/1024*mapSize)+'px';pin.textContent=approx?'C4 · ПОСЛЕДНИЙ СБРОС':'C4';pin.title=label+(approx?' · приближённое прошлое наблюдение, не текущая позиция':'');stage.appendChild(pin)}
  }
    """
    return html.replace("  $('winner').textContent=", drawing + "  $('winner').textContent=", 1)
