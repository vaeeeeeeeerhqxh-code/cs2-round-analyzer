"""Coach-facing match review; returns a replay jump without owning app state."""

import re

import pandas as pd
import streamlit as st

from match_review import export_match_review_html


def _clock(value):
    return f"{int(value) // 60}:{int(value) % 60:02d}"


def render_match_review(review, *, key_prefix="match_review", radar_path=None):
    """Render summary and download; return {round, time} only when a jump is clicked."""
    st.subheader("Эпизоды для разбора")
    coverage = review["coverage"]
    cols = st.columns(3)
    cols[0].metric("Доступно раундов", coverage["available_rounds"])
    cols[1].metric("Со стартовым прогнозом", coverage["predicted_rounds"])
    cols[2].metric("Эпизодов для просмотра", len(review["episodes"]))
    st.caption("До пяти крупнейших изменений оценки рядом с событиями — по одному из разных раундов. "
               "CT и T — стороны в выбранном раунде; после смены сторон команды меняются местами.")
    if coverage["available_rounds"] == 1:
        st.info("В этой подготовленной записи один раунд. Для разбора всего матча загрузите полную демку.")
    if coverage["missing_rounds"]:
        st.warning("Не загружены раунды: " + ", ".join(map(str, coverage["missing_rounds"])))
    jump = None
    for order, item in enumerate(review["episodes"], 1):
        before, after = item["before"], item["after"]
        with st.container(border=True):
            title, delta = st.columns([3, 1])
            title.markdown(f"**Раунд {item['round']} · {_clock(item['time'])}**")
            title.write(" / ".join(item["events"]))
            delta.metric("Изменение CT", f"{item['delta_pp']:+.1f} п.п.")
            st.write(f"Оценка CT: **{before['ct_probability']:.1%} → {after['ct_probability']:.1%}**. "
                     f"Фактический победитель раунда: **{item['winner'] or 'не указан'}**.")
            st.caption(f"Живые CT/T: {before['ct_alive']}/{before['t_alive']} → {after['ct_alive']}/{after['t_alive']}. "
                       f"HP CT/T: {before['ct_hp']:.0f}/{before['t_hp']:.0f} → {after['ct_hp']:.0f}/{after['t_hp']:.0f}. "
                       f"C4: {before['bomb']} → {after['bomb']}.")
            if st.button(f"Открыть раунд {item['round']} на {_clock(item['time'])}",
                         key=f"{key_prefix}_episode_{order}", width="stretch"):
                jump = {"round": item["round"], "time": item["time"]}
    if not review["episodes"]:
        st.info("В доступных кадрах нет измеренного изменения рядом с событием до завершения раунда.")
    st.caption(review["caution"])
    with st.expander("Все раунды и стартовые прогнозы", expanded=False):
        rows = []
        for row in review["rounds"]:
            p = row["initial_ct_probability"]
            event = row["largest_episode"]
            rows.append({"Раунд": row["round"], "Старт CT": f"{p:.1%}" if p is not None else "Нет прогноза",
                         "Победитель": row["winner"] or "—",
                         "Крупнейший сдвиг CT": f"{event['delta_pp']:+.1f} п.п." if event else "—",
                         "Время эпизода": _clock(event["time"]) if event else "—"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Старт — первый доступный кадр до исхода. Результаты этой записи не заменяют независимую проверку модели.")
    filename = re.sub(r"[^A-Za-z0-9_-]", "_", review["source_demo"].rsplit(".", 1)[0])[:100] or "match"
    st.download_button("Сохранить разбор матча", export_match_review_html(review, radar_path=radar_path),
                       file_name=f"{filename}_review.html", mime="text/html", key=f"{key_prefix}_download",
                       help="Открывается в браузере без интернета. Содержит эпизоды, карту и таблицу раундов.")
    return jump
