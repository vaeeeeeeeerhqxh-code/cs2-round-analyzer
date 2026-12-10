# Демки для первого позиционного набора

Это история первых восьми файлов. Актуальный набор расширен до 32 демок:
24 дополнительных источника, фиксированное разделение и SHA-256 находятся в
`data/demo_sources.json`; фактически извлечённые состояния — в
`data/position_demos.json`. Текущие результаты приведены в README и
`position_model_metrics.json`.

Выбрана одна карта — **Mirage**. Это позволяет сравнивать расположение игроков
между матчами без смешения разных систем координат. Команды входят в верхнюю
часть [рейтинга HLTV от 23 ноября 2026 года](https://www.hltv.org/ranking/teams/2026/november/23).

| Разделение в исходном датасете | Матч и дата | Mirage | Ожидаемое имя `.dem` | Страница с Demo download |
| --- | --- | --- | --- | --- |
| train | Vitality — FUT, 26.10.2026, PGL Masters Bucharest | карта 1, 13:9 | `vitality-vs-fut-m1-mirage.dem` | [HLTV](https://www.hltv.org/matches/2399737/vitality-vs-fut-pgl-masters-bucharest-2026) |
| train | The MongolZ — MOUZ, 26.10.2026, PGL Masters Bucharest | карта 2, 9:13 | `the-mongolz-vs-mouz-m2-mirage.dem` | [HLTV](https://www.hltv.org/matches/2399735/the-mongolz-vs-mouz-pgl-masters-bucharest-2026) |
| train | Spirit — MOUZ, 27.10.2026, PGL Masters Bucharest | карта 3, 14:16 | `spirit-vs-mouz-m3-mirage.dem` | [HLTV](https://www.hltv.org/matches/2399745/spirit-vs-mouz-pgl-masters-bucharest-2026) |
| train | Vitality — Natus Vincere, 29.10.2026, PGL Masters Bucharest | карта 2, 13:9 | `vitality-vs-natus-vincere-m2-mirage.dem` | [HLTV](https://www.hltv.org/matches/2399753/vitality-vs-natus-vincere-pgl-masters-bucharest-2026) |
| train | Natus Vincere — Falcons, 02.11.2026, IEM Beijing | карта 2, 13:11 | `natus-vincere-vs-falcons-m2-mirage.dem` | [HLTV](https://www.hltv.org/matches/2399858/natus-vincere-vs-falcons-iem-beijing-2026) |
| test | MOUZ — FURIA, 19.09.2026, StarLadder StarSeries Fall | карта 2, 19:16 | `mouz-vs-furia-m2-mirage.dem` | [HLTV](https://www.hltv.org/matches/2398103/mouz-vs-furia-starladder-starseries-fall-2026) |
| test | Aurora — Spirit, 11.10.2026, ESL Pro League S24 | карта 1, 13:9 | `aurora-vs-spirit-m1-mirage.dem` | [HLTV](https://www.hltv.org/matches/2398756/aurora-vs-spirit-esl-pro-league-season-24) |
| test | Spirit — FURIA, 15.11.2026, BLAST Rivals S2 | карта 3, 8:13 | `spirit-vs-furia-m3-mirage.dem` | [HLTV](https://www.hltv.org/matches/2400208/spirit-vs-furia-blast-rivals-2026-season-2) |

Все восемь `.dem` скачаны из архивов HLTV и извлечены в локальную папку
`demos/`, исключённую из Git. Сохранено разделение `train`/`test` из
`data/cs2-round-states.parquet`. SHA-256 шести файлов совпал с таблицей:
все пять обучающих демок и тестовая Aurora — Spirit. У тестовых MOUZ — FURIA
и Spirit — FURIA хеши отличаются. Поэтому при построении позиционного набора
правильный ответ берётся из каждой разобранной демки, а не присоединяется из
исходной таблицы по имени. Фактические хеши и статус проверки записаны в
`data/position_demos.json`.

Извлечено 3 508 состояний с интервалом около пяти секунд из 198 раундов:
2 138 состояний из пяти обучающих демок и 1 370 из трёх тестовых. Это пилот
полного пути от `.dem` до модели с позициями. Пять обучающих матчей — слишком
мало для надёжной оценки; набор нужно расширить, сохраняя разделение целыми
демками.
