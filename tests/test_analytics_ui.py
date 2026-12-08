import unittest

from analytics.data import ROOT
from streamlit.testing.v1 import AppTest


class NavigationTests(unittest.TestCase):
    def assert_page_ok(self, app):
        self.assertFalse(list(app.exception), [e.message for e in app.exception])
        self.assertFalse(list(app.error), [e.value for e in app.error])

    def test_navigation_replay_models_and_analysis(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
        self.assert_page_ok(app)
        # Current replay choices use stable folder IDs and separate display labels.
        self.assertEqual(app.selectbox(key="replay_match_choice").value,
                         str((ROOT / "data/sample_replay").resolve()))
        forecast = app.selectbox(key="defense_replay_model")
        self.assertEqual(len(forecast.options), 3)
        self.assertTrue(all("100" in option for option in forecast.options))
        for option in forecast.options:
            app.selectbox(key="defense_replay_model").select(option).run()
            self.assert_page_ok(app)
            self.assertTrue(len(app.get("iframe")) or len(app.get("html")))
        app.segmented_control[0].set_value("Анализ модели").run()
        self.assert_page_ok(app)
        self.assertIn("Модель для разбора", [w.label for w in app.selectbox])
        self.assertIn("Accuracy 100, %", app.dataframe[0].value.columns)
        self.assertEqual(len(app.dataframe[0].value), 3)
        app.segmented_control[0].set_value("Данные и ошибки").run()
        self.assert_page_ok(app)
        self.assertTrue(any("Исторический этап: 32" in w.value for w in app.caption))

    def test_analytics_filters_quality_and_error_map(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
        app.segmented_control[0].set_value("Данные и ошибки").run()
        self.assert_page_ok(app)
        self.assertEqual(app.metric[0].value, "32")
        full_density = app.image[0].value
        app.selectbox(key="eda_split").select("test").run()
        self.assertEqual(app.metric[0].value, "9")
        self.assertNotEqual(app.image[0].value, full_density)
        app.selectbox(key="eda_match").select_index(1).run()
        self.assertEqual(app.metric[0].value, "1")
        app.radio(key="analytics_section").set_value("Качество прогнозов").run()
        self.assert_page_ok(app)
        self.assertEqual([w.value for w in app.metric[:3]], ["6", "137", "2534"])
        self.assertEqual(app.metric[3].value, "71.51%")
        app.selectbox(key="analytics_model").select("Без позиций").run()
        self.assertEqual(app.metric[3].value, "70.96%")
        app.selectbox(key="analytics_group").select("Все тестовые матчи").run()
        self.assertEqual(app.metric[2].value, "3948")
        app.radio(key="analytics_section").set_value("Разбор ошибок").run()
        app.selectbox(key="error_match").select_index(1).run()
        app.selectbox(key="error_frame").select_index(1).run()
        self.assert_page_ok(app)
        self.assertEqual(len(app.dataframe[-1].value), 10)
        self.assertIn("HP", app.dataframe[-1].value)
        self.assertTrue(app.image)

    def test_empty_and_single_class_messages(self):
        app = AppTest.from_string("""
import json
import pandas as pd
from analytics.data import STATES, dataset_digest, model_directory
from analytics.page import overview, quality, show_errors
frame = pd.DataFrame({"demo_sha256": ["a"], "demo_filename": ["a.dem"], "round": [1],
                      "tick": [20], "ct_win": [1], "p_ct": [0.9], "split": ["test"]})
empty = frame.iloc[:0]
overview(empty, empty, {})
quality(empty, {}, "Новые тестовые матчи")
show_errors(empty, empty, {})
report = json.loads((model_directory(dataset_digest(STATES)) / "position_model_metrics.json").read_text(encoding="utf-8"))
quality(frame, report, "Новые тестовые матчи")
""", default_timeout=90).run()
        self.assert_page_ok(app)
        messages = " ".join(item.value for item in app.info)
        self.assertIn("нет состояний", messages)
        self.assertIn("нет тестовых состояний", messages)
        self.assertIn("не определена", messages)
