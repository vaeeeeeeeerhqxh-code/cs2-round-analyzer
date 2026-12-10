"""UI integration for file-path errors, restart, progress and opening a match.

Native parsing and prediction accuracy are covered separately; this test uses
a temporary one-round imported package and mocks only the background job and
the prediction call, so no large .dem or network connection is needed.
"""

import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import streamlit as st
from streamlit.testing.v1 import AppTest

import demo_import as importer
import demo_import_view as view
import equipment_replay as replay_api

ROOT = Path(__file__).resolve().parent


class ImportPageIntegration(unittest.TestCase):
    def test_local_path_progress_cancel_retry_and_open_match(self):
        replay_root = ROOT / 'data/local_replays'
        replay_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=replay_root, prefix='ui_import_test_') as temporary:
            folder = Path(temporary)
            source_name = folder.name + '.dem'
            sample = ROOT / 'data/sample_replay'
            index = json.loads((sample / 'index.json').read_text(encoding='utf-8'))
            index.update(import_schema_version=1, source_sha256='b' * 64, source_demo=source_name)
            for name in ['radar.png', 'equipment.parquet', 'round_2.json']:
                shutil.copyfile(sample / name, folder / name)
            # This UI test never reads event data; the real native/sidecar tests do.
            (folder / 'events.parquet').write_bytes(b'UI fixture only')
            names = ['radar.png', 'equipment.parquet', 'round_2.json', 'events.parquet']
            importer._json(folder / 'import_manifest.json', {
                'map': 'de_mirage', 'sha256': 'b' * 64, 'complete': True,
                'files_sha256': {name: importer.file_sha256(folder / name) for name in names}})
            importer._json(folder / 'index.json', index)
            job = {'job_id': 'b' * 64, 'state': 'queued', 'progress': .0, 'message': 'Ожидает обработки',
                   'output_dir': str(folder), 'source_name': source_name, 'rounds': 1,
                   'excluded_rounds': [], 'created_at': importer._now(), 'updated_at': importer._now()}

            def predict_stub(root, loaded_index, replays, key, **kwargs):
                for replay in replays.values():
                    active = [f for f in replay['frames'] if f['time'] < replay['outcome_time']]
                    replay_api._apply_probabilities(replay, np.full(len(active), .61))
                    replay['model_metrics'] = {'algorithm': 'UI navigation fixture', 'test_accuracy': .7416,
                                                'test_matches': 9, 'train_matches': 56, 'test_brier': .1675}
                return replays

            st.cache_data.clear()
            try:
                with patch('models_100_replay.available_models100', return_value={}), \
                     patch.object(view, 'start_import') as start, \
                     patch.object(view, 'read_job', side_effect=lambda *args: copy.deepcopy(job)), \
                     patch.object(view, 'list_jobs', return_value=[]), \
                     patch.object(view, 'cancel_import', return_value={'state': 'cancel_requested'}) as cancel, \
                     patch.object(replay_api, 'predict_equipment_match', side_effect=predict_stub):
                    app = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=30)
                    app.session_state['main_view'] = 'Загрузить демку'
                    app.run()
                    self.assertFalse(app.exception)
                    self.assertTrue(app.button(key='start_local_demo').disabled)

                    start.side_effect = ValueError('Файл не найден. Проверьте полный путь к .dem')
                    app.text_input(key='demo_local_path').set_value(r'C:\missing\example.dem').run()
                    app.button(key='start_local_demo').click().run()
                    self.assertFalse(app.exception)
                    self.assertTrue(any('Файл не найден' in element.value for element in app.error))

                    start.side_effect = None
                    start.return_value = copy.deepcopy(job)
                    app.text_input(key='demo_local_path').set_value(r'C:\Demos\valid.dem').run()
                    app.button(key='start_local_demo').click().run()
                    start.assert_called_with(ROOT, source_path=r'C:\Demos\valid.dem')
                    self.assertEqual(app.session_state['active_import_job'], job['job_id'])
                    self.assertFalse(app.exception)
                    app.button(key='cancel_demo_import').click().run()
                    cancel.assert_called_once_with(ROOT, job['job_id'])
                    self.assertTrue(any('Запрос остановки принят' in element.value for element in app.info))

                    job.update(state='cancelled', message='Обработка отменена')
                    app.run()
                    self.assertFalse(app.exception)
                    self.assertTrue(any('Обработка отменена' in element.value for element in app.info))
                    self.assertFalse(any(button.key == 'cancel_demo_import' for button in app.button))

                    job.update(state='running', progress=.5, message='Подготовлено несколько раундов')
                    start.return_value = copy.deepcopy(job)
                    app.button(key='start_local_demo').click().run()
                    self.assertFalse(app.exception)
                    self.assertEqual(app.session_state['active_import_job'], job['job_id'])

                    job.update(state='complete', progress=1.0, message='Готово')
                    app.run()
                    self.assertFalse(app.exception)
                    self.assertTrue(any('Матч готов' in element.value for element in app.success))
                    app.button(key='open_completed_import').click().run()
                    self.assertFalse(app.exception)
                    self.assertEqual(app.session_state['main_view'], 'Повтор матча')
                    self.assertEqual(app.selectbox(key='replay_match_choice').value, str(folder.resolve()))
                    self.assertEqual(app.selectbox(key='defense_replay_model').options,
                                     ['Логистическая регрессия', 'HGB с регуляризацией', 'MLP'])
                    self.assertEqual(len(app.get('iframe')), 1)
                    self.assertIn('UI navigation fixture', app.get('iframe')[0].proto.srcdoc)
            finally:
                st.cache_data.clear()


if __name__ == '__main__':
    unittest.main()
