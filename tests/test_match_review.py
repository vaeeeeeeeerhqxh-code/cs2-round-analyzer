"""Safety, factual summaries, standalone report and episode navigation."""

import copy
import json
from pathlib import Path
import re
import shutil
import subprocess
import unittest

from threadpoolctl import threadpool_limits
from streamlit.testing.v1 import AppTest

from match_review import build_match_review, export_match_review_html
from project_paths import project_file

ROOT = Path(__file__).resolve().parents[1]


def fixture(number=1, shift=.3):
    players = [{"name": "CT player", "side": "CT", "hp": 100, "x": 200, "y": 300},
               {"name": "T player", "side": "T", "hp": 100, "x": 500, "y": 600, "bomb": True}]
    after = copy.deepcopy(players)
    after[1]["hp"] = 0
    return {"round": number, "winner": "counter-terrorist", "duration": 9, "outcome_time": 4,
            "frames": [{"time": .8, "players": players, "ct_probability": .4},
                       {"time": 1.8, "players": after, "ct_probability": .4 + shift},
                       {"time": 2.8, "players": after, "ct_probability": .4 + shift},
                       {"time": 4.8, "players": after, "ct_probability": 1.0}],
            "events": [{"time": 1.1, "type": "kill", "text": "CT player → T player"},
                       {"time": 1.2, "type": "kill", "text": "CT player → T player"},
                       {"time": 1.3, "type": "finish_plant", "text": "Установка C4"},
                       {"time": 4, "type": "defuse", "text": "Исход уже известен"}]}


class MatchReview(unittest.TestCase):
    def test_distinct_rounds_local_windows_and_observed_changes(self):
        replays = {i: fixture(i, i * .05) for i in range(1, 8)}
        original = copy.deepcopy(replays)
        index = {"rounds": [{"round": i} for i in range(1, 9)]}
        review = build_match_review(index, replays, "LR")
        self.assertEqual([e['round'] for e in review['episodes']], [7, 6, 5, 4, 3])
        self.assertEqual(review['coverage']['missing_rounds'], [8])
        self.assertEqual(review['episodes'][0]['events'], ['CT player → T player', 'Установка C4'])
        self.assertEqual(review['episodes'][0]['before']['t_alive'], 1)
        self.assertEqual(review['episodes'][0]['after']['t_alive'], 0)
        self.assertEqual(review['episodes'][0]['after']['bomb'], 'Установлена')
        self.assertEqual(review['episodes'][0]['time'], 1.8)
        self.assertTrue(all(e['time'] < e['outcome_time'] for e in review['episodes']))
        self.assertEqual(replays, original)
        self.assertEqual(review, build_match_review(index, replays, "LR"))

    def test_invalid_missing_and_terminal_predictions_cannot_create_highlights(self):
        r = fixture()
        r['frames'][1]['ct_probability'] = None
        self.assertEqual(build_match_review({}, {1:r}, 'LR')['episodes'], [])
        r = fixture()
        r['frames'][1]['time'] = 3.8
        r['frames'] = [r['frames'][0],r['frames'][1],r['frames'][3]]
        self.assertEqual(build_match_review({}, {1:r}, 'LR')['episodes'], [])
        r = fixture(shift=0)
        self.assertEqual(build_match_review({}, {1:r}, 'LR')['episodes'], [])

    def test_escaped_standalone_report_and_all_rounds(self):
        r = fixture()
        r['events'][0]['text'] = '<script>alert("event")</script>'
        r['frames'][1]['players'][0]['name'] = '"><svg onload=alert(1)>'
        review = build_match_review({'source_demo': '</title><script>alert(1)</script>',
                                     'source_sha256': 'abc<def'}, {1:r,2:fixture(2)}, '<img src=x onerror=1>')
        html = export_match_review_html(review, radar_path=ROOT/'data/sample_replay/radar.png')
        self.assertNotIn('<script', html)
        self.assertNotIn('src=x', html.replace('&lt;img src=x onerror=1&gt;', ''))
        self.assertIn('&lt;script&gt;', html)
        self.assertIn('abc&lt;def', html)
        self.assertNotIn('https://', html)
        self.assertIn('data:image/png;base64,', html)
        self.assertIn('<td>2</td>', html)
        self.assertIn('не доказательство', html)

    def test_actual_selected_lr_sample_and_saved_report(self):
        from equipment_replay import predict_equipment_match, TUNED_POSITION_70
        sample = ROOT/'data/sample_replay'
        index = json.loads((sample/'index.json').read_text(encoding='utf-8'))
        source = {i['round']:json.loads((sample/i['file']).read_text(encoding='utf-8')) for i in index['rounds']}
        with threadpool_limits(limits=4):
            result = predict_equipment_match(ROOT,index,source,TUNED_POSITION_70,replay_dir=sample)
        review = build_match_review(index,result,'Логистическая регрессия',model_key=TUNED_POSITION_70)
        self.assertEqual(review['coverage']['available_rounds'],1)
        episode = review['episodes'][0]
        self.assertEqual(episode['round'],2)
        self.assertAlmostEqual(episode['delta_pp'],31.49,places=2)
        self.assertEqual(episode['winner'],'CT')
        self.assertEqual(episode['events'],['kyxsan → sh1ro'])
        self.assertLess(episode['time'],125.69)
        self.assertGreater(episode['time'],112)
        self.assertEqual(episode['before']['t_alive'],1)
        self.assertEqual(episode['after']['t_alive'],0)
        work=ROOT/'report_work/match_review'
        work.mkdir(parents=True,exist_ok=True)
        (work/'sample_review.html').write_text(export_match_review_html(review,radar_path=sample/'radar.png'),encoding='utf-8')

    def test_streamlit_jump_and_download(self):
        def page():
            import streamlit as st
            from match_review import build_match_review
            from match_review_view import render_match_review
            from test_match_review import fixture
            review=build_match_review({}, {1:fixture()},'LR')
            jump=render_match_review(review)
            if jump:
                st.json(jump)
        app=AppTest.from_function(page).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get('download_button')),1)
        self.assertEqual(app.metric[0].value,'1')
        app.button(key='match_review_episode_1').click().run()
        self.assertFalse(app.exception)
        self.assertEqual(json.loads(app.json[0].value),{'round':1,'time':1.8})

    def test_replay_uses_actual_frame_times_for_jump(self):
        node=shutil.which('node')
        if not node:
            self.skipTest('Node.js not installed for the replay timestamp regression check')
        html=project_file(ROOT, 'replay_ui.html').read_text(encoding='utf-8')
        function=re.search(r'function indexAtTime\(time\)\{.*?return low\}',html).group(0)
        js='const replay={frames:[{time:.86},{time:1.86},{time:4.86},{time:7.5}]};'+function
        js+=';console.log(JSON.stringify([0,1,1.86,4.85,4.86,8].map(indexAtTime)))'
        actual=json.loads(subprocess.check_output([node,'-e',js],text=True))
        self.assertEqual(actual,[0,0,1,1,2,3])
        startup=re.search(r'let t=.*?last=0;',html).group(0)
        js='const duration=15,outcomeTime=10;function start(value){const replay={initial_time:value};'+startup+'return t};'
        js+='console.log(JSON.stringify([-10,1.8,999,NaN].map(start)))'
        actual=json.loads(subprocess.check_output([node,'-e',js],text=True))
        self.assertEqual(actual,[0,1.8,9.999,0])


if __name__=='__main__':
    unittest.main()
