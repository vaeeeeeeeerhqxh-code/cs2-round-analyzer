"""Data-selection invariants independent of outcome labels or internet."""
import json
import hashlib
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from unittest.mock import Mock

import collection_100_sources as sources
import download_collection_100 as downloader
import prewarm_collection_100 as prewarm
import pandas as pd


class ReplacementTests(unittest.TestCase):
    def test_transient_windows_lock_retries_atomic_replace(self):
        source=Mock();target=Path('target.json')
        source.replace.side_effect=[PermissionError('reader lock'),None]
        with patch.object(sources.time,'sleep') as sleep:
            sources.replace_with_retry(source,target)
        self.assertEqual(source.replace.call_count,2)
        source.replace.assert_called_with(target)
        sleep.assert_called_once_with(0.05)

    def test_persistent_windows_lock_fails_without_nonatomic_fallback(self):
        source=Mock();source.replace.side_effect=PermissionError('persistent lock')
        with patch.object(sources.time,'sleep'):
            with self.assertRaises(PermissionError):sources.replace_with_retry(source,Path('target.json'))
        self.assertEqual(source.replace.call_count,10)

    def test_out_of_order_failures_use_frozen_candidate_order_and_keep_roles(self):
        with tempfile.TemporaryDirectory() as temporary:
            out=Path(temporary)
            candidates=[{'filename':f'{i}.dem','expected_sha256':str(i)*64} for i in range(1,6)]
            original={'demos':[
                {**candidates[0],'expected_bytes':10,'split':'holdout','cohort':'fresh_holdout_100'},
                {**candidates[1],'expected_bytes':11,'split':'train','cohort':'expansion_100_train'}]}
            for i,item in enumerate(candidates):item['expected_bytes']=i+10
            sources.write_json(out/'source_candidates.json',candidates)
            sources.write_json(out/'demo_sources.json',original)
            old_bytes=(out/'demo_sources.json').read_bytes()
            with patch.object(sources,'OUT',out):
                sources.freeze_policy()
                revised=sources.replace_rejections([
                    {'slot':1,'source_sha256':'2'*64,'reason':'No complete rounds'},
                    {'slot':0,'source_sha256':'1'*64,'reason':'No complete rounds'}])
            self.assertEqual([p['filename'] for p in revised['demos']],['3.dem','4.dem'])
            self.assertEqual([p['split'] for p in revised['demos']],['holdout','train'])
            self.assertEqual([p['cohort'] for p in revised['demos']],['fresh_holdout_100','expansion_100_train'])
            archived=list((out/'collection_attempts').glob('manifest_*.json'))
            self.assertEqual(len(archived),1)
            self.assertEqual(archived[0].read_bytes(),old_bytes)
            self.assertEqual([p['slot'] for p in revised['technical_replacements']],[0,1])
            with patch.object(sources,'OUT',out):
                revised=sources.replace_rejections([{'slot':0,'source_sha256':'3'*64,'reason':'No position frames'}])
            self.assertEqual(revised['demos'][0]['filename'],'5.dem')
            self.assertEqual(revised['demos'][0]['split'],'holdout')
            self.assertEqual(revised['collection_revision'],2)

    def test_stale_rejection_never_changes_active_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            out=Path(temporary)
            sources.write_json(out/'source_candidates.json',[{'expected_sha256':'b'*64}])
            sources.write_json(out/'demo_sources.json',{'demos':[{'expected_sha256':'a'*64}]})
            original=(out/'demo_sources.json').read_bytes()
            with patch.object(sources,'OUT',out):
                with self.assertRaisesRegex(ValueError,'Stale'):
                    sources.replace_rejections([{'slot':0,'source_sha256':'wrong'}])
            self.assertEqual((out/'demo_sources.json').read_bytes(),original)


class DownloadTests(unittest.TestCase):
    def test_prefetch_keeps_manifest_unchanged_and_uses_first_unused_reserve(self):
        with tempfile.TemporaryDirectory() as temporary:
            out=Path(temporary);(out/'source_quality').mkdir()
            candidates=[{'filename':f'{n}.dem','expected_sha256':str(n)*64} for n in range(1,5)]
            sources.write_json(out/'source_candidates.json',candidates)
            plan={'demos':candidates[:2]}
            original=json.dumps(plan,sort_keys=True)
            with patch.object(downloader,'OUT',out):
                self.assertIsNone(downloader.reserve_to_prefetch(plan))
                sources.write_json(out/'source_quality'/('1'*64+'.json'),
                    {'source_sha256':'1'*64,'status':'rejected_technical'})
                self.assertEqual(downloader.reserve_to_prefetch(plan),candidates[2])
                self.assertEqual(json.dumps(plan,sort_keys=True),original)

    def test_resume_uses_exact_range_end_and_verifies_entire_file(self):
        payload=b'PBDEMS2\x00actual-demo-fixture'
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);(root/'demos').mkdir()
            partial=root/'demos/test.dem.part';partial.write_bytes(payload[:3])
            item={'filename':'test.dem','expected_bytes':len(payload),
                  'expected_sha256':hashlib.sha256(payload).hexdigest(),'url':'https://example.invalid/test'}
            seen=[]
            def get(url,headers,**kwargs):
                start,end=map(int,re.fullmatch(r'bytes=(\d+)-(\d+)',headers['Range']).groups())
                self.assertIn(f'offset={start}&end={end}',url);seen.append((start,end))
                class Response:
                    status_code=206
                    headers={'Content-Range':f'bytes {start}-{end}/{len(payload)}'}
                    def __enter__(self):return self
                    def __exit__(self,*args):return None
                    def raise_for_status(self):pass
                    def iter_content(self,size):yield payload[start:end+1]
                return Response()
            with patch.object(downloader,'ROOT',root),patch.object(downloader,'CHUNK',7),\
                 patch.object(downloader,'guard'),patch.object(downloader.requests,'get',side_effect=get):
                result=downloader.download(item)
            self.assertEqual(seen[0][0],3)
            self.assertEqual(result.read_bytes(),payload)
            self.assertFalse(partial.exists())

    def test_wrong_content_range_keeps_existing_partial_untouched(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);(root/'demos').mkdir()
            partial=root/'demos/test.dem.part';partial.write_bytes(b'PBD')
            class Response:
                status_code=200;headers={}
                def __enter__(self):return self
                def __exit__(self,*args):return None
                def raise_for_status(self):pass
            with patch.object(downloader,'ROOT',root),patch.object(downloader,'guard'),\
                 patch.object(downloader.requests,'get',return_value=Response()):
                with self.assertRaisesRegex(ValueError,'Wrong server range'):
                    downloader.download({'filename':'test.dem','expected_bytes':30,'url':'https://example.invalid'})
            self.assertEqual(partial.read_bytes(),b'PBD')


class PreparedCacheTests(unittest.TestCase):
    def test_native_cache_cannot_be_rebound_to_changed_rows_order_or_types(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            states=pd.DataFrame({'demo_sha256':['new','new'],'round':[1,1],'tick':[10,20],'hp':[100,90]})
            players=states.assign(steamid=['123','123'])
            record={'demo_sha256':'new'}
            for name,frame in [('state',states),('player',players)]:
                path=root/f'{name}.parquet';frame.to_parquet(path,index=False)
                record[f'{name}_path']=path.name;record[f'{name}_sha256']=sources.sha(path)
            with patch.object(prewarm,'ROOT',root):
                prewarm.assert_prepared_rows(record,states,players)
                changed=players.copy();changed.loc[1,'hp']=91
                with self.assertRaises(AssertionError):prewarm.assert_prepared_rows(record,states,changed)
                with self.assertRaises(AssertionError):prewarm.assert_prepared_rows(record,states.iloc[::-1],players)
                with self.assertRaises(AssertionError):prewarm.assert_prepared_rows(record,states.astype({'hp':'float64'}),players)


if __name__=='__main__':unittest.main()
