"""Finish stage100 from frozen downloads; safe resume, no model training."""

import json
import shutil
import subprocess
import sys
import time

from build_collection_100 import extract_new, file_hash, save_json
from project_paths import ROOT, source_file

OUT=ROOT/'data/position_dataset_100'
BASE=ROOT/'data/position_dataset_70'


def run(script,*args):
    if shutil.disk_usage(ROOT).free<3*1024**3:
        raise RuntimeError('Keep3GiB free; no prior files deleted')
    print('STAGE',script,flush=True)
    subprocess.run([sys.executable,'-X','utf8','-u',str(source_file(ROOT,script)),*map(str,args)],cwd=ROOT,check=True)


def main():
    # Downloader now performs deterministic technical replacements and warms
    # caches. Wait for its final accepted source manifest before assembly.
    deadline=time.monotonic()+4*3600
    while True:
        progress_path=OUT/'download_progress.json'
        if progress_path.exists():
            progress=json.loads(progress_path.read_text(encoding='utf-8'))
            if progress.get('status')=='downloaded_verified_quality_passed':break
        if time.monotonic()>deadline:raise TimeoutError('Collection quality wait exceeded4h')
        errors=ROOT/'report_work/collection100/download_v2.err.log'
        if errors.exists() and 'Traceback' in errors.read_text(encoding='utf-8',errors='replace'):
            raise RuntimeError('Downloader failed; inspect download_v2.err.log')
        time.sleep(5)
    plan=json.loads((OUT/'demo_sources.json').read_text(encoding='utf-8'))
    if len(plan['demos'])!=30:raise ValueError('Expectedfrozen30newdemos')
    waiting=list(plan['demos']);prepared=[]
    deadline=time.monotonic()+4*3600
    # Warm native position caches as soon as each completed SHA-checked file
    # appears. The collector later assembles them in deterministic file order.
    while waiting:
        if time.monotonic()>deadline:raise TimeoutError('Collection download wait exceeded4h; resume supported')
        ready=[item for item in waiting if (ROOT/'demos'/item['filename']).is_file()]
        if not ready:
            errors=ROOT/'report_work/collection100/download.err.log'
            if errors.exists() and 'Traceback' in errors.read_text(encoding='utf-8',errors='replace'):
                raise RuntimeError('Downloader failed; inspect download.err.log before resuming')
            time.sleep(5)
            continue
        for item in ready:
            states,players,info=extract_new((item,5.0,str(OUT/'position_cache')))
            prepared.append(item['filename']);waiting.remove(item)
            save_json(OUT/'collection_progress.json',{'stage':'download_and_position_cache','positions_ready':len(prepared),
                'new_demos':30,'waiting_downloads':len(waiting),'free_GiB':shutil.disk_usage(ROOT).free/2**30})
            print(f"POSITION CACHE {len(prepared)}/30 {item['filename']} {len(states)} states",flush=True)
            del states,players
    if not (OUT/'data_validation.json').exists():run('build_collection_100.py','--workers','2')
    enrichment_deadline=time.monotonic()+20*60
    while True:
        progress_path=OUT/'enrichment_progress.json'
        if progress_path.exists() and json.loads(progress_path.read_text(encoding='utf-8')).get('status')=='all_sources_prepared':break
        error_path=ROOT/'report_work/collection100/prewarm.err.log'
        if error_path.exists() and 'Traceback' in error_path.read_text(encoding='utf-8',errors='replace'):
            raise RuntimeError('Early enrichment failed; inspect prewarm.err.log')
        if time.monotonic()>enrichment_deadline:raise TimeoutError('Early enrichment did not finish')
        time.sleep(5)
    run('prewarm_collection_100.py','--activate')
    if not (OUT/'equipment/dataset_manifest.json').exists():
        run('build_equipment_dataset.py','--source-dir',OUT,'--output-dir',OUT/'equipment','--base-dir',BASE,'--workers','2')
    if not (OUT/'events/event_manifest.json').exists():
        run('extract_event_dataset.py','--states',OUT/'position_states.parquet','--demos',OUT/'position_demos.json',
            '--output-dir',OUT/'events','--base-events',BASE/'events','--expected-demos','100','--workers','2')
    run('build_collection_100.py','--validate-enriched')
    if not (OUT/'tactical/feature_manifest.json').exists():
        run('build_tactical_100.py','--source-dir',OUT,'--output-dir',OUT/'tactical')
    tactical_validation=json.loads((OUT/'tactical/validation.json').read_text(encoding='utf-8'))
    tactical_manifest=json.loads((OUT/'tactical/feature_manifest.json').read_text(encoding='utf-8'))
    if (tactical_validation.get('status')!='passed' or not all(tactical_validation.get('checks',{}).values())
            or not tactical_validation.get('checks') or tactical_validation.get('feature_count')!=136
            or tactical_validation.get('states_sha256')!=file_hash(OUT/'tactical/position_states.parquet')
            or tactical_manifest.get('states_sha256')!=tactical_validation['states_sha256']):
        raise RuntimeError('Tactical stage is incomplete or changed; do not mark collection READY')
    collection=json.loads((OUT/'collection_summary.json').read_text(encoding='utf-8'))
    collection.update({'tactical_complete':True,'features':{'base_equipment':49,'position_equipment':74,'tactical':136},
        'tactical_states_sha256':file_hash(OUT/'tactical/position_states.parquet'),
        'fresh_holdout_demos':10,'fresh_holdout_evaluated':False,'training_performed':False})
    save_json(OUT/'collection_summary.json',collection)
    save_json(OUT/'collection_progress.json',{'stage':'complete','demos':100,'fresh_holdout_demos':10,
        'training_performed':False,'fresh_holdout_evaluated':False,'free_GiB':shutil.disk_usage(ROOT).free/2**30})
    print('COLLECTION100 COMPLETE:136features, no training, fresh10sealed',flush=True)


if __name__=='__main__': main()
