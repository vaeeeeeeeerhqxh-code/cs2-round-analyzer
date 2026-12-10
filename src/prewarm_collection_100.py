"""Decode accepted sources during download; verify exact rows before reuse.

Native per-demo caches are isolated from prior collections. Their provenance
is rebound to final aggregate file hashes only after strict row equality.
No predictions or model fitting occur here.
"""
import argparse
import ctypes
import gc
import json
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

import build_equipment_dataset as equipment
import extract_event_dataset as events
from build_collection_100 import extract_new
from collection_100_sources import write_json
from prepare_collection_100 import ROOT, OUT, BASE, sha

PREPARED=OUT/'prepared_enrichment'


def available_memory():
    if sys.platform!='win32':return 10*1024**3
    class MemoryStatus(ctypes.Structure):
        _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),
                  *[(name,ctypes.c_ulonglong) for name in
                    ['total','available','page_total','page_available','virtual_total','virtual_available','extended']]]
    status=MemoryStatus();status.length=ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError('Cannot inspect available physical memory')
    return status.available


def prepare_one(item,state_schema,player_schema):
    digest=item['expected_sha256'];folder=PREPARED/digest;ready=folder/'prepared.json'
    if ready.exists():return
    if shutil.disk_usage(ROOT).free<3.2*1024**3:raise RuntimeError('Keep3GiB disk reserve')
    folder.mkdir(parents=True,exist_ok=True)
    states,players,info=extract_new((item,5.0,str(OUT/'position_cache')))
    # The final collector casts only new rows to the exact prior70 schema.
    states=states[list(state_schema)].astype(state_schema)
    players=players[list(player_schema)].astype(player_schema)
    state_path=folder/'position_states.parquet';player_path=folder/'player_positions.parquet'
    states.to_parquet(state_path,index=False);players.to_parquet(player_path,index=False)
    state_sha,player_sha=sha(state_path),sha(player_path)
    equipment.CACHE=PREPARED/'equipment'
    equipment_path,equipment_info=equipment.extract_one((info,state_sha,player_sha,str(folder)))
    event_path,event_info=events.extract_one((info,sorted(map(int,states['round'].unique())),state_sha,
                                            str(ROOT/'demos'/item['filename']),str(PREPARED/'events')))
    record={'demo_sha256':digest,'filename':item['filename'],'split':item['split'],'cohort':item['cohort'],
            'state_path':str(state_path.relative_to(ROOT)),'state_sha256':state_sha,
            'player_path':str(player_path.relative_to(ROOT)),'player_sha256':player_sha,
            'equipment_path':str(Path(equipment_path).relative_to(ROOT)),
            'equipment_info':equipment_info,'event_path':str(Path(event_path).relative_to(ROOT)),
            'event_info':event_info,'no_model_inference':True}
    write_json(ready,record)
    print(f"ENRICHMENT PREPARED {item['filename']} {len(states)} states {event_info['events']} events",flush=True)


def assert_prepared_rows(record, final_states, final_players):
    digest=record['demo_sha256']
    for name,final in [('state',final_states),('player',final_players)]:
        source=ROOT/record[f'{name}_path']
        if sha(source)!=record[f'{name}_sha256']:raise ValueError('Prepared source table changed')
        pd.testing.assert_frame_equal(final.loc[final.demo_sha256.eq(digest)].reset_index(drop=True),
                                      pd.read_parquet(source),check_exact=True)


def activate_prepared_caches():
    """Publish only caches whose original per-demo rows match final data exactly."""
    final_states=pd.read_parquet(OUT/'position_states.parquet')
    final_players=pd.read_parquet(OUT/'player_positions.parquet')
    state_sha=sha(OUT/'position_states.parquet');player_sha=sha(OUT/'player_positions.parquet')
    items=json.loads((OUT/'demo_sources.json').read_text(encoding='utf-8'))['demos']
    old_hashes={p['sha256'] for p in json.loads((BASE/'position_demos.json').read_text(encoding='utf-8'))}
    audit=[]
    for item in items:
        digest=item['expected_sha256']
        if digest in old_hashes:raise ValueError('Never overwrite an old70 cache')
        record=json.loads((PREPARED/digest/'prepared.json').read_text(encoding='utf-8'))
        if any(record[k]!=item[v] for k,v in [('demo_sha256','expected_sha256'),('filename','filename'),('split','split'),('cohort','cohort')]):
            raise ValueError('Prepared source identity or role changed')
        if (record['equipment_info'].get('state_source_sha256')!=record['state_sha256']
                or record['equipment_info'].get('player_source_sha256')!=record['player_sha256']
                or record['event_info'].get('source_state_dataset_sha256')!=record['state_sha256']):
            raise ValueError('Prepared native cache was extracted from different source tables')
        assert_prepared_rows(record,final_states,final_players)
        expected_rounds=sorted(map(int,final_states.loc[final_states.demo_sha256.eq(digest),'round'].unique()))
        if record['event_info']['round_numbers']!=expected_rounds:raise ValueError('Prepared event rounds changed')
        for kind,cache,schema,table_hash in [('equipment',ROOT/'data/equipment_cache',equipment.SCHEMA_VERSION,'table_sha256'),
                                          ('event',events.CACHE,events.EVENT_SCHEMA_VERSION,'events_sha256')]:
            info=dict(record[f'{kind}_info']);source=ROOT/record[f'{kind}_path']
            if sha(source)!=info[table_hash]:raise ValueError('Prepared native cache changed')
            if kind=='equipment':info.update(state_source_sha256=state_sha,player_source_sha256=player_sha)
            else:info.update(source_state_dataset_sha256=state_sha)
            info['prewarmed_native_source']={
                'state_rows_sha256':record['state_sha256'],'player_rows_sha256':record['player_sha256'],
                'exact_state_and_player_rows_checked':True,'source_record_sha256':sha(PREPARED/digest/'prepared.json')}
            cache.mkdir(parents=True,exist_ok=True)
            target=cache/f'{digest}_v{schema}.parquet';meta=target.with_suffix('.json')
            if target.exists() and sha(target)!=info[table_hash]:
                raise ValueError('Existing cache content conflicts; not overwriting: '+str(target))
            if not target.exists():
                temporary=target.with_suffix('.prepared.tmp');shutil.copyfile(source,temporary);temporary.replace(target)
            if meta.exists():
                previous=json.loads(meta.read_text(encoding='utf-8'))
                if previous!=info:raise ValueError('Existing cache metadata conflicts; not overwriting: '+str(meta))
            else:write_json(meta,info)
        audit.append({'sha256':digest,'exact_source_rows_roles_rounds_checked':True,
                      'equipment_sha256':record['equipment_info']['table_sha256'],
                      'events_sha256':record['event_info']['events_sha256']})
    write_json(OUT/'enrichment_cache_validation.json',{'status':'passed','demos':len(audit),
        'source_states_sha256':state_sha,'source_players_sha256':player_sha,'checks':audit})
    print('ENRICHMENT CACHES VERIFIED AGAINST FINAL ROWS:30',flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--activate',action='store_true');args=parser.parse_args()
    if args.activate:return activate_prepared_caches()
    old_states=pd.read_parquet(BASE/'position_states.parquet')
    old_players=pd.read_parquet(BASE/'player_positions.parquet')
    state_schema=old_states.dtypes.to_dict();player_schema=old_players.dtypes.to_dict()
    del old_states,old_players;gc.collect()
    deadline=time.monotonic()+4*3600
    while True:
        if time.monotonic()>deadline:raise TimeoutError('Enrichment wait exceeded4h')
        items=json.loads((OUT/'demo_sources.json').read_text(encoding='utf-8'))['demos']
        ready_count=0
        for item in items:
            record=PREPARED/item['expected_sha256']/'prepared.json'
            if record.exists():ready_count+=1;continue
            quality=OUT/'source_quality'/f"{item['expected_sha256']}.json"
            if not quality.exists() or json.loads(quality.read_text(encoding='utf-8'))['status']!='accepted':continue
            if available_memory()<2.5*1024**3:continue
            prepare_one(item,state_schema,player_schema);ready_count+=1;gc.collect()
            write_json(OUT/'enrichment_progress.json',{'prepared_demos':ready_count,'target':30})
        progress=json.loads((OUT/'download_progress.json').read_text(encoding='utf-8'))
        if ready_count==30 and progress.get('status')=='downloaded_verified_quality_passed':
            write_json(OUT/'enrichment_progress.json',{'status':'all_sources_prepared','prepared_demos':30,'target':30})
            print('ALL30 ENRICHMENT SOURCES PREPARED',flush=True);return
        time.sleep(5)


if __name__=='__main__':main()
