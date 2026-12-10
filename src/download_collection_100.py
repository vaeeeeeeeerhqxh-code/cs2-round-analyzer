"""Resumable stage100 collection; source quality gates, never model selection."""
import argparse
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock, Semaphore, Event

import polars as pl
import requests
from awpy import Demo

from prepare_collection_100 import ROOT, OUT, sha
from collection_100_sources import freeze_policy, replace_rejections, write_json
from build_collection_100 import extract_new

MIN_FREE=3*1024**3
CHUNK=64*1024**2
STOP=OUT/'STOP_DOWNLOAD'
SPACE_LOCK=Lock()
ABORT=Event()
PARSER=Semaphore(2)


def guard():
    if STOP.exists() or ABORT.is_set():raise InterruptedError('Collection stopped; partial bytes preserved')
    if shutil.disk_usage(ROOT).free<MIN_FREE+8*1024**2:
        ABORT.set();raise RuntimeError('3GiB free-space reserve reached; old files unchanged')


def download(item):
    filename=item['filename']
    if Path(filename).name!=filename or not filename.endswith('.dem'):raise ValueError('Invalid filename')
    target=ROOT/'demos'/filename;partial=target.with_suffix('.dem.part')
    target.parent.mkdir(exist_ok=True)
    if target.exists():
        if target.stat().st_size!=item['expected_bytes'] or sha(target)!=item['expected_sha256']:
            raise ValueError('Existing source conflicts with frozen hash: '+filename)
        return target
    for attempt in range(6):
        try:
            offset=partial.stat().st_size if partial.exists() else 0
            if offset>item['expected_bytes']:raise ValueError('Oversized partial file')
            while offset<item['expected_bytes']:
                guard();end=min(offset+CHUNK-1,item['expected_bytes']-1)
                url=item['url']+f'?download=true&offset={offset}&end={end}'
                with requests.get(url,headers={'Range':f'bytes={offset}-{end}'},stream=True,timeout=(20,45)) as response:
                    response.raise_for_status()
                    if response.status_code!=206 or response.headers.get('Content-Range')!=f"bytes {offset}-{end}/{item['expected_bytes']}":
                        raise ValueError('Wrong server range: '+filename)
                    received=0
                    with partial.open('ab') as output:
                        for block in response.iter_content(256*1024):
                            if not block:continue
                            if received+len(block)>end-offset+1:raise ValueError('Server overran requested range')
                            with SPACE_LOCK:
                                guard();output.write(block)
                            received+=len(block)
                    if received!=end-offset+1:raise requests.ConnectionError('Short range body')
                offset=partial.stat().st_size
                print(f"DOWNLOAD {filename} {offset/item['expected_bytes']:.0%}",flush=True)
            if partial.stat().st_size!=item['expected_bytes'] or sha(partial)!=item['expected_sha256']:
                raise ValueError('Completed file hash/length mismatch: '+filename)
            with partial.open('rb') as stream:
                if stream.read(8)!=b'PBDEMS2\x00':raise ValueError('Source is not a CS2 demo')
            partial.replace(target)
            print('SHA VERIFIED '+filename,flush=True)
            return target
        except requests.RequestException as error:
            print(f'RETRY {attempt+1} {filename}: {error}',flush=True)
            if attempt==5:raise
            time.sleep(min(2**attempt,15))


def quality_and_cache(slot,item):
    target=download(item)
    cache=OUT/'source_quality'/f"{item['expected_sha256']}.json"
    if cache.exists():return json.loads(cache.read_text(encoding='utf-8'))
    result={'slot':slot,'filename':item['filename'],'source_sha256':item['expected_sha256'],'status':'accepted'}
    with PARSER:
        guard()
        try:
            demo=Demo(target)
            result['header']={k:demo.header.get(k) for k in ['build_num','map_name','playback_ticks','playback_time']}
            rounds=demo.rounds.filter(pl.col('freeze_end_tick').is_not_null(),
                pl.col('end_tick')>pl.col('freeze_end_tick'),
                pl.col('winner_side').is_in(['counter-terrorist','terrorist']),~pl.col('is_knife_round'))
            result['complete_round_count']=len(rounds)
            if demo.header.get('map_name')!='de_mirage':raise ValueError('Wrong map')
            if len(rounds)==0:raise ValueError('No complete non-knife rounds with observed boundaries')
            del demo,rounds
            states,players,info=extract_new((item,5.0,str(OUT/'position_cache')))
            result.update(states=len(states),rounds=int(states['round'].nunique()),players=len(players))
            del states,players
        except (ValueError,RuntimeError) as error:
            # Local resource exhaustion is not evidence that a source is bad.
            if any(word in str(error).lower() for word in ('memory', 'disk', 'free-space', '3gib', 'stopped')):
                raise
            result.update(status='rejected_technical',reason=str(error))
    write_json(cache,result)
    print(f"QUALITY {result['status']} {item['filename']} {result.get('states',0)} states",flush=True)
    return result


def reserve_to_prefetch(plan):
    """Fetch bytes early; source assignment and decoding still wait for the wave."""
    items=plan['demos']
    rejected=False
    for item in items:
        path=OUT/'source_quality'/f"{item['expected_sha256']}.json"
        if path.exists():
            result=json.loads(path.read_text(encoding='utf-8'))
            if result.get('source_sha256')==item['expected_sha256'] and result.get('status')=='rejected_technical':
                rejected=True;break
    if not rejected:return None
    used={p['expected_sha256'] for p in items}
    used|={p['rejected_source']['expected_sha256'] for p in plan.get('technical_replacements',[])}
    candidates=json.loads((OUT/'source_candidates.json').read_text(encoding='utf-8'))
    return next((dict(p) for p in candidates if p['expected_sha256'] not in used),None)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,choices=range(1,17),default=6,
        help='Concurrent streamed downloads; parsing remains limited to two workers')
    args=parser.parse_args();freeze_policy();guard()
    started=time.monotonic()
    while True:
        plan=json.loads((OUT/'demo_sources.json').read_text(encoding='utf-8'))
        items=plan['demos']
        if len(items)!=30 or plan['target_demo_count']!=100:raise ValueError('Wrong collection')
        remaining=sum(max(0,i['expected_bytes']-next((p.stat().st_size for p in
            [ROOT/'demos'/i['filename'],(ROOT/'demos'/i['filename']).with_suffix('.dem.part')] if p.exists()),0)) for i in items)
        if shutil.disk_usage(ROOT).free<remaining+MIN_FREE:
            raise RuntimeError('Insufficient disk for current source plan and3GiB reserve')
        results=[]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            reserve=reserve_to_prefetch(plan)
            if reserve is not None:
                target=ROOT/'demos'/reserve['filename']
                reserve_got=next((p.stat().st_size for p in [target,target.with_suffix('.dem.part')] if p.exists()),0)
                if shutil.disk_usage(ROOT).free<remaining+reserve['expected_bytes']-reserve_got+MIN_FREE:
                    reserve=None
            prefetched=pool.submit(download,reserve) if reserve is not None else None
            if prefetched is not None:print('PREFETCH BYTES ONLY '+reserve['filename'],flush=True)
            tasks={pool.submit(quality_and_cache,slot,item):slot for slot,item in enumerate(items)}
            try:
                for future in as_completed(tasks):
                    results.append(future.result())
                    write_json(OUT/'download_progress.json',{'status':'downloading_and_quality_check',
                        'source_manifest_sha256':sha(OUT/'demo_sources.json'),'checked_this_wave':len(results),
                        'accepted_this_wave':sum(r['status']=='accepted' for r in results),
                        'technical_rejections_this_wave':sum(r['status']!='accepted' for r in results),
                        'elapsed_seconds':round(time.monotonic()-started),'free_GiB':shutil.disk_usage(ROOT).free/2**30})
                if prefetched is not None:prefetched.result()
            except BaseException:
                ABORT.set();raise
        rejections=[r for r in results if r['status']=='rejected_technical']
        if not rejections:break
        revised=replace_rejections(rejections)
        print(f"FROZEN REPLACEMENT REVISION {revised['collection_revision']} {len(rejections)} sources",flush=True)
    write_json(OUT/'download_progress.json',{'status':'downloaded_verified_quality_passed',
        'source_manifest_sha256':sha(OUT/'demo_sources.json'),'accepted':30,
        'elapsed_seconds':round(time.monotonic()-started),'free_GiB':shutil.disk_usage(ROOT).free/2**30})
    print('ALL30 SOURCES SHA VERIFIED, TECHNICALLY VALID, POSITION CACHED',flush=True)


if __name__=='__main__':main()
