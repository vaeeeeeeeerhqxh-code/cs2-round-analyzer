"""Freeze 30 new Mirage sources and 20/10 roles without reading target labels."""

import hashlib
import json
from pathlib import Path

import pandas as pd

from project_paths import ROOT
BASE = ROOT / "data/position_dataset_70"
OUT = ROOT / "data/position_dataset_100"
REVISION = "94405b3cb7107293555141bce9b02a3f7b988809"


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    candidate_path=ROOT/'report_work/collection100/eligible.json'
    catalogue=json.loads(candidate_path.read_text(encoding='utf-8'))
    previous=json.loads((BASE/'position_demos.json').read_text(encoding='utf-8'))
    previous_sources=json.loads((BASE/'demo_sources.json').read_text(encoding='utf-8'))
    assert previous_sources['revision']==REVISION and len(previous)==70
    original=pd.read_parquet(ROOT/'data/cs2-round-states.parquet',columns=['demo_filename','demo_sha256'])
    excluded_hashes=set(original.demo_sha256)|{p['sha256'] for p in previous}
    # The early271 filenames do not consistently carry match IDs. Reject aliases
    # there conservatively; later collections are identified by SHA + match ID.
    # Repeated teams/map basenames in genuinely different matches are allowed.
    excluded_names=set(original.demo_filename)
    known_ids=set()
    for name in ['data/demo_sources.json','data/position_dataset_50/demo_sources.json','data/position_dataset_70/demo_sources.json']:
        source=json.loads((ROOT/name).read_text(encoding='utf-8'))
        for item in source['demos']:
            if item.get('match_id'): known_ids.add(int(item['match_id']))
    eligible=[]
    for item in catalogue:
        meta=item.get('meta',{})
        path=item['path']; filename=Path(path).name
        digest=item.get('lfs',{}).get('oid')
        match_id=int(meta['match_id'])
        if (not filename.endswith('-mirage.dem') or len(str(digest))!=64 or
            int(meta.get('stars',0))<3 or digest in excluded_hashes or filename in excluded_names or match_id in known_ids):
            continue
        eligible.append({'match_id':match_id,'filename':f'{match_id}__{filename}','original_filename':filename,
                         'source_path':path,'url':f"{previous_sources['mirror_url']}/resolve/{REVISION}/{path}",
                         'source':'Pinned Chimera mirror of HLTV tournament recording',
                         'expected_bytes':int(item['size']),'expected_sha256':digest,
                         'team1':meta.get('team1'),'team2':meta.get('team2'),'event':meta.get('event'),
                         'match_stars':int(meta['stars']),
                         'hltv_url':f"https://www.hltv.org/matches/{match_id}/{meta.get('slug','')}"})
    eligible.sort(key=lambda p:(-p['match_stars'],-p['match_id'],p['source_path']))
    unique=[]; seen_hash=set();seen_match=set()
    for item in eligible:
        if item['expected_sha256'] in seen_hash or item['match_id'] in seen_match: continue
        seen_hash.add(item['expected_sha256']);seen_match.add(item['match_id']);unique.append(item)
    if len(unique)<30: raise ValueError(f'Only {len(unique)} eligible unique matches')
    chosen=[dict(i) for i in unique[:30]]
    ranked=sorted(chosen,key=lambda p:hashlib.sha256(str(p['match_id']).encode()).hexdigest())
    holdout={p['expected_sha256'] for p in ranked[:10]}
    for item in chosen:
        item['split']='holdout' if item['expected_sha256'] in holdout else 'train'
        item['cohort']='fresh_holdout_100' if item['split']=='holdout' else 'expansion_100_train'
    plan={k:previous_sources[k] for k in ['dataset','revision','provenance_url','mirror_url','metadata_license','license_note']}
    plan.update({'schema_version':1,'base_dataset':'data/position_dataset_70','previous_collection_demo_count':70,
                 'target_demo_count':100,'new_demo_count':30,'new_train_demo_count':20,'fresh_holdout_demo_count':10,
                 'selection':'Mirage; stars >=3; exclude original271 names/hashes and prior70 hashes/match IDs; new filenames have match-ID prefix; unique SHA/match IDs; sorted stars descending, numeric match_id descending, path ascending; no targets or predictions used.',
                 'split_policy':'Before decoding or viewing labels: lexicographically smallest SHA256(str(match_id)) ten new matches are sealed fresh_holdout_100; other twenty expansion_100_train. Prior56train/9test/5reusedholdout unchanged.',
                 'holdout_policy':'No training, preprocessing fitting, hyperparameter selection or UI forecasts on fresh_holdout_100. Freeze models first; evaluate once in a separate later step.',
                 'previous_roles':{'train':56,'test':9,'holdout':5},'target_roles':{'train':76,'test':9,'holdout':15},
                 'candidate_catalogue_sha256':sha(candidate_path),
                 'metadata_catalogue_sha256':sha(ROOT/'report_work/collection100/processed_manifest.jsonl'),
                 'pinned_tree_sha256':sha(ROOT/'report_work/collection100/tree.json'),
                 'eligible_candidates':len(unique),'new_download_bytes':sum(p['expected_bytes'] for p in chosen),
                 'demos':chosen})
    OUT.mkdir(exist_ok=True,parents=True)
    target=OUT/'demo_sources.json'
    if target.exists() and json.loads(target.read_text(encoding='utf-8'))!=plan:
        raise ValueError('Frozen selection exists and differs; no overwrite permitted')
    target.write_text(json.dumps(plan,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    (OUT/'source_candidates.json').write_text(json.dumps(unique,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({'eligible':len(unique),'selected':len(chosen),'roles':{'train':20,'fresh_holdout':10},
                      'download_GiB':plan['new_download_bytes']/2**30,'plan_sha256':sha(target)},indent=2),flush=True)


if __name__=='__main__': main()
