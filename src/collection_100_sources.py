"""Technical source replacements; never select on labels or model quality."""
import json
import hashlib
import time
from datetime import datetime, timezone
from prepare_collection_100 import ROOT, OUT, sha


def replace_with_retry(source, target):
    """Keep atomic replacement while tolerating brief Windows reader/AV locks."""
    for attempt in range(10):
        try:
            source.replace(target)
            return
        except PermissionError:
            if attempt==9:raise
            time.sleep(min(0.05*2**attempt,0.4))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    replace_with_retry(temporary,path)


def freeze_policy():
    path=OUT/'replacement_policy.json'
    policy={
        'schema_version':1,
        'original_plan_sha256':'9792fd63c1e417cfa8e644e3406259a1071ce1562406060eaad4674b14aaacee',
        'policy':'Technical rejection only: wrong map, no complete non-knife rounds with observed outcome boundaries, parser error, or no complete ten-player position frames. Never reject based on labels, predictions, class balance or model metrics.',
        'ordering':'Process each download wave; apply its rejections in original slot order. Replace each rejected source with the first unused source_candidates entry, frozen in stars-desc/match-ID-desc/path-asc order. Replacement retains original slot split and cohort. Freeze revised manifest before decoding replacement.',
        'retention':'Archive every previous manifest and technical reason/header/source SHA. Preserve old files and models. Fresh holdout remains sealed.',
        'candidate_sha256':sha(OUT/'source_candidates.json'),
    }
    if path.exists() and json.loads(path.read_text(encoding='utf-8'))!=policy:
        raise ValueError('Replacement policy differs from already frozen policy')
    if not path.exists():write_json(path,policy)
    return policy


def replace_rejections(rejections):
    policy=freeze_policy();manifest=OUT/'demo_sources.json'
    plan=json.loads(manifest.read_text(encoding='utf-8'))
    candidates=json.loads((OUT/'source_candidates.json').read_text(encoding='utf-8'))
    attempts=OUT/'collection_attempts';attempts.mkdir(exist_ok=True)
    revision=int(plan.get('collection_revision',0));old_digest=sha(manifest)
    archived=attempts/f'manifest_{revision:03d}_{old_digest}.json'
    if not archived.exists():archived.write_bytes(manifest.read_bytes())
    trace=list(plan.get('technical_replacements',[]))
    used={p['expected_sha256'] for p in plan['demos']}
    used|={p['rejected_source']['expected_sha256'] for p in trace}
    for rejection in sorted(rejections,key=lambda r:r['slot']):
        slot=rejection['slot'];old=plan['demos'][slot]
        if old['expected_sha256']!=rejection['source_sha256']:raise ValueError('Stale technical rejection')
        replacement=next((dict(p) for p in candidates if p['expected_sha256'] not in used),None)
        if replacement is None:raise RuntimeError('Frozen eligible replacement catalogue exhausted')
        replacement.update(split=old['split'],cohort=old['cohort'])
        trace.append({'slot':slot,'rejected_source':old,'replacement_source':replacement,
                      'quality_evidence':rejection,'previous_manifest_sha256':old_digest})
        used.add(replacement['expected_sha256']);plan['demos'][slot]=replacement
    plan.update(collection_revision=revision+1,original_plan_sha256=policy['original_plan_sha256'],
                replacement_policy_sha256=sha(OUT/'replacement_policy.json'),technical_replacements=trace,
                new_download_bytes=sum(p['expected_bytes'] for p in plan['demos']))
    write_json(manifest,plan)
    write_json(attempts/f'replacements_{revision+1:03d}.json',{
        'at_utc':datetime.now(timezone.utc).isoformat(),'new_manifest_sha256':sha(manifest),
        'rejections':rejections,'new_sources':[p['replacement_source']['filename'] for p in trace[-len(rejections):]]})
    return plan


def validate_source_plan():
    """Replay source selection and role inheritance without consulting labels."""
    policy=freeze_policy();manifest=OUT/'demo_sources.json'
    active=json.loads(manifest.read_text(encoding='utf-8'))
    digest=sha(manifest);original_digest=policy['original_plan_sha256']
    if digest==original_digest:
        original=active
    else:
        path=OUT/'collection_attempts'/f'manifest_000_{original_digest}.json'
        if not path.exists() or sha(path)!=original_digest:raise ValueError('Original frozen source plan missing or changed')
        original=json.loads(path.read_text(encoding='utf-8'))
        if active.get('replacement_policy_sha256')!=sha(OUT/'replacement_policy.json'):
            raise ValueError('Replacement policy hash changed')
    candidates=json.loads((OUT/'source_candidates.json').read_text(encoding='utf-8'))
    if sha(OUT/'source_candidates.json')!=policy['candidate_sha256']:raise ValueError('Frozen candidates changed')
    expected=original['demos']
    if len(expected)!=30:raise ValueError('Original source count changed')
    if [p['expected_sha256'] for p in expected]!=[p['expected_sha256'] for p in candidates[:30]]:
        raise ValueError('Original source order not deterministic first30')
    holdout={p['expected_sha256'] for p in sorted(expected,key=lambda p:hashlib.sha256(str(p['match_id']).encode()).hexdigest())[:10]}
    for item in expected:
        role='holdout' if item['expected_sha256'] in holdout else 'train'
        cohort='fresh_holdout_100' if role=='holdout' else 'expansion_100_train'
        if item['split']!=role or item['cohort']!=cohort:raise ValueError('Original roles changed')
    expected=[dict(p) for p in expected];used={p['expected_sha256'] for p in expected}
    for record in active.get('technical_replacements',[]):
        slot=record['slot'];old=expected[slot]
        if record['rejected_source']!=old:raise ValueError('Replacement rejected source does not match preceding plan')
        if record['quality_evidence']['source_sha256']!=old['expected_sha256'] or record['quality_evidence'].get('status')!='rejected_technical':
            raise ValueError('Replacement lacks technical rejection evidence')
        next_source=next((dict(p) for p in candidates if p['expected_sha256'] not in used),None)
        if next_source is None:raise ValueError('No deterministic reserve source')
        next_source.update(split=old['split'],cohort=old['cohort'])
        if record['replacement_source']!=next_source:raise ValueError('Replacement skipped frozen candidate order or changed role')
        expected[slot]=next_source;used.add(next_source['expected_sha256'])
    if expected!=active['demos']:raise ValueError('Active sources differ from audited chain')
    return {'original_source_manifest_sha256':original_digest,'final_source_manifest_sha256':digest,
            'replacement_policy_sha256':sha(OUT/'replacement_policy.json'),
            'technical_replacements':len(active.get('technical_replacements',[])),
            'preassigned_roles_and_candidate_order_preserved':True}
