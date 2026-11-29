"""Verify exported Stage-225 data and recompute its complete source statistics."""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
import re
import sys
import numpy as np
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO/'tools'),str(REPO/'tracking')]
import stage225_state_feedback as run
from review_stage224_results import scalar,compare,digest


def review(path):
    raw = path.read_bytes();bits = re.split(rb'\r?\n===== ([^\r\n]+) =====\r?\n',raw)
    parts = {bits[i].decode():bits[i+1] for i in range(1,len(bits),2)}
    assert len(parts)==14 and not bits[0].strip()
    d,p = [json.loads(parts[n]) for n in ('stage225_decision.json','manifest.json')]
    for v in (d,p):assert run.old.sealed({k:w for k,w in v.items() if k!='fingerprint'})==v
    assert d['schema']==p['schema']==run.c.SCHEMA and d['status']=='REVIEW_TRAINING_STATE_FEEDBACK'
    assert d['plan_fingerprint']==p['fingerprint']
    assert (d['source_groups'],d['new_training_updates'],d['full_evaluation_trajectories'],d['confirmation_groups_opened'])==(38,0,342,0)
    tables = {}
    for name,sha in d['table_sha256'].items():
        assert digest(parts[name])==sha,name
        tables[name.removeprefix('stage225_').removesuffix('.csv')] = [{k:scalar(v) for k,v in r.items()} for r in csv.DictReader(io.StringIO(parts[name].decode()))]
    assert set(tables)==set(run.c.TABLES)
    code = dict(exact=[],lf_only=[],different=[])
    for name,sha in p['code_sha256'].items():
        data = (REPO/name).read_bytes()
        category = 'exact' if digest(data)==sha else ('lf_only' if digest(data.replace(b'\r\n',b'\n'))==sha else 'different')
        code[category].append(name)
    assert not code['different'],code['different']
    assert run.file_hash(run.PROTOCOL)==p['protocol_sha256']
    binding = p['runtime_binding']
    assert run.hardware.bind_runtime(binding['source_runtime'],p['runtime'],binding['bound_runtime'])==binding
    sources = {207:run.c.source207.source207(run.DEFAULT207),208:run.c.source208.source208(run.DEFAULT208),212:run.c.source212(run.DEFAULT212)}
    for k,(_,sp,_) in sources.items():
        assert p['sources'][str(k)]['decision']==sources[k][0]['fingerprint']
        assert p['sources'][str(k)]['bundle_sha256']==run.file_hash(getattr(run,'DEFAULT'+str(k)))
        assert all(p[n]==sp[n] for n in ('entries','folds'))
    assert binding['source_runtime']==sources[212][1]['runtime']
    specs = {r['group']:r for r in p['entries']};folds = {f['fold']:f for f in p['folds']}
    scope = tables['model_scope'];assert len(scope)==8
    scope_idx = {(r['fold'],r['seed'],r['training_origin']):r for r in scope};assert len(scope_idx)==8
    for key,r in scope_idx.items():
        assert r['new_training_updates']==0 and r['trainable_parameters']==147456 and r['both_feedback_modes_same_weights']
        for stage in (207,208):
            sr = next(v for v in sources[stage][2]['scope_summary'] if int(v['fold'])==key[0] and int(v['seed'])==key[1]
                      and v['training_condition']==key[2] and v['arm']=='matched_spatial')
            for field in ('state_sha256','initial_sha256','draws_sha256'):assert r[field]==sr[field]
        rel = f"conditions/{key[2]}/training/f{key[0]}__s{key[1]}__matched_spatial.pt"
        assert r['source_file_sha256']==sources[208][0]['artifact_sha256'][rel]
    for f in folds:
        for s in run.c.SEEDS:
            a,b = [scope_idx[f,s,o] for o in run.c.ORIGINS]
            assert all(a[k]==b[k] for k in ('initial_sha256','draws_sha256','trainable_parameters'))
    rows = tables['seed_video_summary'];keys = {(r['group'],r['arm'],r['seed']) for r in rows}
    assert len(keys)==len(rows)==342
    for r in rows:
        assert r['sequence']==specs[r['group']]['sequence'] and r['group'] in folds[r['fold']]['held']
        assert r['seed'] in ([0] if r['arm']=='native' else run.c.SEEDS)
        assert 0<=r['auc']<=100 and 0<=r['mean_iou']<=1
    summaries,pairs,factors,seeds = run.c.summarize(rows)
    errors = {n:compare(a,tables[n],keys) for n,a,keys in (
        ('policy_summary',summaries,('arm',)),('paired',pairs,('contrast','metric')),
        ('factor_summary',factors,('contrast','metric')),('seed_summary',seeds,('arm','seed')))}
    compare([r for r in pairs if r['primary']],d['primary'],('contrast','metric'))
    # Verify already published cells independently from source video tables.
    historical = []
    for r in rows:
        a = r['arm']
        if a=='native_pair__nn':continue
        stage = 212 if a=='own_pair__nn' else 208
        source_arm = 'nn' if stage==212 else ('native' if a=='native' else a.split('__')[0]+'__matched_spatial')
        sr = next(v for v in sources[stage][2]['seed_video_summary'] if v['group']==r['group'] and v['arm']==source_arm and int(v['seed'])==r['seed'])
        for m in run.c.protocol.METRICS:
            if m!='median_pipeline_ms':assert r[m]==scalar(sr[m]),(a,r['group'],m)
        historical.append((a,r['group'],r['seed']))
    assert len(historical)==266
    assert len(tables['smoke'])==18 and all(r['exact'] and r['timing_excluded'] for r in tables['smoke'])
    assert len(tables['control_replay'])==168 and all(r['native_state_exact'] for r in tables['control_replay'])
    assert len(tables['source_replay'])==294 and all(r['exact'] for r in tables['source_replay'])
    calls = tables['calls'];assert len(calls)==342
    seq_frames = {}
    for r in calls:
        n = r['frames'];a = r['arm']
        assert r['block_calls']==n*(7 if a=='native' else 8) and r['head_calls']==n*(1 if a=='native' else 2)
        assert r['crop_calls']==r['selector_calls']==n
        if r['sequence'] in seq_frames:assert seq_frames[r['sequence']]==n
        seq_frames[r['sequence']] = n
        layers = [v for v in tables['routing'] if all(v[k]==r[k] for k in ('sequence','arm','seed'))]
        assert sorted(v['layer'] for v in layers)==list(range(7,13)) and sum(v['frames'] for v in layers)==n
    assert len(tables['routing'])==2052 and sum(seq_frames.values())==40517
    protection = {a:dict(introduced_failure_sources=sorted({r['group'] for r in rows if r['arm']==a and r['introduced_failure']}),
        missed_native_recovery_seed_records=sum(r['missed_native_recoveries'] for r in rows if r['arm']==a),
        missed_matched_recovery_seed_records=sum(r['missed_matched_recoveries'] for r in rows if r['arm']==a),
        missed_native_sources=sorted({r['group'] for r in rows if r['arm']==a and r['missed_native_recoveries']>0})) for a in run.c.CELLS}
    idx = {(a,g):float(np.mean([r['auc'] for r in rows if r['arm']==a and r['group']==g])) for a in run.c.ARMS for g in specs}
    contributions = sorted([dict(group=g,interaction=(idx['own_pair__mm',g]-idx['native_pair__mm',g])-(idx['own_pair__nn',g]-idx['native_pair__nn',g]),
        primary=idx['own_pair__nn',g]-idx['native_pair__nn',g],native_nn_minus_native=idx['native_pair__nn',g]-idx['native',g]) for g in specs],key=lambda r:r['interaction'])
    return dict(date='2026-11-29',schema='stage225_review_v1',bundle_sha256=digest(raw),bundle_bytes=len(raw),plan=p['fingerprint'],decision=d['fingerprint'],
        row_counts={n:len(v) for n,v in tables.items()},table_hashes_verified=12,json_fingerprints_verified=True,code=code,protocol_hash_verified=True,
        sources_and_model_scope_verified=True,historical_video_summaries_exact=266,derived_max_abs_errors=errors,
        primary=d['primary'][0],auc_paired=[r for r in pairs if r['metric']=='auc'],auc_factors=[r for r in factors if r['metric']=='auc'],
        policy_summary=summaries,seed_summary=seeds,protection=protection,source_contributions=contributions,
        call_totals={k:sum(r[k] for r in calls) for k in ('frames','block_calls','head_calls','crop_calls','selector_calls')},
        routing_frames_by_layer=dict(Counter({layer:sum(r['frames'] for r in tables['routing'] if r['layer']==layer) for layer in range(7,13)})),
        referenced_internal_files=len(d['artifact_sha256']),execution=tables['execution'],
        limitations=['PT/NPZ/receipt data not supplied; raw arrays, models and GPU execution are server reports, not independently rerun.',
            'Nominal bootstrap on repeatedly used development sources; no independent confirmation or preregistered equivalence margin.',
            'No training added; conditional interaction does not uniquely identify a long-term credit assignment or error-correction mechanism.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__);parser.add_argument('bundle',type=Path);parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args();report = review(args.bundle);args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('bundle_sha256','row_counts','derived_max_abs_errors','call_totals','routing_frames_by_layer','protection','referenced_internal_files')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
