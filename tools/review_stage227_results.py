"""Recompute frozen confirmation, checking four-model aggregation and provenance."""
import argparse
import csv
import io
import json
from pathlib import Path
import re
import sys
REPO=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(REPO/'tools'),str(REPO/'tracking')]
import stage227_confirmation as run
from review_stage224_results import scalar,compare,digest


def review(path):
    raw=path.read_bytes();bits=re.split(rb'\r?\n===== ([^\r\n]+) =====\r?\n',raw)
    parts={bits[i].decode():bits[i+1] for i in range(1,len(bits),2)}
    assert len(parts)==15 and not bits[0].strip()
    d,p=[json.loads(parts[n]) for n in ('stage227_decision.json','manifest.json')]
    for v in (d,p):assert run.old.sealed({k:w for k,w in v.items() if k!='fingerprint'})==v
    assert d['schema']==p['schema']==run.SCHEMA and d['status']=='REVIEW_FROZEN_CONFIRMATION' and d['plan_fingerprint']==p['fingerprint']
    assert (d['new_training_updates'],d['source_groups'],d['model_count'],d['full_trajectories'],d['confirmation_groups_opened'])==(0,28,8,252,28)
    tables={}
    for n,h in d['table_sha256'].items():
        assert digest(parts[n])==h,n
        tables[n.removeprefix('stage227_').removesuffix('.csv')]=[{k:scalar(v) for k,v in r.items()} for r in csv.DictReader(io.StringIO(parts[n].decode()))]
    assert set(tables)==set(run.TABLES)
    code=dict(exact=[],lf_only=[],different=[])
    for n,h in p['code_sha256'].items():
        b=(REPO/n).read_bytes();category='exact' if digest(b)==h else ('lf_only' if digest(b.replace(b'\r\n',b'\n'))==h else 'different');code[category].append(n)
    assert not code['different'],code['different']
    assert run.file_hash(run.PROTOCOL)==p['protocol_sha256']
    source=run.source226(run.DEFAULT226);sd,sp,st=source
    assert p['source226']==sd['fingerprint'] and p['source226_bundle_sha256']==run.SHA226
    roster=run.read_roster(run.ROSTER,sp['entries']);assert roster['fingerprint']==p['roster']
    binding=p['runtime_binding'];assert run.source.previous.hardware.bind_runtime(binding['source_runtime'],p['runtime'],binding['bound_runtime'])==binding
    assert binding['source_runtime']==sp['runtime'] and p['training_folds']==sp['folds']
    assert p['design']['new_training_updates']==0 and p['design']['noninferiority_margin_auc']==.1
    assert not p['design']['external_dataset'] and not p['design']['pretraining_overlap_verified']
    commitment=run.old.sealed(dict(schema=run.SCHEMA,source226=sd['fingerprint'],roster=roster['fingerprint'],code_sha256=p['code_sha256'],protocol_sha256=p['protocol_sha256'],
        model_policy='all 2 folds x 2 seeds per position, no selection, no ensemble',noninferiority_margin_auc=.1))
    assert commitment['fingerprint']==p['commitment']
    specs={e['group']:e for e in p['entries']};assert len(specs)==len(p['entries'])==28
    for e,r in zip(p['entries'],roster['sequences']):
        assert e['group']==r['source_group_proxy'] and e['sequence']==r['sequence'] and len(e['frames'])==r['frames']
        assert e['tracked_frames']==len(e['frames'])-1
        assert run.frame_number(e['frames'][0]['file'])==r['first_image'] and run.frame_number(e['frames'][-1]['file'])==r['last_image']
        assert all(v['file'].startswith('sequences/'+e['sequence']+'/') and re.fullmatch('[0-9a-f]{64}',v['sha256']) for v in e['frames'])
        assert e['annotation']=='annotations/'+e['sequence']+'.txt'
        rr=next(v for v in tables['roster'] if v['group']==e['group'])
        assert rr['frames']==len(e['frames']) and rr['annotation_sha256']==e['annotation_sha256'] and rr['source_group_holdout']
    assert sum(e['tracked_frames'] for e in specs.values())==21075
    scopes=tables['model_scope'];assert len({(r['position'],r['model_fold'],r['seed']) for r in scopes})==len(scopes)==8
    for r in scopes:
        sr=next(v for v in st['scope'] if v['position']==r['position'] and int(v['fold'])==r['model_fold'] and int(v['seed'])==r['seed'])
        assert r['state_sha256']==sr['state_sha256'] and r['new_training_updates']==0
        assert r['training_fit_groups']==sr['fit_groups'] and r['training_held_groups']==sr['held_groups']
        assert not set(r['training_fit_groups'].split('|'))&set(specs)
        rel=f'{r["position"]}/training/f{r["model_fold"]}__s{r["seed"]}__matched_spatial.pt'
        assert r['source_file_sha256']==sd['artifact_sha256'][rel]
    rows=tables['seed_video'];assert len({(r['group'],r['arm'],r['model_fold'],r['seed']) for r in rows})==len(rows)==252
    expected_models={('native',-1,0)}|{(pos,f,s) for pos in ('pre','post') for f in (0,1) for s in run.SEEDS}
    assert {(r['group'],r['arm'],r['model_fold'],r['seed']) for r in rows}=={(g,*m) for g in specs for m in expected_models}
    for r in rows:
        assert r['sequence']==specs[r['group']]['sequence'] and 0<=r['auc']<=100 and 0<=r['mean_iou']<=1
    grouped,summaries,pairs,models=run.summarize(rows)
    errors={n:compare(a,tables[n],keys) for n,a,keys in (
        ('group_metrics',grouped,('arm','group')),('policy_summary',summaries,('arm',)),
        ('paired',pairs,('contrast','metric')),('model_summary',models,('arm','model_fold','seed')))}
    primary=next(r for r in pairs if r['primary']);compare([primary],[d['primary']],('contrast','metric'))
    retention=next(r for r in pairs if r['contrast']=='post_minus_pre' and r['metric']=='auc')
    assert d['post_gain_nominal_ci_positive']==(primary['ci_low']>0)
    assert d['post_vs_pre_noninferior']==(retention['ci_low']>-.1)
    assert len(tables['identity'])==2 and all(r['zero_pre_exact'] and r['zero_post_exact'] for r in tables['identity'])
    assert len(tables['smoke'])==18 and all(r['exact'] for r in tables['smoke'])
    assert len(tables['control_replay'])==288 and all(r['native_chain_exact'] for r in tables['control_replay'])
    calls=tables['calls'];assert len(calls)==252
    assert {(r['sequence'],r['position'],r['model_fold'],r['seed']) for r in calls}=={(e['sequence'],*m) for e in specs.values() for m in expected_models}
    for r in calls:
        g=next(g for g,e in specs.items() if e['sequence']==r['sequence']);n=specs[g]['tracked_frames'];pos=r['position']
        assert r['frames']==n and r['block_calls']==n*(8 if pos=='pre' else 7)
        assert r['head_calls']==n*(1 if pos=='native' else 2) and r['crop_calls']==r['selector_calls']==n
    events=tables['recovery_events'];event_keys=('sequence','position','model_fold','seed','reference','reference_fold','reference_seed','recovery_frame')
    assert len({tuple(r[k] for k in event_keys) for r in events})==len(events)
    for r in rows:
        ee=[v for v in events if v['sequence']==r['sequence'] and v['position']==r['arm'] and v['model_fold']==r['model_fold'] and v['seed']==r['seed']]
        assert sum(not v['retained'] for v in ee if v['reference']=='native')==r['missed_native_recoveries']
        assert sum(not v['retained'] for v in ee if v['reference']=='pre')/(4 if r['arm']=='native' else 1)==r['missed_pre_recoveries']
    def lost(pos):return {(r['sequence'],r['model_fold'],r['seed'],r['recovery_frame']) for r in events if r['position']==pos and r['reference']=='native' and not r['retained']}
    recovered=lost('pre')-lost('post');newlost=lost('post')-lost('pre')
    model_deltas=[]
    baseline=next(r['auc'] for r in models if r['arm']=='native')
    for f in (0,1):
        for s in run.SEEDS:
            pre=next(r['auc'] for r in models if (r['arm'],r['model_fold'],r['seed'])==('pre',f,s))
            post=next(r['auc'] for r in models if (r['arm'],r['model_fold'],r['seed'])==('post',f,s))
            model_deltas.append(dict(model_fold=f,seed=s,post_minus_native=post-baseline,post_minus_pre=post-pre))
    return dict(date='2026-11-30',schema='stage227_review_v1',bundle_sha256=digest(raw),bundle_bytes=len(raw),plan=p['fingerprint'],decision=d['fingerprint'],
        code=code,table_hashes_verified=13,json_fingerprints_verified=True,protocol_hash_verified=True,frozen_model_scope_verified=True,confirmation_roster_disjoint_verified=True,
        declared_commitment_fingerprint_verified=True,raw_image_hashes_declared=21103,exposure_status='CONFIRMATION_USED_NO_LONGER_UNSEEN',
        row_counts={n:len(v) for n,v in tables.items()},derived_max_abs_errors=errors,primary=primary,policy_summary=summaries,
        auc_paired=[r for r in pairs if r['metric']=='auc'],model_summary=models,model_deltas=model_deltas,
        recovery_counts={pos:dict(lost_native_model_records=len(lost(pos)),lost_pre_model_records=sum(not r['retained'] for r in events if r['position']==pos and r['reference']=='pre')) for pos in ('pre','post')},
        newly_lost_native_model_records=[list(r) for r in sorted(newlost)],recovered_native_model_records=[list(r) for r in sorted(recovered)],lost_events=[r for r in events if not r['retained']],
        call_totals={k:sum(r[k] for r in calls) for k in ('frames','block_calls','head_calls','crop_calls','selector_calls')},
        referenced_internal_files=len(d['artifact_sha256']),execution=tables['execution'],
        limitations=['Only TXT supplied: physical model/image/NPZ/receipt files, exposure-ledger content and execution chronology not independently replayed.',
            'Confirmation is disjoint from the documented 38 development groups, within VisDrone; prior unrecorded use and pretrained checkpoint overlap not independently verified.',
            'Four fixed model metrics are averaged within each source; no deployed four-model ensemble and no new full-development final model.',
            'Supporting intervals nominal; no new isolated timing measurement in this experiment; no retuning on these now exposed sources.'])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('bundle',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();r=review(args.bundle);args.output.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:r[k] for k in ('bundle_sha256','row_counts','derived_max_abs_errors','model_deltas','recovery_counts','newly_lost_native_model_records','call_totals','referenced_internal_files')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
