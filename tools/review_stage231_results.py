"""Review source-isolated selectability diagnostic and exploratory transfer."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
REPO=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(REPO/'tools'),str(REPO/'tracking')]
import stage231_selectability as run
from review_stage230_results import parse
from review_stage224_results import compare,digest


def review(path,development_bundle=None):
    raw,d,p,t=parse(path,'stage231');cohort=p['cohort'];dev=cohort=='dev'
    assert cohort in ('dev','uav123') and d['cohort']==cohort and d['schema']==p['schema']==run.SCHEMA
    assert d['status']=='REVIEW_SELECTABILITY_DIAGNOSTIC' and d['plan_fingerprint']==p['fingerprint'] and d['probe_runs']==4
    assert d['exploratory']==(not dev) and set(t)==set(run.TABLES)
    assert p['features']==list(run.c.FEATURES) and p['ridge']==run.c.RIDGE
    code=dict(exact=[],lf_only=[],different=[])
    for name,sha in p['code_sha256'].items():
        b=(REPO/name).read_bytes();category='exact' if digest(b)==sha else ('lf_only' if digest(b.replace(b'\r\n',b'\n'))==sha else 'different');code[category].append(name)
    assert not code['different'],code['different']
    assert run.file_hash(run.PROTOCOL)==p['protocol_sha256']
    _,sd,sp,st=parse(run.BUNDLES[cohort],'stage230')
    assert p['source230']==sd['fingerprint'] and p['source226']==sp['source226']
    assert p['entries']==sp['entries'] and p['folds']==sp['folds']
    binding=p['runtime_binding'];assert binding['source_runtime']==sp['runtime']
    assert run.source.previous.hardware.bind_runtime(binding['source_runtime'],p['runtime'],binding['bound_runtime'])==binding
    scopes=t['probe_scope'];assert len(scopes)==4
    assert {(r['model_fold'],r['seed']) for r in scopes}=={(f,s) for f in (0,1) for s in run.source.SEEDS}
    if not dev:
        assert development_bundle is not None,'Need reviewed development bundle to bind target probes'
        _,dd,dp,dt=parse(development_bundle,'stage231')
        assert dp['cohort']=='dev' and dp['source226']==p['source226'] and p['probe_source']==dd['fingerprint']
        assert dp['features']==p['features'] and dp['ridge']==p['ridge']
    else:assert p['probe_source'] is None
    dev_specs=sp['entries'] if dev else dp['entries']
    for r in scopes:
        fold=next(f for f in p['folds'] if f['fold']==r['model_fold'])
        assert r['fit_groups'].split('|')==fold['fit'] and r['held_groups'].split('|')==fold['held']
        assert len(fold['fit'])==len(fold['held'])==19 and not set(fold['fit'])&set(fold['held'])
        assert r['fit_frames']==sum(e['tracked_frames'] for e in dev_specs if e['group'] in fold['fit'])
        assert r['fit_targets_in_sample_for_frozen_adapter'] and r['probe_evaluation_source_disjoint'] and not r['held_or_uav_labels_used_for_fit']
        assert r['ridge']==.001 and r['fit_best_action'] in (0,1,2)
        rel=f'probes/f{r["model_fold"]}__s{r["seed"]}.npz';assert r['state_sha256']==d['artifact_sha256'][rel]
        if not dev:
            rr=next(v for v in dt['probe_scope'] if (v['model_fold'],v['seed'])==(r['model_fold'],r['seed']))
            for k in r:
                if k!='state_sha256':assert r[k]==rr[k],k
    expected=set();dummy={(f,s,'post'):None for f in (0,1) for s in run.source.SEEDS}
    for e in p['entries']:
        expected.update((e['sequence'],'native' if a=='native' else a,f,s) for a,f,s,m in run.prior.jobs(sp,e,dummy))
    replay=t['source_replay'];assert len(replay)==len(expected)==(190 if dev else 1107)
    # prior.jobs uses full/half, same endpoint names used by the probe.
    assert {(r['sequence'],r['arm'],r['model_fold'],r['seed']) for r in replay}==expected and all(r['exact'] for r in replay)
    rows=t['seed_video'];specs={e['sequence']:e for e in p['entries']}
    constants=0
    for r in rows:
        assert r['group']==specs[r['sequence']]['group'] and 0<=r['auc']<=100 and 0<=r['trigger_fraction']<=1
        e=specs[r['sequence']];n=e['tracked_frames'] if dev else len(e['frames'])-1
        assert abs(r['official_style_auc']-(r['auc']*n+100*20/21)/(n+1))<1e-12
        if r['arm'] in ('native','half','full'):
            rr=next(v for v in st['seed_video'] if (v['sequence'],v['arm'],v['model_fold'],v['seed'])==(r['sequence'],r['arm'],r['model_fold'],r['seed']))
            for k in run.c.transfer.METRICS:assert abs(r[k]-rr[k])<1e-12,k
            assert r['trigger_fraction']==(0 if r['arm']=='native' else 1);constants+=1
    row_index={(r['sequence'],r['arm'],r['model_fold'],r['seed']):r for r in rows}
    for r in rows:
        if r['arm']=='native':continue
        seq,f,s=r['sequence'],r['model_fold'],r['seed']
        if r['arm']=='fit_best':
            a=next(v['fit_best_action'] for v in scopes if (v['model_fold'],v['seed'])==(f,s))
            key=(seq,'native',-1,0) if a==0 else (seq,'half' if a==1 else 'full',f,s)
            for k in run.c.METRICS:assert abs(r[k]-row_index[key][k])<1e-12
        if r['arm']=='probe':assert r['trigger_fraction']==row_index[seq,'shuffled',f,s]['trigger_fraction']
        if r['arm']=='oracle':
            assert r['native_good_frame_loss']==0
            for key in [(seq,'native',-1,0),(seq,'half',f,s),(seq,'full',f,s)]:assert r['auc']+1e-12>=row_index[key]['auc']
    calculated=run.c.summarize(rows,p);names=('source_model','group_metrics','summary','paired','sequence_equal')
    keys=(('arm','model_fold','seed','group'),('arm','group'),('arm',),('contrast','metric'),('arm',))
    errors={n:compare(v,t[n],k) for n,v,k in zip(names,calculated,keys)}
    pairs=calculated[3];primary=next(r for r in pairs if r['primary']);compare([primary],[d['primary']],('contrast','metric'))
    assert d['probe_beats_fit_best_nominal_ci']==(primary['ci_low']>0)
    ex=t['execution'];assert len(ex)==1
    expected_execution=dict(cohort=cohort,sequences=38 if dev else 123,source_groups=38 if dev else 91,probe_training_runs=4 if dev else 0,
        new_adapter_training_updates=0,new_native_trajectories=38 if dev else 123,new_fit_adapter_trajectories=152 if dev else 0,workers=1,offline=True,exploratory=not dev)
    for k,v in expected_execution.items():assert ex[0][k]==v,k
    return dict(date='2026-11-30',schema='stage231_review_v1',cohort=cohort,bundle_bytes=len(raw),bundle_sha256=digest(raw),plan=p['fingerprint'],decision=d['fingerprint'],
        table_hashes_verified=9,code=code,frozen_protocol_features_ridge_verified=True,source230_roster_and_folds_verified=True,
        declared_fit_held_source_separation_verified=True,declared_target_probe_source_verified=not dev,
        row_counts={n:len(v) for n,v in t.items()},historical_constant_rows_exact=constants,derived_max_abs_errors=errors,
        primary=primary,auc_paired=[r for r in pairs if r['metric']=='auc'],summary=calculated[2],sequence_equal=calculated[4],probe_scope=scopes,
        execution=ex,referenced_internal_files=len(d['artifact_sha256']),limitations=[
            'Only TXT supplied. Actual response arrays, fitted coefficients/normalizers, action NPZ and GT/PT/receipt contents were not independently replayed.',
            'Target probe source decision and scope/threshold/best action match development; exact coefficient equality and per-frame shuffled counts rely on server code/receipt reports, not independently inspected arrays.',
            'GT oracle is an offline upper bound; shuffled policy uses entire action sequence. Neither is deployable. Trigger rate is not measured latency or a minimal required budget.',
            'Repeated development data and exploratory UAV123; 91 path proxies not proven independent recordings. Results limit these four features and linear probe only.'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('bundle',type=Path);p.add_argument('--development-bundle',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=review(a.bundle,a.development_bundle);a.output.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:r[k] for k in ('cohort','bundle_sha256','row_counts','derived_max_abs_errors','primary','referenced_internal_files')},indent=2))


if __name__=='__main__':main()
