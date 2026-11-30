"""Review both fixed-strength cohorts without merging exploratory and primary tests."""
import argparse
import csv
import io
import json
from pathlib import Path
import re
import sys
import numpy as np
REPO=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(REPO/'tools'),str(REPO/'tracking')]
import stage230_adapter_strength as run
from review_stage224_results import scalar,compare,digest


def parse(path,prefix):
    raw=Path(path).read_bytes();bits=re.split(rb'\r?\n===== ([^\r\n]+) =====\r?\n',raw)
    parts={bits[i].decode():bits[i+1] for i in range(1,len(bits),2)}
    d,p=[json.loads(parts[n]) for n in (prefix+'_decision.json','manifest.json')]
    for v in (d,p):assert run.old.sealed({k:w for k,w in v.items() if k!='fingerprint'})==v
    assert len(parts)==len(d['table_sha256'])+2 and len(bits)==2*len(parts)+1 and not bits[0].strip()
    tables={}
    for n,h in d['table_sha256'].items():
        assert digest(parts[n])==h,n
        tables[n.removeprefix(prefix+'_').removesuffix('.csv')]=[{k:scalar(v) for k,v in r.items()} for r in csv.DictReader(io.StringIO(parts[n].decode()))]
    return raw,d,p,tables


def review(path):
    raw,d,p,t=parse(path,'stage230');cohort=p['cohort'];dev=cohort=='dev'
    assert cohort in ('dev','uav123') and d['cohort']==cohort
    assert d['schema']==p['schema']==run.SCHEMA and d['status']=='REVIEW_FIXED_POST_STRENGTH'
    assert d['plan_fingerprint']==p['fingerprint'] and d['new_training_updates']==0
    assert d['full_trajectories']==(190 if dev else 1107) and set(t)==set(run.TABLES)
    assert p['design']==dict(strengths=[0,.5,1],new_training_updates=0,primary='half_minus_full_auc',exploratory=not dev)
    code=dict(exact=[],lf_only=[],different=[])
    for n,h in p['code_sha256'].items():
        b=(REPO/n).read_bytes();cat='exact' if digest(b)==h else ('lf_only' if digest(b.replace(b'\r\n',b'\n'))==h else 'different');code[cat].append(n)
    assert not code['different'],code['different']
    assert run.file_hash(run.PROTOCOL)==p['protocol_sha256']
    sd,sp,st=run.frozen.source226(run.frozen.DEFAULT226)
    assert p['source226']==sd['fingerprint'] and p['folds']==sp['folds']
    if dev:
        reference_plan=sp;reference_decision=sd;reference_rows=st['seed_video']
    else:
        _,reference_decision,reference_plan,ref_tables=parse(run.DEFAULT229,'stage229')
        assert reference_decision['fingerprint']==run.source229(run.DEFAULT229)[0]['fingerprint']
        reference_rows=ref_tables['seed_video']
    assert p['historical_source']==reference_decision['fingerprint'] and p['entries']==reference_plan['entries']
    binding=p['runtime_binding'];assert binding['source_runtime']==reference_plan['runtime']
    assert run.source.previous.hardware.bind_runtime(binding['source_runtime'],p['runtime'],binding['bound_runtime'])==binding
    scopes=t['model_scope'];assert len(scopes)==4
    assert {(r['model_fold'],r['seed'],r['position']) for r in scopes}=={(f,s,'post') for f in (0,1) for s in run.source.SEEDS}
    for r in scopes:
        rr=next(v for v in st['scope'] if (int(v['fold']),int(v['seed']),v['position'])==(r['model_fold'],r['seed'],'post'))
        assert r['state_sha256']==rr['state_sha256'] and r['new_training_updates']==0
        assert r['training_fit_groups']==rr['fit_groups'] and r['training_held_groups']==rr['held_groups']
        rel=f'post/training/f{r["model_fold"]}__s{r["seed"]}__matched_spatial.pt'
        assert r['source_file_sha256']==sd['artifact_sha256'][rel]
    specs=p['entries'];dummy={(f,s,'post'):None for f in (0,1) for s in run.source.SEEDS}
    expected={(e['sequence'],a,f,s) for e in specs for a,f,s,m in run.jobs(p,e,dummy)}
    assert len(t['seed_video'])==len(expected)==d['full_trajectories']
    expected_replay={x for x in expected if x[1]!='half'}
    replay=t['source_replay'];assert len(replay)==len(expected_replay)
    assert {(r['sequence'],r['arm'],r['model_fold'],r['seed']) for r in replay}==expected_replay and all(r['exact'] for r in replay)
    identities=t['identity'];identity_expected={(e['sequence'],f,s) for e in specs[:2] for a,f,s,m in run.jobs(p,e,dummy) if a=='full'}
    assert len(identities)==len(identity_expected) and {(r['sequence'],r['model_fold'],r['seed']) for r in identities}==identity_expected
    assert all(r['alpha0_exact_native'] and r['alpha1_exact_source'] for r in identities)
    byseq={e['sequence']:e for e in specs};baseline_exact=0
    for r in t['seed_video']:
        assert r['group']==byseq[r['sequence']]['group'] and 0<=r['auc']<=100 and 0<=r['mean_valid_iou']<=1
        n=byseq[r['sequence']]['tracked_frames'] if dev else len(byseq[r['sequence']]['frames'])-1
        assert abs(r['official_style_auc']-(r['auc']*n+100*20/21)/(n+1))<1e-12
        if r['arm']=='half':continue
        arm='native' if r['arm']=='native' else 'post'
        rr=next(v for v in reference_rows if v['sequence']==r['sequence'] and v['arm']==arm and int(v['seed'])==r['seed'] and (dev or int(v['model_fold'])==r['model_fold']))
        mapping={'auc':'auc','mean_valid_iou':'mean_iou' if dev else 'mean_valid_iou','valid_low_iou_fraction':'low_iou_fraction' if dev else 'valid_low_iou_fraction','native_good_frame_loss':'native_good_frame_loss'}
        for local,remote in mapping.items():assert abs(r[local]-float(rr[remote]))<1e-12,(local,r['sequence'])
        baseline_exact+=1
    values=run.summarize(t['seed_video'],p)
    names=('source_model','group_metrics','summary','paired','sequence_equal','model_summary')
    keys=(('arm','model_fold','seed','group'),('arm','group'),('arm',),('contrast','metric'),('arm',),('arm','model_fold','seed'))
    errors={n:compare(v,t[n],k) for n,v,k in zip(names,values,keys)}
    pairs=values[3];primary=next(r for r in pairs if r['primary']);compare([primary],[d['primary']],('contrast','metric'))
    gain=next(r for r in pairs if (r['contrast'],r['metric'])==('half_minus_native','auc'))
    loss=next(r for r in pairs if (r['contrast'],r['metric'])==('half_minus_full','native_good_frame_loss'))
    assert d['half_beats_full_nominal_ci']==(primary['ci_low']>0)
    assert d['half_beats_native_nominal_ci']==(gain['ci_low']>0)
    assert d['half_reduces_good_frame_loss_nominal_ci']==(loss['ci_high']<0) and d['exploratory']==(not dev)
    ex=t['execution'];assert len(ex)==1
    assert (ex[0]['cohort'],ex[0]['sequences'],ex[0]['source_groups'],ex[0]['full_trajectories'],ex[0]['new_training_updates'],ex[0]['workers'])==(cohort,38 if dev else 123,38 if dev else 91,d['full_trajectories'],0,1)
    assert ex[0]['strengths']=='0|0.5|1' and ex[0]['offline'] and ex[0]['exploratory']==(not dev)
    deltas=[]
    for f in (0,1):
        for s in run.source.SEEDS:
            hh=next(r for r in values[5] if (r['arm'],r['model_fold'],r['seed'])==('half',f,s))
            ff=next(r for r in values[5] if (r['arm'],r['model_fold'],r['seed'])==('full',f,s))
            deltas.append(dict(model_fold=f,seed=s,half_minus_full_auc=hh['auc']-ff['auc'],half_minus_full_good_loss=hh['native_good_frame_loss']-ff['native_good_frame_loss']))
    idx={r['arm']:r for r in values[2]}
    return dict(date='2026-11-30',schema='stage230_review_v1',cohort=cohort,bundle_bytes=len(raw),bundle_sha256=digest(raw),plan=p['fingerprint'],decision=d['fingerprint'],
        table_hashes_verified=11,code=code,protocol_design_scope_verified=True,frozen_model_scope_verified=True,endpoint_and_state_exact_reported=True,
        row_counts={n:len(rr) for n,rr in t.items()},historical_metric_rows_exact=baseline_exact,derived_max_abs_errors=errors,
        primary=primary,auc_paired=[r for r in pairs if r['metric']=='auc'],good_frame_loss_paired=loss,summary=values[2],sequence_equal=values[4],model_deltas=deltas,
        gain_retained_fraction=(idx['half']['auc']-idx['native']['auc'])/(idx['full']['auc']-idx['native']['auc']) if dev else None,
        good_frame_loss_reduction_fraction=1-idx['half']['native_good_frame_loss']/idx['full']['native_good_frame_loss'],
        execution=ex,referenced_internal_files=len(d['artifact_sha256']),limitations=[
            'Only TXT supplied; per-frame tensors/GT/scores/PT/receipts and execution chronology not independently replayed. Reported endpoint/state controls and hashes bound; summary arithmetic recomputed.',
            'Development sources repeatedly used; UAV123 explicitly exploratory, 91 path proxies not proven independent recordings. No new noninferiority margin or speed measurement.',
            'Reduced good-frame loss does not establish recovery preservation or an observable rule for choosing strength online.'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('bundle',type=Path);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();r=review(args.bundle);args.output.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:r[k] for k in ('cohort','bundle_sha256','row_counts','derived_max_abs_errors','primary','model_deltas','gain_retained_fraction','good_frame_loss_reduction_fraction')},indent=2))


if __name__=='__main__':main()
