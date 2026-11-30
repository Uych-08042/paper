"""Validate frozen UAV123 transfer bundle and recompute both aggregation views."""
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
import stage229_uav123_transfer as run
from review_stage224_results import scalar,compare,digest


def review(path):
    raw=Path(path).read_bytes();bits=re.split(rb'\r?\n===== ([^\r\n]+) =====\r?\n',raw)
    parts={bits[i].decode():bits[i+1] for i in range(1,len(bits),2)}
    assert len(parts)==13 and len(bits)==27 and not bits[0].strip()
    d,p=[json.loads(parts[n]) for n in ('stage229_decision.json','manifest.json')]
    for v in (d,p):assert run.old.sealed({k:w for k,w in v.items() if k!='fingerprint'})==v
    assert d['schema']==p['schema']==run.SCHEMA and d['status']=='REVIEW_FROZEN_UAV123_TRANSFER'
    assert d['plan_fingerprint']==p['fingerprint']
    assert (d['sequences'],d['source_groups'],d['full_trajectories'],d['new_training_updates'])==(123,91,1107,0)
    tables={}
    for n,h in d['table_sha256'].items():
        assert digest(parts[n])==h,n
        tables[n.removeprefix('stage229_').removesuffix('.csv')]=[{k:scalar(v) for k,v in r.items()} for r in csv.DictReader(io.StringIO(parts[n].decode()))]
    assert set(tables)==set(run.TABLES)
    code=dict(exact=[],lf_only=[],different=[])
    for n,h in p['code_sha256'].items():
        b=(REPO/n).read_bytes();cat='exact' if digest(b)==h else ('lf_only' if digest(b.replace(b'\r\n',b'\n'))==h else 'different');code[cat].append(n)
    assert not code['different'],code['different']
    assert run.file_hash(run.PROTOCOL)==p['protocol_sha256']
    sd,sp,st=run.frozen.source226(run.frozen.DEFAULT226)
    assert p['source226']==sd['fingerprint']
    binding=p['runtime_binding']
    assert run.source.previous.hardware.bind_runtime(binding['source_runtime'],p['runtime'],binding['bound_runtime'])==binding
    assert binding['source_runtime']==sp['runtime']
    commitment=run.old.sealed(dict(schema=run.SCHEMA,source226=sd['fingerprint'],code_sha256=p['code_sha256'],protocol_sha256=p['protocol_sha256'],dataset=p['dataset'],
        aggregation='91 path groups; equal sequences within group, four model metrics within group; no box ensemble',primary='post_minus_native_auc_exclude_initialization'))
    assert commitment['fingerprint']==p['commitment']
    roster=run.roster();assert len(p['entries'])==123
    hashes={};specs={e['sequence']:e for e in p['entries']}
    for e,r in zip(p['entries'],roster):
        assert e['sequence']==r['name'] and e['group']==r['path'] and e['annotation']==r['anno_path']
        assert len(e['frames'])==r['endFrame']-r['startFrame']+1 and re.fullmatch('[0-9a-f]{64}',e['annotation_sha256'])
        for v,i in zip(e['frames'],range(r['startFrame'],r['endFrame']+1)):
            assert v['file']==f'{r["path"]}/{i:0{r["nz"]}}.{r["ext"]}' and re.fullmatch('[0-9a-f]{64}',v['sha256'])
            assert v['file'] not in hashes or hashes[v['file']]==v['sha256']
            hashes[v['file']]=v['sha256']
    assert len({e['group'] for e in p['entries']})==91 and sum(len(e['frames']) for e in p['entries'])==112578
    expected_scope={(f,s,pos) for f in (0,1) for s in run.source.SEEDS for pos in ('pre','post')}
    scope=tables['model_scope'];assert len(scope)==8 and {(r['model_fold'],r['seed'],r['position']) for r in scope}==expected_scope
    for r in scope:
        sr=next(v for v in st['scope'] if (int(v['fold']),int(v['seed']),v['position'])==(r['model_fold'],r['seed'],r['position']))
        assert r['state_sha256']==sr['state_sha256'] and r['new_training_updates']==0
        assert r['training_fit_groups']==sr['fit_groups'] and r['training_held_groups']==sr['held_groups']
        rel=f'{r["position"]}/training/f{r["model_fold"]}__s{r["seed"]}__matched_spatial.pt'
        assert r['source_file_sha256']==sd['artifact_sha256'][rel]
    identities={('native',-1,0)}|{(pos,f,s) for f,s,pos in expected_scope}
    smoke=tables['smoke'];assert len(smoke)==18 and all(r['exact'] for r in smoke)
    assert {(r['sequence'],r['arm'],r['model_fold'],r['seed']) for r in smoke}=={(e['sequence'],*m) for e in p['entries'][:2] for m in identities}
    roster_rows=tables['roster'];assert len(roster_rows)==123 and len({r['sequence'] for r in roster_rows})==123
    for r in roster_rows:
        e=specs[r['sequence']]
        assert r['group']==e['group'] and r['frames']==len(e['frames']) and r['annotation_sha256']==e['annotation_sha256'] and r['invalid_gt_frames']==e['invalid_gt_frames']
    rows=tables['seed_video'];assert len(rows)==1107
    assert {(r['sequence'],r['arm'],r['model_fold'],r['seed']) for r in rows}=={(e['sequence'],*m) for e in p['entries'] for m in identities}
    for r in rows:
        assert r['group']==specs[r['sequence']]['group'] and 0<=r['auc']<=100 and 0<=r['mean_valid_iou']<=1
        n=len(specs[r['sequence']]['frames'])-1
        assert abs(r['official_style_auc']-(r['auc']*n+100*20/21)/(n+1))<1e-12
        if r['arm']=='native':assert r['native_good_frame_loss']==0
    calculated=run.summarize(rows,p['entries'])
    names=('source_model','group_metrics','summary','paired','sequence_equal','model_summary')
    keys=(('arm','model_fold','seed','group'),('arm','group'),('arm',),('contrast','metric'),('arm',),('arm','model_fold','seed'))
    errors={name:compare(v,tables[name],key) for name,v,key in zip(names,calculated,keys)}
    primary=next(r for r in calculated[3] if r['primary']);compare([primary],[d['primary']],('contrast','metric'))
    assert d['post_gain_nominal_ci_positive']==(primary['ci_low']>0)
    ex=tables['execution'];assert len(ex)==1
    assert (ex[0]['sequences'],ex[0]['source_groups'],ex[0]['full_trajectories'],ex[0]['new_training_updates'],ex[0]['workers'])==(123,91,1107,0,1)
    assert ex[0]['offline'] and ex[0]['previous_uav123_native_baseline_seen'] and not ex[0]['pretraining_overlap_verified']
    model_deltas=[]
    for f in (0,1):
        for s in run.source.SEEDS:
            item=dict(model_fold=f,seed=s)
            for name,rr in [('path_equal',calculated[0]),('sequence_equal',calculated[5])]:
                means={pos:float(np.mean([r['auc'] for r in rr if r['arm']==pos and (pos=='native' or (r['model_fold'],r['seed'])==(f,s))])) for pos in run.source.ARMS}
                item[name]=dict(post_minus_native=means['post']-means['native'],post_minus_pre=means['post']-means['pre'])
            model_deltas.append(item)
    return dict(date='2026-11-30',schema='stage229_review_v1',bundle_sha256=digest(raw),bundle_bytes=len(raw),plan=p['fingerprint'],decision=d['fingerprint'],
        table_hashes_verified=11,protocol_and_commitment_verified=True,frozen_models_verified=True,roster_verified=True,unique_image_hashes=len(hashes),
        invalid_gt_frames=sum(e['invalid_gt_frames'] for e in p['entries']),row_counts={n:len(rr) for n,rr in tables.items()},code=code,derived_max_abs_errors=errors,
        primary=primary,auc_paired=[r for r in calculated[3] if r['metric']=='auc'],summary=calculated[2],sequence_equal=calculated[4],model_summary=calculated[5],model_deltas=model_deltas,
        execution=ex,referenced_internal_files=len(d['artifact_sha256']),limitations=[
            'Only TXT supplied: physical pixels/labels/PT/NPZ/receipts and per-frame quality/state identities not independently replayed; declared hashes and summary arithmetic checked.',
            '91 shared-path source proxies are not proven independent underlying recordings. UAV123 was previously used for native baseline; pretraining overlap unverified.',
            'No new noninferiority margin was prespecified for Stage229. ACI crossing zero does not establish equivalence/noninferiority or significant inferiority to native.',
            'All four frozen models evaluated; no ensemble of boxes and no best-model selection.'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('bundle',type=Path);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();r=review(args.bundle);args.output.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:r[k] for k in ('bundle_sha256','row_counts','derived_max_abs_errors','primary','model_deltas','invalid_gt_frames','referenced_internal_files')},indent=2))


if __name__=='__main__':main()
