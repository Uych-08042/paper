"""Frozen post-adapter strength: development primary, UAV123 exploratory."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import sys
from time import perf_counter
import numpy as np
REPO=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(REPO/'tools'),str(REPO/'tracking')]
import stage229_uav123_transfer as transfer
from stage27_uav_collect import writer_lock
from stage27_uav_common import publish_identical
from stage4_common import file_hash,write_csv
from experiment_progress import OverallProgress
deploy=transfer.deploy;frozen=transfer.frozen;source=transfer.source;old=transfer.old
SCHEMA='stage230_frozen_post_strength_v1'
PROTOCOL=REPO/'docs/experiments/06_sgla_uav_tracking/STAGE230_ADAPTER_STRENGTH.md'
DEFAULT229=source.previous.RESULTS/'stage229_results_20261130T054709Z_1438909.txt'
SHA229='e4eb50c647f9b8dcf56605e633b75a83c19ea12a51f154cd461f26fe14123dc0'
ARMS=('native','half','full');METRICS=transfer.METRICS
TABLES=('model_scope','identity','source_replay','seed_video','source_model','group_metrics','summary','paired','sequence_equal','model_summary','execution')


def strength(torch,base,alpha):
    if alpha not in (0.,.5,1.):raise ValueError('Only frozen strengths 0, .5, 1 allowed')
    class Fixed(torch.nn.Module):
        def __init__(self):
            super().__init__();self.base=base;self.alpha=alpha
        def adapt(self,tokens,reference=None):
            if self.alpha==0:return tokens
            adapted=self.base.adapt(tokens,reference)
            if self.alpha==1:return adapted
            return torch.lerp(tokens,adapted,.5)
    return Fixed().eval().requires_grad_(False)


def source229(path):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SHA229:raise ValueError('Need exact reviewed Stage229 bundle')
    bits=re.split(rb'\r?\n===== ([^\r\n]+) =====\r?\n',raw)
    pp={bits[i].decode():bits[i+1] for i in range(1,len(bits),2)}
    d,p=[json.loads(pp[n]) for n in ('stage229_decision.json','manifest.json')]
    for v in (d,p):
        if old.sealed({k:w for k,w in v.items() if k!='fingerprint'})!=v:raise ValueError('Changed Stage229 fingerprint')
    if len(pp)!=13 or (d['sequences'],d['source_groups'],d['full_trajectories'],d['new_training_updates'])!=(123,91,1107,0):raise ValueError('Changed Stage229 scope')
    for n,h in d['table_sha256'].items():
        if hashlib.sha256(pp[n]).hexdigest()!=h:raise ValueError('Changed Stage229 table '+n)
    return d,p


def jobs(plan,e,models):
    ff=[next(f['fold'] for f in plan['folds'] if e['group'] in f['held'])] if plan['cohort']=='dev' else [0,1]
    return [('native',-1,0,None)]+[(a,f,s,models[f,s,'post']) for a in ('full','half') for f in ff for s in source.SEEDS]


def meta(plan,e,a,f,s,m):
    return dict(plan_fingerprint=plan['fingerprint'],sequence=e['sequence'],arm=a,model_fold=f,seed=s,
        alpha={'native':0.,'half':.5,'full':1.}[a],base_model_sha256=None if m is None else old.model_digest(m))


def path_for(root,e,a,f,s):return root/'evaluation'/f'{e["sequence"]}__f{f}__s{s}__{a}.npz'


def historical(config,sources,e,a,f,s,m,verified):
    if config['cohort']=='dev':
        fold=next(v['fold'] for v in sources[1]['folds'] if e['group'] in v['held'])
        return deploy.historical(config,sources,e,fold,'native' if a=='native' else 'post',s,m,verified)
    d,p=sources;pos='native' if a=='native' else 'post'
    rel=f'evaluation/{e["sequence"]}__f{f}__s{s}__{pos}.npz'
    metadata=frozen.meta_for(p,e['sequence'],pos,f,s,m,'full')
    return deploy.bound.bound_arrays(Path(config['source229']),d,rel,metadata,verified)


def summarize(rows,plan):
    specs=plan['entries'];groups=sorted({e['group'] for e in specs})
    dummy={(f,s,'post'):None for f in (0,1) for s in source.SEEDS}
    expected={(e['sequence'],a,f,s) for e in specs for a,f,s,m in jobs(plan,e,dummy)}
    if len(rows)!=len(expected) or {(r['sequence'],r['arm'],r['model_fold'],r['seed']) for r in rows}!=expected:raise ValueError('Incomplete strength grid')
    sm=[];gm=[];su=[];se=[];ms=[]
    identities=sorted({(r['arm'],r['model_fold'],r['seed']) for r in rows})
    for a,f,s in identities:
        rr=[r for r in rows if (r['arm'],r['model_fold'],r['seed'])==(a,f,s)]
        ms.append(dict(arm=a,model_fold=f,seed=s,sequences=len(rr),**{k:float(np.mean([r[k] for r in rr])) for k in METRICS}))
        for g in sorted({r['group'] for r in rr}):
            gg=[r for r in rr if r['group']==g]
            sm.append(dict(arm=a,model_fold=f,seed=s,group=g,sequences=len(gg),**{k:float(np.mean([r[k] for r in gg])) for k in METRICS}))
    for a in ARMS:
        for g in groups:
            rr=[r for r in sm if r['arm']==a and r['group']==g]
            gm.append(dict(arm=a,group=g,models=len(rr),**{k:float(np.mean([r[k] for r in rr])) for k in METRICS}))
        gg=[r for r in gm if r['arm']==a]
        su.append(dict(arm=a,source_groups=len(groups),**{k:float(np.mean([r[k] for r in gg])) for k in METRICS}))
        rr=[r for r in rows if r['arm']==a]
        se.append(dict(arm=a,sequences=len(specs),**{k:float(np.mean([r[k] for r in rr])) for k in METRICS}))
    idx={(r['arm'],r['group']):r for r in gm};pairs=[]
    for a,b in (('half','full'),('half','native'),('full','native')):
        for k in METRICS:
            pairs.append(dict(contrast=a+'_minus_'+b,metric=k,primary=(a,b,k)==('half','full','auc'),
                exploratory=plan['cohort']=='uav123',**source.protocol.contrast([idx[a,g][k]-idx[b,g][k] for g in groups])))
    return sm,gm,su,pairs,se,ms


def check_code(plan):
    for n,h in plan['code_sha256'].items():
        if file_hash(REPO/n)!=h:raise ValueError('Changed strength dependency '+n)
    if file_hash(PROTOCOL)!=plan['protocol_sha256']:raise ValueError('Changed strength protocol')


def experiment(root,plan,native,models,scope,entries,dataset,config,sources):
    specs=plan['entries'];rt=native.rt;per=5 if plan['cohort']=='dev' else 9
    total=per*sum(len(entries[e['sequence']][0])-1 for e in specs)+1
    progress=OverallProgress('Stage-230 '+plan['cohort'],total,unit='frames')
    tables={n:[] for n in TABLES};tables['model_scope']=[r for r in scope if r['position']=='post']
    artifacts={};verified={};started=perf_counter()
    if (root/'model_receipt.json').exists():artifacts['model_receipt.json']=file_hash(root/'model_receipt.json')
    deploy.remove_observers(native)
    for m in models.values():m.cpu()
    progress.report('Fixed alpha=.5 vs original full post; original native state feedback')
    for e in specs:
        files,gt,_,reader,_=entries[e['sequence']];vv={}
        for a,f,s,m in jobs(plan,e,models):
            metadata=meta(plan,e,a,f,s,m);path=path_for(root,e,a,f,s)
            wrapped=None if m is None else strength(rt.torch,m,.5 if a=='half' else 1.)
            deploy.activate(rt,wrapped)
            try:
                v,reused=old.cache(path,metadata,lambda:deploy.trace(native,wrapped,'native' if a=='native' else 'post',files,gt[0],reader,dataset,progress))
                if reused:old.reused_work(progress,len(files)-1)
                if m is not None and old.model_digest(m)!=metadata['base_model_sha256']:raise ValueError('Base weights changed')
                if a!='half':
                    ref=historical(config,sources,e,a,f,s,m,verified);deploy.bridge(v,ref)
                    tables['source_replay'].append(dict(sequence=e['sequence'],arm=a,model_fold=f,seed=s,exact=True))
                raw=v if a=='native' else vv['native',-1,0]
                for x,y in (('parent','parent'),('reference_boxes','boxes'),('next_parent','boxes'),('layer','layer')):np.testing.assert_array_equal(v[x],raw[y])
                np.testing.assert_array_equal(v['frame_id'],np.arange(1,len(files)))
                if not np.isfinite(v['boxes']).all() or (v['boxes'][:,2:]<=0).any():raise ValueError('Invalid strength output')
                if e in specs[:2] and a=='full':
                    zero=strength(rt.torch,m,0.)
                    z=deploy.trace(native,zero,'post',files[:2],gt[0],reader,dataset,source._Silent())
                    np.testing.assert_array_equal(z['boxes'],raw['boxes'][:1])
                    tables['identity'].append(dict(sequence=e['sequence'],model_fold=f,seed=s,alpha0_exact_native=True,alpha1_exact_source=True))
                old.record(root,path,artifacts);vv[a,f,s]=v
                tables['seed_video'].append(dict(sequence=e['sequence'],group=e['group'],arm=a,model_fold=f,seed=s,**transfer.metrics(v,raw,gt)))
            finally:
                if wrapped is not None:wrapped.cpu()
        native.assert_frozen()
    for name,rr in zip(('source_model','group_metrics','summary','paired','sequence_equal','model_summary'),summarize(tables['seed_video'],plan)):tables[name]=rr
    receipt=root/'source_receipt.json';publish_identical(receipt,old.sealed(dict(plan_fingerprint=plan['fingerprint'],files=verified)));artifacts[receipt.name]=file_hash(receipt)
    tables['execution'].append(dict(cohort=plan['cohort'],sequences=len(specs),source_groups=len({e['group'] for e in specs}),
        full_trajectories=len(tables['seed_video']),new_training_updates=0,strengths='0|0.5|1',workers=1,offline=True,
        exploratory=plan['cohort']=='uav123',wall_seconds=perf_counter()-started))
    hashes={}
    for name,rr in tables.items():
        path=root/f'stage230_{name}.csv';write_csv(path,rr);hashes[path.name]=file_hash(path)
    pairs=tables['paired'];primary=next(r for r in pairs if r['primary'])
    gain=next(r for r in pairs if (r['contrast'],r['metric'])==('half_minus_native','auc'))
    loss=next(r for r in pairs if (r['contrast'],r['metric'])==('half_minus_full','native_good_frame_loss'))
    publish_identical(root/'stage230_decision.json',old.sealed(dict(schema=SCHEMA,status='REVIEW_FIXED_POST_STRENGTH',plan_fingerprint=plan['fingerprint'],
        cohort=plan['cohort'],full_trajectories=len(tables['seed_video']),new_training_updates=0,primary=primary,
        half_beats_full_nominal_ci=primary['ci_low']>0,half_beats_native_nominal_ci=gain['ci_low']>0,
        half_reduces_good_frame_loss_nominal_ci=loss['ci_high']<0,exploratory=plan['cohort']=='uav123',
        table_sha256=hashes,artifact_sha256=artifacts)))
    if progress.done!=progress.total-1:raise ValueError('Incomplete strength progress')
    progress.advance();verify(root);progress.report('Complete; no alpha tuning or automatic adoption')


def verify(root):
    root=Path(root).resolve();p=old.read_sealed(root/'manifest.json');d=old.read_sealed(root/'stage230_decision.json');check_code(p)
    n=190 if p['cohort']=='dev' else 1107
    if d['schema']!=SCHEMA or d['status']!='REVIEW_FIXED_POST_STRENGTH' or d['plan_fingerprint']!=p['fingerprint'] or d['full_trajectories']!=n or d['new_training_updates']!=0:raise ValueError('Incomplete Stage230')
    if set(d['table_sha256'])!={f'stage230_{n}.csv' for n in TABLES}:raise ValueError('Incomplete strength tables')
    for name,h in (d['table_sha256']|d['artifact_sha256']).items():
        path=(root/name).resolve()
        if not path.is_relative_to(root) or file_hash(path)!=h:raise ValueError('Changed strength artifact '+name)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort',choices=('dev','uav123'),required=True)
    parser.add_argument('--stage226-root',type=Path);parser.add_argument('--stage226-bundle',type=Path,default=frozen.DEFAULT226)
    parser.add_argument('--stage229-root',type=Path);parser.add_argument('--stage229-bundle',type=Path,default=DEFAULT229)
    parser.add_argument('--uav123-root',type=Path)
    for k in (76,89,93,121,170,188,191):parser.add_argument(f'--stage{k}-root',type=Path)
    parser.add_argument('--checkpoint',type=Path);parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--output-dir',type=Path,required=True);parser.add_argument('--check-results',action='store_true')
    args=parser.parse_args();root=args.output_dir.resolve()
    if args.check_results:verify(root);return
    if args.stage226_root is None or args.checkpoint is None:parser.error('Need Stage226 physical run and original checkpoint')
    ds226=frozen.source226(args.stage226_bundle);d226,p226,_=ds226;source.check_code(p226)
    config=dict(root=str(root),source226=str(args.stage226_root.resolve()),checkpoint=str(args.checkpoint.resolve()),gpu=args.gpu,cohort=args.cohort)
    if args.cohort=='dev':
        import stage192_development_grid_rescue as inputs
        if any(getattr(args,f'stage{k}_root') is None for k in inputs.SOURCES):parser.error('Need seven development data source trees')
        config['source_paths']={str(k):str(getattr(args,f'stage{k}_root').resolve()) for k in inputs.SOURCES}
        sources=ds226;prior_plan=p226;specs=p226['entries']
    else:
        if args.stage229_root is None or args.uav123_root is None:parser.error('Need physical Stage229 and UAV123 root')
        sources=source229(args.stage229_bundle);d229,p229=sources;transfer.check_code(p229)
        if p229['source226']!=d226['fingerprint'] or old.read_sealed(args.stage229_root/'manifest.json')!=p229 or old.read_sealed(args.stage229_root/'stage229_decision.json')!=d229:raise ValueError('Wrong physical Stage229 run')
        config['source229']=str(args.stage229_root.resolve());config['dataset']=str(args.uav123_root.resolve())
        prior_plan=p229;specs=p229['entries']
    protected=[args.checkpoint,args.stage226_root,args.stage226_bundle,*map(Path,config.get('source_paths',{}).values())]
    if args.cohort=='uav123':protected.extend([args.stage229_root,args.uav123_root,args.stage229_bundle])
    source.protocol.safe_output(root,protected)
    with writer_lock(root):
        if (root/'stage230_decision.json').exists():verify(root);return
        if not (root/'manifest.json').exists() and any(p.name!='collect.lock' for p in root.iterdir()):raise ValueError('Use independent strength output')
        import torch
        import stage192_development_grid_rescue as device
        torch.set_num_threads(1);actual=device.old.base.s103.s76.device_runtime(dict(runtime_identity=prior_plan['runtime']),torch,args.gpu)
        previous=old.read_sealed(root/'manifest.json') if (root/'manifest.json').exists() else None
        binding=source.previous.hardware.bind_runtime(prior_plan['runtime'],actual,None if previous is None else previous['runtime'])
        code=dict(prior_plan['code_sha256'])
        for name in ('tools/stage227_confirmation.py','tools/stage79_confirmation.py','tools/stage228_deployment_cost.py','tools/stage229_uav123_transfer.py','tools/stage230_adapter_strength.py','tools/run_stage230_adapter_strength.sh'):code[name]=file_hash(REPO/name)
        plan=old.sealed(dict(schema=SCHEMA,cohort=args.cohort,entries=specs,folds=p226['folds'],runtime=actual,runtime_binding=binding,
            source226=d226['fingerprint'],historical_source=sources[0]['fingerprint'],source_paths=config.get('source_paths'),dataset=config.get('dataset'),
            code_sha256=code,protocol_sha256=file_hash(PROTOCOL),design=dict(strengths=[0,.5,1],new_training_updates=0,primary='half_minus_full_auc',exploratory=args.cohort=='uav123')))
        publish_identical(root/'manifest.json',plan)
        if args.cohort=='dev':entries,dataset=deploy.runtime.load_entries(config,plan)
        else:
            dataset=Path(config['dataset']);entries={}
            for e in specs:
                files,gt,reader=transfer.load_entry(dataset,e);entries[e['sequence']]=(files,gt,None,reader,'uav123_exploratory')
        source.protocol.safe_output(root,[dataset]);native=deploy.runtime.open_runtime(config,plan,'stage230_'+args.cohort)
        try:
            models,scope,verified=frozen.load_bound_models(config,native,ds226)
            publish_identical(root/'model_receipt.json',old.sealed(dict(plan_fingerprint=plan['fingerprint'],files=verified)))
            experiment(root,plan,native,models,scope,entries,dataset,config,sources)
        finally:
            for h in native.handles:h.remove()


if __name__=='__main__':main()
