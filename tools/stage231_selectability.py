"""Cached selection ceiling and source-isolated native-response gain probes."""
import argparse
from contextlib import ExitStack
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
import stage231_selection_common as c
prior=c.prior;deploy=prior.deploy;source=prior.source;old=prior.old
from stage4_common import file_hash,fingerprint,write_csv
from stage27_uav_common import publish_identical
from stage27_uav_collect import writer_lock
from experiment_progress import OverallProgress
from validation_metrics import tracking_iou
SCHEMA='stage231_native_response_selectability_v1'
PROTOCOL=REPO/'docs/experiments/06_sgla_uav_tracking/STAGE231_SELECTABILITY.md'
RESULTS=source.previous.RESULTS
BUNDLES={'dev':RESULTS/'stage230_dev_results_20261130T072325Z_1632910.txt','uav123':RESULTS/'stage230_uav123_results_20261130T103649Z_1632910.txt'}
SHAS={'dev':'f14fa7dc5001b190987d0ff928dc89146a6fc5541243b7c1e5813180cfbb5005','uav123':'24ee4105326c519de84971c6c8417dd30ec259404e507e4388ef243788df3c81'}
TABLES=('probe_scope','source_replay','seed_video','source_model','group_metrics','summary','paired','sequence_equal','execution')


def source230(path,cohort):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SHAS[cohort]:raise ValueError('Need exact reviewed Stage230 '+cohort)
    bits=re.split(rb'\r?\n===== ([^\r\n]+) =====\r?\n',raw);pp={bits[i].decode():bits[i+1] for i in range(1,len(bits),2)}
    d,p=[json.loads(pp[n]) for n in ('stage230_decision.json','manifest.json')]
    for v in (d,p):
        if old.sealed({k:w for k,w in v.items() if k!='fingerprint'})!=v:raise ValueError('Changed source fingerprint')
    if len(pp)!=13 or p['cohort']!=cohort or d['cohort']!=cohort:raise ValueError('Wrong strength source scope')
    for n,h in d['table_sha256'].items():
        if hashlib.sha256(pp[n]).hexdigest()!=h:raise ValueError('Changed strength table '+n)
    prior.check_code(p)
    return d,p


def check_code(plan):
    for n,h in plan['code_sha256'].items():
        if file_hash(REPO/n)!=h:raise ValueError('Changed selectability dependency '+n)
    if file_hash(PROTOCOL)!=plan['protocol_sha256']:raise ValueError('Changed probe protocol')


def get_trace(config,sources,e,a,f,s,m,verified):
    d,p=sources;path=prior.path_for(Path(config['source230']),e,a,f,s)
    return deploy.bound.bound_arrays(Path(config['source230']),d,path.relative_to(Path(config['source230'])).as_posix(),prior.meta(p,e,a,f,s,m),verified)


def capture(native,files,initial,reader,dataset,progress):
    rt=native.rt;deploy.assert_no_hooks(rt);native.initialize(reader(dataset,files[0]),initial)
    rows=[];maps=[]
    with ExitStack() as stack:
        stack.callback(rt.net.box_head.register_forward_hook(lambda module,args,out:maps.append(out[0].detach().cpu().numpy())).remove)
        for frame,file in enumerate(files[1:],1):
            maps.clear();parent=np.asarray(rt.tracker.state,float).copy()
            box,reference,layer=deploy.deploy_step(rt,None,'native',reader(dataset,file))
            if len(maps)!=1:raise ValueError('Not exactly one native CENTER response')
            x=c.features(maps[0],rt.tracker.output_window.detach().cpu().numpy())
            rows.append(dict(frame_id=frame,parent=parent,boxes=box,reference_boxes=reference,next_parent=reference,layer=layer,x=x));progress.advance()
    deploy.assert_no_hooks(rt)
    return {k:np.asarray([r[k] for r in rows]) for k in rows[0]}


def assert_chain(v,raw):
    np.testing.assert_array_equal(v['frame_id'],raw['frame_id'])
    for x,y in (('parent','parent'),('reference_boxes','boxes'),('next_parent','boxes'),('layer','layer')):np.testing.assert_array_equal(v[x],raw[y])
    if not np.isfinite(v['boxes']).all() or (v['boxes'][:,2:]<=0).any():raise ValueError('Invalid cached boxes')


def native_path(root,e):return root/'native_features'/(e['sequence']+'.npz')
def native_meta(plan,e):return dict(plan_fingerprint=plan['fingerprint'],sequence=e['sequence'],features=list(c.FEATURES),role='current_native_only')
def required(path,meta):return old.cache(path,meta,lambda:(_ for _ in ()).throw(ValueError('Missing committed probe artifact')))[0]


def fit_path(root,f,s):return root/'probes'/f'f{f}__s{s}.npz'


def build_probes(root,plan,native,models,entries,dataset,progress,artifacts):
    result={};scope=[];rt=native.rt
    for fold in plan['folds']:
        for seed in source.SEEDS:
            f=fold['fold'];m=models[f,seed,'post'];pool={};receipts={}
            if set(fold['fit'])&set(fold['held']):raise ValueError('Outer fold overlap')
            for g in fold['fit']:
                e=next(e for e in plan['entries'] if e['group']==g);files,gt,_,reader,_=entries[e['sequence']]
                raw=required(native_path(root,e),native_meta(plan,e));values=[raw['boxes']]
                receipts[e['sequence']+'/native']=file_hash(native_path(root,e))
                for a,alpha in (('half',.5),('full',1.)):
                    path=root/'fit_trace'/f'{e["sequence"]}__f{f}__s{seed}__{a}.npz'
                    meta=dict(plan_fingerprint=plan['fingerprint'],sequence=e['sequence'],fold=f,seed=seed,alpha=alpha,base_model_sha256=old.model_digest(m),role='fit_sources_only')
                    def compute():
                        wrapped=prior.strength(rt.torch,m,alpha);deploy.activate(rt,wrapped)
                        try:return deploy.trace(native,wrapped,'post',files,gt[0],reader,dataset,progress)
                        finally:wrapped.cpu()
                    v,reused=old.cache(path,meta,compute)
                    if reused:old.reused_work(progress,len(files)-1)
                    assert_chain(v,raw);values.append(v['boxes']);old.record(root,path,artifacts)
                    receipts[e['sequence']+'/'+a]=file_hash(path)
                iou=np.column_stack([tracking_iou(v,gt[1:]) for v in values])
                pool[g]=dict(x=raw['x'],iou=iou)
                receipts[e['sequence']+'/iou']=fingerprint(iou.tolist())
            meta=dict(plan_fingerprint=plan['fingerprint'],fold=f,seed=seed,fit=fold['fit'],held=fold['held'],base_model_sha256=old.model_digest(m),
                feature_names=list(c.FEATURES),ridge=c.RIDGE,pool_sha256=fingerprint(receipts),target='adapted_minus_native_iou')
            model,reused=old.cache(fit_path(root,f,seed),meta,lambda:c.fit(pool,fold['fit'],fold['held']))
            np.testing.assert_array_equal(model['fit_groups'],fold['fit']);np.testing.assert_array_equal(model['held_groups'],fold['held'])
            old.record(root,fit_path(root,f,seed),artifacts);result[f,seed]=model;progress.advance()
            scope.append(dict(model_fold=f,seed=seed,fit_groups='|'.join(fold['fit']),held_groups='|'.join(fold['held']),fit_frames=int(model['fit_frames']),
                fit_targets_in_sample_for_frozen_adapter=True,probe_evaluation_source_disjoint=True,ridge=c.RIDGE,fit_best_action=int(model['best_action']),low_peak_threshold=float(model['low_threshold']),
                state_sha256=file_hash(fit_path(root,f,seed)),held_or_uav_labels_used_for_fit=False))
    return result,scope


def load_probes(root,plan,config,progress,artifacts):
    parent=Path(config['probe_root']);verify(parent);pp=old.read_sealed(parent/'manifest.json');dd=old.read_sealed(parent/'stage231_decision.json')
    if pp['cohort']!='dev' or pp['source226']!=plan['source226'] or dd['fingerprint']!=plan['probe_source']:raise ValueError('Wrong development probes')
    result={};scope=[]
    for fold in pp['folds']:
        for seed in source.SEEDS:
            f=fold['fold'];path=fit_path(parent,f,seed);receipt=old.read_sealed(path.with_suffix('.receipt.json'));meta=receipt['metadata']
            if meta['plan_fingerprint']!=pp['fingerprint'] or meta['fit']!=fold['fit'] or meta['held']!=fold['held']:raise ValueError('Wrong fitted probe source')
            model=required(path,meta)
            local=fit_path(root,f,seed);localmeta=dict(plan_fingerprint=plan['fingerprint'],source_decision=dd['fingerprint'],source_file_sha256=file_hash(path),fold=f,seed=seed)
            model,_=old.cache(local,localmeta,lambda:model);old.record(root,local,artifacts);result[f,seed]=model;progress.advance()
            scope.append(dict(model_fold=f,seed=seed,fit_groups='|'.join(fold['fit']),held_groups='|'.join(fold['held']),fit_frames=int(model['fit_frames']),
                fit_targets_in_sample_for_frozen_adapter=True,probe_evaluation_source_disjoint=True,ridge=c.RIDGE,fit_best_action=int(model['best_action']),low_peak_threshold=float(model['low_threshold']),
                state_sha256=file_hash(local),held_or_uav_labels_used_for_fit=False))
    return result,scope


def experiment(root,plan,native,models,entries,dataset,config,sources):
    frames=sum(len(entries[e['sequence']][0])-1 for e in plan['entries'])
    cases=len(plan['entries'])*(2 if plan['cohort']=='dev' else 4)
    progress=OverallProgress('Stage-231 '+plan['cohort'],frames*(5 if plan['cohort']=='dev' else 1)+4+cases+1,unit='work')
    tables={n:[] for n in TABLES};artifacts={};verified={};started=perf_counter();deploy.remove_observers(native)
    for m in models.values():m.cpu()
    if (root/'model_receipt.json').exists():artifacts['model_receipt.json']=file_hash(root/'model_receipt.json')
    progress.report('Native response collection only; exact replay of Stage230 native states')
    for e in plan['entries']:
        files,gt,_,reader,_=entries[e['sequence']];meta=native_meta(plan,e);path=native_path(root,e)
        v,reused=old.cache(path,meta,lambda:capture(native,files,gt[0],reader,dataset,progress))
        if reused:old.reused_work(progress,len(files)-1)
        ref=get_trace(config,sources,e,'native',-1,0,None,verified);deploy.bridge(v,ref)
        if v['x'].shape!=(len(files)-1,4) or not np.isfinite(v['x']).all():raise ValueError('Invalid native probe inputs')
        old.record(root,path,artifacts);tables['source_replay'].append(dict(sequence=e['sequence'],arm='native',model_fold=-1,seed=0,exact=True))
    progress.report('Source-isolated development probe fit' if plan['cohort']=='dev' else 'Load fixed development probes; no target-label fitting')
    probes,tables['probe_scope']=build_probes(root,plan,native,models,entries,dataset,progress,artifacts) if plan['cohort']=='dev' else load_probes(root,plan,config,progress,artifacts)
    progress.report('Offline fixed-state selection: simple controls, probe, shuffled budget and GT oracle')
    for e in plan['entries']:
        files,gt,_,_,_=entries[e['sequence']];raw=required(native_path(root,e),native_meta(plan,e));n=len(raw['boxes'])
        tables['seed_video'].append(dict(sequence=e['sequence'],group=e['group'],arm='native',model_fold=-1,seed=0,**c.describe(raw['boxes'],raw['boxes'],gt,np.zeros(n,int))))
        folds=[next(f['fold'] for f in plan['folds'] if e['group'] in f['held'])] if plan['cohort']=='dev' else [0,1]
        for f in folds:
            for seed in source.SEEDS:
                m=models[f,seed,'post'];vv=[raw['boxes']]
                for a in ('half','full'):
                    v=get_trace(config,sources,e,a,f,seed,m,verified);assert_chain(v,raw);vv.append(v['boxes'])
                    tables['source_replay'].append(dict(sequence=e['sequence'],arm=a,model_fold=f,seed=seed,exact=True))
                boxes=np.stack(vv,axis=1);iou=np.column_stack([tracking_iou(v,gt[1:]) for v in vv])
                probe=probes[f,seed];path=root/'actions'/f'{e["sequence"]}__f{f}__s{seed}.npz'
                meta=dict(plan_fingerprint=plan['fingerprint'],sequence=e['sequence'],fold=f,seed=seed,probe_sha256=file_hash(fit_path(root,f,seed)),source230=plan['source230'])
                def compute():
                    actions,gain=c.decisions(probe,raw['x'],iou,e['sequence'],seed)
                    return dict(actions,predicted_iou_gains=gain)
                actions,_=old.cache(path,meta,compute);old.record(root,path,artifacts)
                expected,_=c.decisions(probe,raw['x'],iou,e['sequence'],seed)
                for a in c.POLICIES[1:]:
                    np.testing.assert_array_equal(actions[a],expected[a]);choice=actions[a]
                    selected=boxes[np.arange(n),choice]
                    tables['seed_video'].append(dict(sequence=e['sequence'],group=e['group'],arm=a,model_fold=f,seed=seed,**c.describe(selected,raw['boxes'],gt,choice)))
                np.testing.assert_array_equal(np.bincount(actions['probe'],minlength=3),np.bincount(actions['shuffled'],minlength=3))
                progress.advance()
    native.assert_frozen();deploy.assert_no_hooks(native.rt)
    for name,rr in zip(('source_model','group_metrics','summary','paired','sequence_equal'),c.summarize(tables['seed_video'],plan)):tables[name]=rr
    receipt=root/'source_receipt.json';publish_identical(receipt,old.sealed(dict(plan_fingerprint=plan['fingerprint'],files=verified)));artifacts[receipt.name]=file_hash(receipt)
    tables['execution'].append(dict(cohort=plan['cohort'],sequences=len(plan['entries']),source_groups=len({e['group'] for e in plan['entries']}),
        probe_training_runs=4 if plan['cohort']=='dev' else 0,new_adapter_training_updates=0,new_native_trajectories=len(plan['entries']),
        new_fit_adapter_trajectories=152 if plan['cohort']=='dev' else 0,workers=1,offline=True,exploratory=plan['cohort']=='uav123',wall_seconds=perf_counter()-started))
    hashes={}
    for name,rr in tables.items():
        path=root/f'stage231_{name}.csv';write_csv(path,rr);hashes[path.name]=file_hash(path)
    primary=next(r for r in tables['paired'] if r['primary'])
    publish_identical(root/'stage231_decision.json',old.sealed(dict(schema=SCHEMA,status='REVIEW_SELECTABILITY_DIAGNOSTIC',plan_fingerprint=plan['fingerprint'],cohort=plan['cohort'],
        probe_runs=4,exploratory=plan['cohort']=='uav123',primary=primary,probe_beats_fit_best_nominal_ci=primary['ci_low']>0,
        table_sha256=hashes,artifact_sha256=artifacts,interpretation='Offline fixed-state selection diagnostic; oracle uses GT, shuffled control is offline. No deployed gate or latency claim.')))
    if progress.done!=progress.total-1:raise ValueError('Incomplete selectability progress')
    progress.advance();verify(root);progress.report('Complete; judge predictability before adding an execution gate')


def verify(root):
    root=Path(root).resolve();p=old.read_sealed(root/'manifest.json');d=old.read_sealed(root/'stage231_decision.json');check_code(p)
    if d['schema']!=SCHEMA or d['status']!='REVIEW_SELECTABILITY_DIAGNOSTIC' or d['plan_fingerprint']!=p['fingerprint'] or d['cohort']!=p['cohort'] or d['probe_runs']!=4:raise ValueError('Incomplete Stage231')
    if set(d['table_sha256'])!={f'stage231_{n}.csv' for n in TABLES}:raise ValueError('Incomplete probe tables')
    for n,h in (d['table_sha256']|d['artifact_sha256']).items():
        path=(root/n).resolve()
        if not path.is_relative_to(root) or file_hash(path)!=h:raise ValueError('Changed selectability artifact '+n)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort',choices=('dev','uav123'),required=True);parser.add_argument('--stage230-root',type=Path);parser.add_argument('--stage230-bundle',type=Path)
    parser.add_argument('--stage226-root',type=Path);parser.add_argument('--stage226-bundle',type=Path,default=prior.frozen.DEFAULT226)
    parser.add_argument('--probe-root',type=Path);parser.add_argument('--uav123-root',type=Path)
    for k in (76,89,93,121,170,188,191):parser.add_argument(f'--stage{k}-root',type=Path)
    parser.add_argument('--checkpoint',type=Path);parser.add_argument('--gpu',type=int,default=0);parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--check-results',action='store_true');args=parser.parse_args();root=args.output_dir.resolve()
    if args.check_results:verify(root);return
    if args.stage230_root is None or args.stage226_root is None or args.checkpoint is None:parser.error('Need Stage230 physical cohort, Stage226 weights, original checkpoint')
    sources=source230(args.stage230_bundle or BUNDLES[args.cohort],args.cohort);d230,p230=sources
    if old.read_sealed(args.stage230_root/'manifest.json')!=p230 or old.read_sealed(args.stage230_root/'stage230_decision.json')!=d230:raise ValueError('Wrong physical strength cohort')
    ds226=prior.frozen.source226(args.stage226_bundle)
    if p230['source226']!=ds226[0]['fingerprint']:raise ValueError('Wrong frozen adapters')
    config=dict(root=str(root),source226=str(args.stage226_root.resolve()),source230=str(args.stage230_root.resolve()),checkpoint=str(args.checkpoint.resolve()),gpu=args.gpu)
    if args.cohort=='dev':
        import stage192_development_grid_rescue as inputs
        if any(getattr(args,f'stage{k}_root') is None for k in inputs.SOURCES):parser.error('Need original seven development source trees')
        config['source_paths']={str(k):str(getattr(args,f'stage{k}_root').resolve()) for k in inputs.SOURCES};probe_source=None
    else:
        if args.probe_root is None or args.uav123_root is None:parser.error('Need completed development probes and UAV123 root')
        verify(args.probe_root);probe_source=old.read_sealed(args.probe_root/'stage231_decision.json')['fingerprint']
        probe_plan=old.read_sealed(args.probe_root/'manifest.json')
        if probe_plan['cohort']!='dev' or probe_plan['source226']!=p230['source226']:raise ValueError('Need matching frozen development probes before target replay')
        config['probe_root']=str(args.probe_root.resolve());config['dataset']=str(args.uav123_root.resolve())
    protected=[args.stage230_root,args.stage226_root,args.checkpoint,*map(Path,config.get('source_paths',{}).values())]
    if args.cohort=='uav123':protected.extend([args.probe_root,args.uav123_root])
    source.protocol.safe_output(root,protected)
    with writer_lock(root):
        if (root/'stage231_decision.json').exists():verify(root);return
        if not (root/'manifest.json').exists() and any(p.name!='collect.lock' for p in root.iterdir()):raise ValueError('Use independent selectability output')
        import torch
        import stage192_development_grid_rescue as device
        torch.set_num_threads(1);actual=device.old.base.s103.s76.device_runtime(dict(runtime_identity=p230['runtime']),torch,args.gpu)
        previous=old.read_sealed(root/'manifest.json') if (root/'manifest.json').exists() else None
        binding=source.previous.hardware.bind_runtime(p230['runtime'],actual,None if previous is None else previous['runtime'])
        code=dict(p230['code_sha256'])
        for n in ('tools/stage231_selection_common.py','tools/stage231_selectability.py','tools/run_stage231_selectability.sh'):code[n]=file_hash(REPO/n)
        plan=old.sealed(dict(schema=SCHEMA,cohort=args.cohort,entries=p230['entries'],folds=p230['folds'],source226=p230['source226'],source230=d230['fingerprint'],
            runtime=actual,runtime_binding=binding,code_sha256=code,protocol_sha256=file_hash(PROTOCOL),probe_source=probe_source,
            features=list(c.FEATURES),ridge=c.RIDGE,source_paths=config.get('source_paths'),dataset=config.get('dataset')))
        publish_identical(root/'manifest.json',plan)
        if args.cohort=='dev':entries,dataset=deploy.runtime.load_entries(config,plan)
        else:
            dataset=Path(config['dataset']);entries={}
            for e in plan['entries']:
                files,gt,reader=prior.transfer.load_entry(dataset,e);entries[e['sequence']]=(files,gt,None,reader,'exploratory')
        source.protocol.safe_output(root,[dataset]);native=deploy.runtime.open_runtime(config,plan,'stage231_'+args.cohort)
        try:
            models,scope,verified=prior.frozen.load_bound_models(config,native,ds226)
            publish_identical(root/'model_receipt.json',old.sealed(dict(plan_fingerprint=plan['fingerprint'],files=verified)))
            experiment(root,plan,native,models,entries,dataset,config,sources)
        finally:
            for h in native.handles:h.remove()


if __name__=='__main__':main()
