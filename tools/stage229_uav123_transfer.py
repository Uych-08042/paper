"""Offline frozen Stage226 transfer to all repository UAV123 sequences."""
import argparse
import ast
import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
REPO=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(REPO/'tools'),str(REPO/'tracking')]
import stage228_deployment_cost as deploy
from stage27_uav_common import inside,read_rgb,publish_identical,success_auc
from stage27_uav_collect import writer_lock
from stage4_common import file_hash,fingerprint,write_csv
from experiment_progress import OverallProgress
from validation_metrics import tracking_iou
frozen=deploy.frozen;source=deploy.source;old=deploy.old
SCHEMA='stage229_frozen_uav123_transfer_v1'
PROTOCOL=REPO/'docs/experiments/06_sgla_uav_tracking/STAGE229_UAV123_TRANSFER.md'
ROSTER=REPO/'lib/test/evaluation/uav123dataset.py'
METRICS=('auc','official_style_auc','mean_valid_iou','valid_low_iou_fraction','native_good_frame_loss')
TABLES=('roster','model_scope','smoke','seed_video','source_model','group_metrics','summary','paired','sequence_equal','model_summary','execution')


def roster():
    tree=ast.parse(ROSTER.read_text(encoding='utf-8'))
    cls=next(c for c in tree.body if isinstance(c,ast.ClassDef) and c.name=='UAV123Dataset')
    fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_get_sequence_info_list')
    rows=next(ast.literal_eval(n.value) for n in fn.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='sequence_info_list' for t in n.targets))
    if len(rows)!=123 or len({r['name'] for r in rows})!=123 or len({r['path'] for r in rows})!=91:
        raise ValueError('Changed complete UAV123 roster')
    return rows


def prepare(dataset,rows,progress):
    result=[];hashes={}
    for r in rows:
        ann=inside(dataset,r['anno_path']);gt=np.loadtxt(ann,delimiter=',',ndmin=2)
        omit=r.get('initOmit',0);gt=gt[omit:]
        numbers=range(r['startFrame']+omit,r['endFrame']+1)
        if gt.shape!=(len(numbers),4) or not np.isfinite(gt[0]).all() or (gt[0,2:]<=0).any():
            raise ValueError('Changed annotations or invalid initialization '+r['name'])
        frames=[]
        for i in numbers:
            name=f'{r["path"]}/{i:0{r["nz"]}}.{r["ext"]}'
            if name not in hashes:hashes[name]=file_hash(inside(dataset,name))
            frames.append(dict(file=name,sha256=hashes[name]));progress.advance()
        result.append(dict(sequence=r['name'],group=r['path'],annotation=r['anno_path'],annotation_sha256=file_hash(ann),frames=frames,
            invalid_gt_frames=int((~(np.isfinite(gt).all(1)&(gt[:,2:]>0).all(1))).sum())))
    return result


def load_entry(dataset,e):
    ann=inside(dataset,e['annotation'])
    if file_hash(ann)!=e['annotation_sha256']:raise ValueError('Changed UAV123 labels')
    gt=np.loadtxt(ann,delimiter=',',ndmin=2)
    # The frozen repository roster has no initOmit; reject a future silent change.
    if len(gt)!=len(e['frames']):raise ValueError('Changed UAV123 frame/label count')
    hashes={r['file']:r['sha256'] for r in e['frames']}
    def reader(root,file):
        path=inside(root,file)
        if file_hash(path)!=hashes[file]:raise ValueError('Changed UAV123 image '+file)
        return read_rgb(path)
    return [r['file'] for r in e['frames']],gt,reader


def check_code(plan):
    for n,h in plan['code_sha256'].items():
        if file_hash(REPO/n)!=h:raise ValueError('Changed frozen dependency '+n)
    if file_hash(PROTOCOL)!=plan['protocol_sha256']:raise ValueError('Changed transfer protocol')


def metrics(v,raw,gt):
    iou=tracking_iou(v['boxes'],gt[1:]);ri=tracking_iou(raw['boxes'],gt[1:]);valid=iou>=0
    if not valid.any():raise ValueError('No valid post-initialization GT')
    # Invalid GT remains in the success denominator and never counts as success.
    auc=100*float((iou[:,None]>np.linspace(0,1,21)).mean())
    stable=(ri>=.5)&valid
    return dict(auc=auc,official_style_auc=(auc*len(iou)+100*20/21)/(len(iou)+1),
        mean_valid_iou=float(iou[valid].mean()),valid_low_iou_fraction=float((iou[valid]<.2).mean()),
        native_good_frame_loss=float(np.maximum(ri[stable]-iou[stable],0).mean()) if stable.any() else 0.)


def audited_reference(native,model,pos,files,initial,reader,dataset):
    from stage46_motion_runtime import NativeObserver
    observer=NativeObserver(native.rt)
    observer.synchronize=native.synchronize
    try:return source.trace(observer,model,pos,files,initial,reader,dataset,source._Silent())
    finally:
        for h in observer.handles:h.remove()


def summarize(rows,entries):
    expected_models=[('native',-1,0)]+[(pos,f,s) for pos in ('pre','post') for f in (0,1) for s in source.SEEDS]
    sequences={e['sequence'] for e in entries};groups=sorted({e['group'] for e in entries})
    if len(rows)!=9*len(entries) or {(r['sequence'],r['arm'],r['model_fold'],r['seed']) for r in rows}!={(seq,*m) for seq in sequences for m in expected_models}:
        raise ValueError('Incomplete transfer model/sequence grid')
    source_model=[];grouped=[];summary=[];seqequal=[];models=[]
    for pos,f,s in expected_models:
        rr=[r for r in rows if (r['arm'],r['model_fold'],r['seed'])==(pos,f,s)]
        models.append(dict(arm=pos,model_fold=f,seed=s,sequences=len(rr),**{k:float(np.mean([r[k] for r in rr])) for k in METRICS}))
        for g in groups:
            gg=[r for r in rr if r['group']==g]
            source_model.append(dict(arm=pos,model_fold=f,seed=s,group=g,sequences=len(gg),**{k:float(np.mean([r[k] for r in gg])) for k in METRICS}))
    for pos in source.ARMS:
        for g in groups:
            rr=[r for r in source_model if r['arm']==pos and r['group']==g]
            grouped.append(dict(arm=pos,group=g,models=len(rr),**{k:float(np.mean([r[k] for r in rr])) for k in METRICS}))
        rr=[r for r in grouped if r['arm']==pos]
        summary.append(dict(arm=pos,source_groups=len(groups),**{k:float(np.mean([r[k] for r in rr])) for k in METRICS}))
        # Equal sequence descriptive score; not the independent bootstrap unit.
        rr=[r for r in rows if r['arm']==pos]
        seqequal.append(dict(arm=pos,sequences=len(entries),**{k:float(np.mean([r[k] for r in rr])) for k in METRICS}))
    idx={(r['arm'],r['group']):r for r in grouped};paired=[]
    for a,b in (('post','native'),('post','pre'),('pre','native')):
        for k in METRICS:
            paired.append(dict(contrast=a+'_minus_'+b,metric=k,primary=(a,b,k)==('post','native','auc'),
                **source.protocol.contrast([idx[a,g][k]-idx[b,g][k] for g in groups])))
    return source_model,grouped,summary,paired,seqequal,models


def experiment(root,plan,native,models,scope,dataset,progress):
    tables={n:[] for n in TABLES};tables['model_scope']=scope;artifacts={}
    for name in ('model_receipt.json','transfer_commitment.json'):
        if (root/name).exists():artifacts[name]=file_hash(root/name)
    rt=native.rt;started=perf_counter()
    for m in models.values():m.cpu()
    # Audited public path vs deployment on first two fixed sequences, all models.
    for e in plan['entries'][:2]:
        files,gt,reader=load_entry(dataset,e);files=files[:5]
        for pos,f,s,m in frozen.jobs(models):
            deploy.activate(rt,m)
            try:
                reference=audited_reference(native,m,pos,files,gt[0],reader,dataset)
                value=deploy.trace(native,m,pos,files,gt[0],reader,dataset,source._Silent())
                deploy.bridge(value,reference)
                tables['smoke'].append(dict(sequence=e['sequence'],arm=pos,model_fold=f,seed=s,exact=True))
                progress.advance(count=len(files)-1)
            finally:
                if m is not None:m.cpu()
    progress.report('All 123 UAV123 sequences; nine independent trajectories, zero training')
    for e in plan['entries']:
        files,gt,reader=load_entry(dataset,e);vv={}
        tables['roster'].append(dict(sequence=e['sequence'],group=e['group'],frames=len(files),invalid_gt_frames=e['invalid_gt_frames'],annotation_sha256=e['annotation_sha256']))
        for pos,f,s,m in frozen.jobs(models):
            path=frozen.path_for(root,'evaluation',e['sequence'],pos,f,s)
            meta=frozen.meta_for(plan,e['sequence'],pos,f,s,m,'full');deploy.activate(rt,m)
            try:
                value,reused=old.cache(path,meta,lambda:deploy.trace(native,m,pos,files,gt[0],reader,dataset,progress))
                if reused:old.reused_work(progress,len(files)-1)
                if m is not None and old.model_digest(m)!=meta['model_sha256']:raise ValueError('Mutated frozen model')
                old.record(root,path,artifacts);vv[pos,f,s]=value
                raw=vv['native',-1,0]
                for a,b in (('parent','parent'),('reference_boxes','boxes'),('next_parent','boxes'),('layer','layer')):
                    np.testing.assert_array_equal(value[a],raw[b])
                np.testing.assert_array_equal(value['frame_id'],np.arange(1,len(files)))
                if not np.isfinite(value['boxes']).all() or (value['boxes'][:,2:]<=0).any():raise ValueError('Invalid output boxes')
                tables['seed_video'].append(dict(sequence=e['sequence'],group=e['group'],arm=pos,model_fold=f,seed=s,
                    **metrics(value,raw,gt)))
            finally:
                if m is not None:m.cpu()
        native.assert_frozen()
    for n,rr in zip(('source_model','group_metrics','summary','paired','sequence_equal','model_summary'),summarize(tables['seed_video'],plan['entries'])):tables[n]=rr
    tables['execution'].append(dict(sequences=len(plan['entries']),source_groups=len({e['group'] for e in plan['entries']}),full_trajectories=len(tables['seed_video']),
        new_training_updates=0,workers=1,offline=True,wall_seconds=perf_counter()-started,previous_uav123_native_baseline_seen=True,pretraining_overlap_verified=False))
    hashes={}
    for n,rr in tables.items():
        path=root/f'stage229_{n}.csv';write_csv(path,rr);hashes[path.name]=file_hash(path)
    primary=next(r for r in tables['paired'] if r['primary'])
    publish_identical(root/'stage229_decision.json',old.sealed(dict(schema=SCHEMA,status='REVIEW_FROZEN_UAV123_TRANSFER',plan_fingerprint=plan['fingerprint'],
        sequences=123,source_groups=91,full_trajectories=len(tables['seed_video']),new_training_updates=0,primary=primary,
        post_gain_nominal_ci_positive=primary['ci_low']>0,table_sha256=hashes,artifact_sha256=artifacts,
        interpretation='Cross-dataset frozen transfer, UAV123 previously used for native baseline, pretraining overlap unverified; no model selection or retuning')))
    if progress.done!=progress.total-1:raise ValueError('Incomplete transfer progress')
    progress.advance();verify(root);progress.report('Transfer complete; review before any further method changes')


def verify(root):
    p=old.read_sealed(root/'manifest.json');d=old.read_sealed(root/'stage229_decision.json');check_code(p)
    if d['schema']!=SCHEMA or d['plan_fingerprint']!=p['fingerprint'] or (d['sequences'],d['source_groups'],d['full_trajectories'],d['new_training_updates'])!=(123,91,1107,0):raise ValueError('Incomplete Stage229')
    if set(d['table_sha256'])!={f'stage229_{n}.csv' for n in TABLES}:raise ValueError('Incomplete tables')
    for n,h in (d['table_sha256']|d['artifact_sha256']).items():
        path=(root/n).resolve()
        if not path.is_relative_to(root.resolve()) or file_hash(path)!=h:raise ValueError('Changed artifact '+n)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage226-root',type=Path);parser.add_argument('--stage226-bundle',type=Path,default=frozen.DEFAULT226)
    parser.add_argument('--dataset-root',type=Path);parser.add_argument('--checkpoint',type=Path);parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--output-dir',type=Path,required=True);parser.add_argument('--check-results',action='store_true')
    args=parser.parse_args();root=args.output_dir.resolve()
    if args.check_results:verify(root);return
    if any(v is None for v in (args.stage226_root,args.dataset_root,args.checkpoint)):parser.error('Need frozen Stage226, UAV123 root and checkpoint')
    sources=frozen.source226(args.stage226_bundle);d,p,_=sources;source.check_code(p)
    dataset=args.dataset_root.resolve();source.protocol.safe_output(root,[dataset,args.stage226_root,args.checkpoint,args.stage226_bundle])
    config=dict(root=str(root),source226=str(args.stage226_root.resolve()),checkpoint=str(args.checkpoint.resolve()),gpu=args.gpu)
    with writer_lock(root):
        if (root/'stage229_decision.json').exists():verify(root);return
        if not (root/'transfer_commitment.json').exists() and any(x.name!='collect.lock' for x in root.iterdir()):raise ValueError('Use independent empty output')
        code=dict(p['code_sha256'])
        for n in ('tools/stage227_confirmation.py','tools/stage79_confirmation.py','tools/stage228_deployment_cost.py','tools/stage229_uav123_transfer.py','tools/run_stage229_uav123_transfer.sh','lib/test/evaluation/uav123dataset.py'):code[n]=file_hash(REPO/n)
        commitment=old.sealed(dict(schema=SCHEMA,source226=d['fingerprint'],code_sha256=code,protocol_sha256=file_hash(PROTOCOL),dataset=str(dataset),
            aggregation='91 path groups; equal sequences within group, four model metrics within group; no box ensemble',primary='post_minus_native_auc_exclude_initialization'))
        publish_identical(root/'transfer_commitment.json',commitment)
        rr=roster();frames=sum(r['endFrame']-r['startFrame']+1 for r in rr);search=frames-len(rr)
        progress=OverallProgress('Stage-229',frames+9*search+9*sum(min(4,r['endFrame']-r['startFrame']) for r in rr[:2])+1,unit='work')
        progress.report('Freeze full UAV123 pixels and annotations; no adaptation or model selection')
        entries=prepare(dataset,rr,progress)
        import torch
        import stage192_development_grid_rescue as device
        torch.set_num_threads(1);actual=device.old.base.s103.s76.device_runtime(dict(runtime_identity=p['runtime']),torch,args.gpu)
        prior=old.read_sealed(root/'manifest.json') if (root/'manifest.json').exists() else None
        binding=source.previous.hardware.bind_runtime(p['runtime'],actual,None if prior is None else prior['runtime'])
        plan=old.sealed(dict(schema=SCHEMA,entries=entries,runtime=actual,runtime_binding=binding,source226=d['fingerprint'],dataset=str(dataset),
            code_sha256=code,protocol_sha256=file_hash(PROTOCOL),commitment=commitment['fingerprint']))
        publish_identical(root/'manifest.json',plan);native=deploy.runtime.open_runtime(config,plan,'stage229_uav123')
        try:
            models,scope,verified=frozen.load_bound_models(config,native,sources)
            publish_identical(root/'model_receipt.json',old.sealed(dict(plan_fingerprint=plan['fingerprint'],files=verified)))
            deploy.remove_observers(native)
            experiment(root,plan,native,models,scope,dataset,progress)
        finally:
            for h in native.handles:h.remove()


if __name__=='__main__':main()
