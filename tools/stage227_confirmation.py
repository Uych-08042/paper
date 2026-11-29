"""Offline, frozen Stage-226 confirmation on the sealed 28 source groups."""
import argparse
from contextlib import redirect_stdout,redirect_stderr
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter
import traceback
import numpy as np
REPO=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(REPO/'tools'),str(REPO/'tracking')]
import stage226_adapter_placement as source
import stage79_confirmation as roster_code
from stage27_uav_common import IMAGE_SUFFIXES,frame_number,source_group,inside,read_boxes,read_rgb,publish_identical
from stage27_uav_collect import writer_lock
from stage4_common import file_hash,fingerprint,write_csv
from experiment_progress import OverallProgress

old=source.old
runtime=source.runtime
SCHEMA='stage227_frozen_within_dataset_confirmation_v1'
DEFAULT226=source.previous.RESULTS/'stage226_results_20261129T161503Z_1143927.txt'
SHA226='b868f9069098fd0ff87072f190f3b6177af9692d89968126c15e996f9a7d3038'
ROSTER=source.previous.RESULTS/'stage79_confirmation_v1.json'
ROSTER_ID='964470edee1409e5310bd79d59fc50f9b341fb9070243ee8436e4b612e559dc3'
PROTOCOL=REPO/'docs/experiments/06_sgla_uav_tracking/STAGE227_FROZEN_CONFIRMATION.md'
TABLES=('roster','model_scope','identity','smoke','control_replay','seed_video','group_metrics',
        'policy_summary','paired','model_summary','calls','recovery_events','execution')
METRICS=source.METRICS
ARMS=source.ARMS
SEEDS=source.SEEDS


def source226(path):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SHA226:raise ValueError('Need exact reviewed Stage-226 result bundle')
    ms=list(re.finditer(rb'(?:^|\r?\n)===== ([\w.]+) =====\r?\n',raw))
    parts={m[1].decode():raw[m.end():ms[i+1].start() if i+1<len(ms) else len(raw)] for i,m in enumerate(ms)}
    d,p=json.loads(parts['stage226_decision.json']),json.loads(parts['manifest.json'])
    for v in (d,p):
        if old.sealed({k:w for k,w in v.items() if k!='fingerprint'})!=v:raise ValueError('Changed source fingerprint')
    if (len(parts)!=len(ms) or set(parts)!={'manifest.json','stage226_decision.json',*d['table_sha256']}
        or (d['source_groups'],d['training_runs'],d['training_updates'],d['full_trajectories'],d['confirmation_groups_opened'])!=(38,8,2048,190,0)):
        raise ValueError('Changed Stage-226 source scope')
    tables={}
    for n,h in d['table_sha256'].items():
        b=parts[n];valid=next((v for v in (b,b[:-1],b[:-2]) if hashlib.sha256(v).hexdigest()==h),None)
        if valid is None:raise ValueError('Changed source table '+n)
        tables[n.removeprefix('stage226_').removesuffix('.csv')]=list(csv.DictReader(io.StringIO(valid.decode())))
    if set(tables)!=set(source.TABLES):raise ValueError('Wrong source table inventory')
    return d,p,tables


def read_roster(path,development):
    r=old.read_sealed(path)
    if r['fingerprint']!=ROSTER_ID or r['schema']!=roster_code.SCHEMA:raise ValueError('Wrong sealed confirmation roster')
    groups={e['source_group_proxy'] for e in r['sequences']};used={e['group'] for e in development}
    excluded=set().union(*map(set,r['excluded_groups_by_source'].values()))
    if len(groups)!=28 or len(r['sequences'])!=28 or groups&used or groups&excluded or not used<=excluded:
        raise ValueError('Confirmation/development overlap or changed exclusions')
    if sum(e['frames']-1 for e in r['sequences'])!=21075:raise ValueError('Changed confirmation frame inventory')
    return r


def record_exposure(path,commitment,root):
    path=Path(path).resolve();path.parent.mkdir(parents=True,exist_ok=True)
    with writer_lock(path.parent):
        if path.exists():
            prior=old.read_sealed(path)
            if prior['commitment']!=commitment:
                raise ValueError('Confirmation already enabled under another design; keep its exposure record and treat it as used data')
            return prior
        prior=old.sealed(dict(schema=SCHEMA,commitment=commitment,first_output_root=str(root.resolve()),
            status='CONFIRMATION_RUN_STARTED',meaning='Record before labels or pixels are read. Treat this roster as used for future design; interrupted runs may resume. This does not assert all predictions finished.',
            prior_external_exposure_verified=False))
        publish_identical(path,prior);return prior


def prepare_entries(dataset,roster,progress):
    inventory=roster_code.inventory(dataset)
    if fingerprint(inventory)!=roster['inventory_fingerprint']:raise ValueError('Changed complete VisDrone inventory')
    excluded=set().union(*map(set,roster['excluded_groups_by_source'].values()))
    if roster_code.roster(inventory,excluded)!=roster['sequences']:raise ValueError('Changed lexicographic source selection')
    specs=[]
    for e in roster['sequences']:
        seq=e['sequence'];annotation=inside(dataset,'annotations/'+seq+'.txt')
        gt=read_boxes(annotation)
        files=sorted((p for p in inside(dataset,'sequences/'+seq).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),key=frame_number)
        if len(gt)!=e['frames'] or len(files)!=len(gt) or frame_number(files[0])!=e['first_image'] or frame_number(files[-1])!=e['last_image']:
            raise ValueError('Confirmation sequence changed '+seq)
        frames=[]
        for path in files:
            frames.append(dict(file=path.relative_to(dataset).as_posix(),sha256=file_hash(path)));progress.advance()
        specs.append(dict(group=e['source_group_proxy'],sequence=seq,frames=frames,annotation='annotations/'+seq+'.txt',
            annotation_sha256=file_hash(annotation),truth_sha256=fingerprint(gt.tolist()),tracked_frames=len(files)-1));progress.advance()
    return specs


def load_entries(config,plan):
    dataset=Path(config['dataset']);entries={}
    for e in plan['entries']:
        annotation=inside(dataset,e['annotation'])
        if file_hash(annotation)!=e['annotation_sha256']:raise ValueError('Changed confirmation labels')
        gt=read_boxes(annotation)
        if len(gt)!=len(e['frames']) or fingerprint(gt.tolist())!=e['truth_sha256']:raise ValueError('Changed GT identity')
        hashes={v['file']:v['sha256'] for v in e['frames']}
        def reader(dataset,file,hashes=hashes):
            path=inside(Path(dataset),file)
            if file_hash(path)!=hashes[file]:raise ValueError('Changed source pixels '+file)
            return read_rgb(path)
        entries[e['sequence']]=([v['file'] for v in e['frames']],gt,None,reader,'confirmation')
    return entries,dataset


def load_bound_models(config,native,sources):
    d,p,t=sources;root=Path(config['source226']);verified={};scope=[];rt=native.rt
    if old.read_sealed(root/'manifest.json')!=p or old.read_sealed(root/'stage226_decision.json')!=d:raise ValueError('Physical source run differs')
    for f in p['folds']:
        for s in SEEDS:
            for pos in source.POSITIONS:
                rel=f'{pos}/training/f{f["fold"]}__s{s}__matched_spatial.pt'
                for n in (rel,rel.replace('.pt','.receipt.json')):source.previous.c.source207.source.source_file(root,d,n,verified)
    models=source.load_models(root,p,native)
    for (f,s,pos),m in models.items():
        path=root/pos/'training'/f'f{f}__s{s}__matched_spatial.pt';meta=old.read_sealed(path.with_suffix('.receipt.json'))['metadata'];payload=old.load_model(rt.torch,path,meta)
        sr=next(v for v in t['scope'] if int(v['fold'])==f and int(v['seed'])==s and v['position']==pos)
        source.train_code.inputs.compare_scope(payload['scope'],{k:v for k,v in sr.items() if k!='position'})
        if old.model_digest(m)!=sr['state_sha256']:raise ValueError('Frozen model digest differs')
        scope.append(dict(model_fold=f,seed=s,position=pos,state_sha256=sr['state_sha256'],source_file_sha256=verified[path.relative_to(root).as_posix()],
            training_fit_groups=sr['fit_groups'],training_held_groups=sr['held_groups'],new_training_updates=0))
    return models,scope,verified


def jobs(models):
    return [('native',-1,0,None)]+[(pos,f,s,models[f,s,pos]) for pos in source.POSITIONS for f in (0,1) for s in SEEDS]


def meta_for(plan,seq,pos,f,s,model,phase):
    return dict(plan_fingerprint=plan['fingerprint'],sequence=seq,position=pos,model_fold=f,seed=s,phase=phase,
        model_sha256=None if model is None else old.model_digest(model))


def path_for(root,phase,seq,pos,f,s):
    return root/phase/f'{seq}__f{f}__s{s}__{pos}.npz'


def evaluate(root,plan,native,models,spec,entry,dataset,progress,phase):
    files,gt,_,reader,_=entry
    if phase!='full':files=files[:5]
    for pos,f,s,m in jobs(models):
        path=path_for(root,phase,spec['sequence'],pos,f,s);meta=meta_for(plan,spec['sequence'],pos,f,s,m,phase)
        v,reused=old.cache(path,meta,lambda:source.trace(native,m,pos,files,gt[0],reader,dataset,progress))
        if reused:old.reused_work(progress,len(files)-1)
        source.audit(v,gt[0],len(files)-1,pos)
        if m is not None and old.model_digest(m)!=meta['model_sha256']:raise ValueError('Mutated frozen confirmation model')
    native.assert_frozen()


def collect(root,plan,models,spec,entry,phase,artifacts):
    n=len(entry[0])-1 if phase=='full' else min(4,len(entry[0])-1);result={}
    for pos,f,s,m in jobs(models):
        path=path_for(root,phase,spec['sequence'],pos,f,s)
        v=source.previous.dual.required(path,meta_for(plan,spec['sequence'],pos,f,s,m,phase));source.audit(v,entry[1][0],n,pos);old.record(root,path,artifacts)
        result[pos,f,s]=v
    raw=result['native',-1,0]
    for key,v in result.items():
        for a,b in (('parent','parent'),('reference_boxes','boxes'),('next_parent','boxes'),('layer','layer')):
            np.testing.assert_array_equal(v[a],raw[b],err_msg='Confirmation native state changed '+str(key))
    return result


def check_code(plan):
    for n,h in plan['code_sha256'].items():
        if file_hash(REPO/n)!=h:raise ValueError('Changed frozen confirmation code '+n)
    if file_hash(PROTOCOL)!=plan['protocol_sha256']:raise ValueError('Changed confirmation protocol; do not tune on this roster')


def worker_main(config,sequences,phase,worker,channel):
    root=Path(config['root']);log=root/'worker_logs'/f'{phase}_{worker}.log';log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('w',encoding='utf8') as h,redirect_stdout(h),redirect_stderr(h):
        native=None
        try:
            plan=old.read_sealed(root/'manifest.json');check_code(plan);runtime.guard(root)
            native=runtime.open_runtime(config,plan,f'stage227_{phase}_{worker}');models,_,_=load_bound_models(config,native,source226(Path(config['bundle'])))
            entries,dataset=load_entries(config,plan);progress=runtime.WorkerProgress(channel,worker)
            for seq in sequences:evaluate(root,plan,native,models,next(e for e in plan['entries'] if e['sequence']==seq),entries[seq],dataset,progress,phase)
            progress.flush();channel.put(('complete',worker,0,0))
        except BaseException:
            traceback.print_exc();channel.put(('error',worker,traceback.format_exc(),0));raise
        finally:
            if native is not None:
                for h in native.handles:h.remove()


def summarize(rows):
    groups=sorted({r['group'] for r in rows});idx={};group_rows=[];summary=[];paired=[];model_rows=[]
    for pos in ARMS:
        for g in groups:
            rr=[r for r in rows if r['arm']==pos and r['group']==g]
            expected=[(-1,0)] if pos=='native' else [(f,s) for f in (0,1) for s in SEEDS]
            if sorted((r['model_fold'],r['seed']) for r in rr)!=expected:raise ValueError('Incomplete four-model confirmation source')
            idx[pos,g]={m:float(np.mean([r[m] for r in rr])) for m in METRICS}
            group_rows.append(dict(arm=pos,group=g,models=len(rr),introduced_native=any(r['introduced_failure'] for r in rr),
                introduced_pre=any(r['introduced_pre_failure'] for r in rr),**idx[pos,g]))
        gg=[r for r in group_rows if r['arm']==pos]
        summary.append(dict(arm=pos,source_groups=len(groups),model_count=1 if pos=='native' else 4,
            introduced_failure_sources=sum(r['introduced_native'] for r in gg),introduced_pre_failure_sources=sum(r['introduced_pre'] for r in gg),
            **{m:float(np.mean([idx[pos,g][m] for g in groups])) for m in METRICS}))
        for f,s in ([(-1,0)] if pos=='native' else [(f,s) for f in (0,1) for s in SEEDS]):
            rr=[r for r in rows if r['arm']==pos and r['model_fold']==f and r['seed']==s]
            model_rows.append(dict(arm=pos,model_fold=f,seed=s,source_groups=len(rr),**{m:float(np.mean([r[m] for r in rr])) for m in METRICS}))
    for a,b in (('post','native'),('post','pre'),('pre','native')):
        for m in ('auc','low_iou_fraction','longest_failure_fraction','missed_native_recoveries','native_good_frame_loss','missed_pre_recoveries','pre_good_frame_loss'):
            paired.append(dict(contrast=a+'_minus_'+b,metric=m,primary=(a,b,m)==('post','native','auc'),
                **source.protocol.contrast([idx[a,g][m]-idx[b,g][m] for g in groups])))
    return group_rows,summary,paired,model_rows


def write_table(path,rows,name):
    if rows:write_csv(path,rows);return
    if name!='recovery_events':raise ValueError('Unexpected empty result '+name)
    tmp=path.with_suffix('.csv.tmp')
    with tmp.open('w',encoding='utf8',newline='') as h:csv.DictWriter(h,fieldnames=('sequence','position','model_fold','seed','reference','reference_fold','reference_seed','recovery_frame','retained')).writeheader()
    os.replace(tmp,path)


def experiment(root,plan,native,models,scope,entries,dataset,config,progress):
    tables={n:[] for n in TABLES};tables['model_scope']=scope;artifacts={}
    for name in ('source_receipt.json','confirmation_commitment.json','exposure_receipt.json'):
        if (root/name).exists():artifacts[name]=file_hash(root/name)
    for e in plan['entries']:tables['roster'].append(dict(group=e['group'],sequence=e['sequence'],frames=len(e['frames']),annotation_sha256=e['annotation_sha256'],source_group_holdout=True))
    specs=plan['entries'][:2]
    progress.report('Zero-adapter identity on fixed confirmation sources; no metrics yet')
    for spec in specs:
        entry=entries[spec['sequence']];files=entry[0][:2];raw=source.trace(native,None,'native',files,entry[1][0],entry[3],dataset,source._Silent())
        zero=source.spatial.build(native.rt.torch,native.rt.identity['embed_dim'],native.rt.lens_z,native.rt.search_side,SEEDS[0],'matched_spatial').to(next(native.rt.net.parameters()).device).eval()
        for pos in source.POSITIONS:
            v=source.trace(native,zero,pos,files,entry[1][0],entry[3],dataset,source._Silent());source.audit(v,entry[1][0],1,pos)
            np.testing.assert_array_equal(v['boxes'],raw['boxes'])
        tables['identity'].append(dict(sequence=spec['sequence'],zero_pre_exact=True,zero_post_exact=True));progress.advance()
    for phase,workers,sequences in (('serial',1,[e['sequence'] for e in specs]),('parallel',2,[e['sequence'] for e in specs]),('full',plan['workers'],[e['sequence'] for e in plan['entries']])):
        progress.report('Frozen confirmation '+phase+'; four models separately, no ensemble')
        elapsed=runtime.run_workers(config,sequences,phase,workers,progress,target=worker_main)
        tables['execution'].append(dict(phase=phase,workers=workers,wall_seconds=elapsed,new_training_updates=0,offline=True))
        for seq in sequences:
            spec=next(e for e in plan['entries'] if e['sequence']==seq);entry=entries[seq];vv=collect(root,plan,models,spec,entry,phase,artifacts)
            for pos,f,s in vv:tables['control_replay'].append(dict(sequence=seq,phase=phase,position=pos,model_fold=f,seed=s,native_chain_exact=True))
            if phase=='parallel':
                aa=collect(root,plan,models,spec,entry,'serial',artifacts)
                for key,v in vv.items():source.previous.hardware.bridge(v,aa[key]);tables['smoke'].append(dict(sequence=seq,position=key[0],model_fold=key[1],seed=key[2],exact=True))
            if phase!='full':continue
            for (pos,f,s),v in vv.items():
                row=old.describe_trace(v,vv['native',-1,0],entry[1],seq,pos,s,f);row['model_fold']=row.pop('fold')
                references=[(ff,ss) for ff in (0,1) for ss in SEEDS] if pos=='native' else [(f,s)]
                other=[old.describe_trace(v,vv['pre',ff,ss],entry[1],seq,pos,s,f) for ff,ss in references]
                row.update(missed_pre_recoveries=float(np.mean([r['missed_native_recoveries'] for r in other])),pre_good_frame_loss=float(np.mean([r['native_good_frame_loss'] for r in other])),introduced_pre_failure=any(r['introduced_failure'] for r in other))
                tables['seed_video'].append(row)
                tables['calls'].append(dict(sequence=seq,position=pos,model_fold=f,seed=s,frames=len(v['boxes']),block_calls=int(v['block_calls'].sum()),head_calls=int(v['head_calls'].sum()),crop_calls=int(v['crop_calls'].sum()),selector_calls=int(v['selector_calls'].sum())))
                for refname,ff,ss,reftrace in [('native',-1,0,vv['native',-1,0])]+[('pre',ff,ss,vv['pre',ff,ss]) for ff,ss in references]:
                    ri=old.tracking_iou(reftrace['boxes'],entry[1][1:]);oi=old.tracking_iou(v['boxes'],entry[1][1:])
                    for ev in old.failure_events(ri):
                        if ev['recovery'] is None:continue
                        rec=ev['recovery'];tables['recovery_events'].append(dict(sequence=seq,position=pos,model_fold=f,seed=s,reference=refname,reference_fold=ff,reference_seed=ss,recovery_frame=rec+1,retained=bool((oi[rec:rec+3]>=.5).all())))
    tables['group_metrics'],tables['policy_summary'],tables['paired'],tables['model_summary']=summarize(tables['seed_video'])
    hashes={}
    for n,rr in tables.items():
        path=root/f'stage227_{n}.csv';write_table(path,rr,n);hashes[path.name]=file_hash(path)
    primary=next(r for r in tables['paired'] if r['primary']);retention=next(r for r in tables['paired'] if r['contrast']=='post_minus_pre' and r['metric']=='auc')
    if progress.done!=progress.total-1:raise ValueError(f'Incomplete confirmation work {progress.done}/{progress.total}')
    publish_identical(root/'stage227_decision.json',old.sealed(dict(schema=SCHEMA,status='REVIEW_FROZEN_CONFIRMATION',plan_fingerprint=plan['fingerprint'],
        new_training_updates=0,source_groups=28,model_count=8,full_trajectories=len(tables['seed_video']),confirmation_groups_opened=28,
        primary=primary,post_gain_nominal_ci_positive=primary['ci_low']>0,post_vs_pre_noninferior=retention['ci_low']>-plan['design']['noninferiority_margin_auc'],
        table_sha256=hashes,artifact_sha256=artifacts,interpretation='Within-dataset source-group confirmation; four frozen models evaluated separately; now exposed, no retuning or automatic adoption; pretraining overlap unverified')))
    progress.advance();verify(root);progress.report('Confirmation complete; keep this roster marked as used')


def verify(root):
    root=Path(root).resolve();runtime.guard(root);p=old.read_sealed(root/'manifest.json');d=old.read_sealed(root/'stage227_decision.json');check_code(p)
    if (d['schema']!=SCHEMA or p['schema']!=SCHEMA or d['status']!='REVIEW_FROZEN_CONFIRMATION' or d['plan_fingerprint']!=p['fingerprint']
        or (d['new_training_updates'],d['source_groups'],d['model_count'],d['full_trajectories'],d['confirmation_groups_opened'])!=(0,28,8,252,28)
        or set(d['table_sha256'])!={f'stage227_{n}.csv' for n in TABLES}):raise ValueError('Incomplete confirmation result')
    if source.previous.hardware.bind_runtime(p['runtime_binding']['source_runtime'],p['runtime'],p['runtime_binding']['bound_runtime'])!=p['runtime_binding']:raise ValueError('Changed runtime binding')
    for n,h in (d['table_sha256']|d['artifact_sha256']).items():
        path=(root/n).resolve()
        if not path.is_relative_to(root) or file_hash(path)!=h:raise ValueError('Changed confirmation artifact '+n)
    print('Stage-227 verified; confirmation consumed, REVIEW only',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage226-root',type=Path);parser.add_argument('--stage226-bundle',type=Path,default=DEFAULT226)
    parser.add_argument('--roster',type=Path,default=ROSTER);parser.add_argument('--dataset-root',type=Path)
    parser.add_argument('--checkpoint',type=Path);parser.add_argument('--gpu',type=int,default=0);parser.add_argument('--workers',type=int,choices=(1,2),default=2)
    parser.add_argument('--exposure-record',type=Path,default=REPO/'output/stage227/confirmation_exposure.json')
    parser.add_argument('--output-dir',type=Path,required=True);parser.add_argument('--check-results',action='store_true')
    args=parser.parse_args();root=args.output_dir.resolve()
    if args.check_results:verify(root);return
    if args.stage226_root is None or args.checkpoint is None:parser.error('Need frozen Stage226 model tree and original checkpoint')
    ds=source226(args.stage226_bundle);d226,p226,_=ds;source.check_code(p226)
    if old.read_sealed(args.stage226_root/'manifest.json')!=p226 or old.read_sealed(args.stage226_root/'stage226_decision.json')!=d226:raise ValueError('Wrong physical Stage226 run')
    roster=read_roster(args.roster,p226['entries']);dataset=Path(args.dataset_root or roster['root']).resolve()
    source.protocol.safe_output(root,[dataset,args.stage226_root,args.checkpoint,args.roster])
    source.protocol.safe_output(args.exposure_record,[dataset,args.stage226_root,args.checkpoint,args.roster,args.stage226_bundle])
    if root==args.exposure_record.parent.resolve():raise ValueError('Exposure record must be outside the run directory')
    with writer_lock(root):
        runtime.guard(root)
        if (root/'stage227_decision.json').exists():verify(root);return
        if not (root/'manifest.json').exists() and any(p.name not in ('collect.lock','confirmation_commitment.json','exposure_receipt.json') for p in root.iterdir()):raise ValueError('Use independent confirmation output')
        code=dict(p226['code_sha256'])
        for n in ('tools/stage227_confirmation.py','tools/stage79_confirmation.py','tools/run_stage227_confirmation.sh'):code[n]=file_hash(REPO/n)
        commitment=old.sealed(dict(schema=SCHEMA,source226=d226['fingerprint'],roster=roster['fingerprint'],code_sha256=code,protocol_sha256=file_hash(PROTOCOL),
            model_policy='all 2 folds x 2 seeds per position, no selection, no ensemble',noninferiority_margin_auc=.1))
        publish_identical(root/'confirmation_commitment.json',commitment)
        exposure=record_exposure(args.exposure_record,commitment['fingerprint'],root)
        publish_identical(root/'exposure_receipt.json',old.sealed(dict(commitment=commitment['fingerprint'],record_path=str(args.exposure_record.resolve()),record_sha256=file_hash(args.exposure_record),first_output_root=exposure['first_output_root'],treat_as_used=True)))
        sf=sum(min(4,e['frames']-1) for e in roster['sequences'][:2])
        progress=OverallProgress('Stage-227',sum(e['frames'] for e in roster['sequences'])+28+2+18*sf+9*21075+1,unit='work')
        progress.report('Hashing sealed confirmation inputs; dataset now enabled for this fixed design')
        specs=prepare_entries(dataset,roster,progress)
        import torch
        import stage192_development_grid_rescue as device
        torch.set_num_threads(1);actual=device.old.base.s103.s76.device_runtime(dict(runtime_identity=p226['runtime']),torch,args.gpu)
        prior=old.read_sealed(root/'manifest.json') if (root/'manifest.json').exists() else None
        binding=source.previous.hardware.bind_runtime(p226['runtime'],actual,None if prior is None else prior['runtime'])
        plan=old.sealed(dict(schema=SCHEMA,entries=specs,training_folds=p226['folds'],runtime=actual,runtime_binding=binding,workers=args.workers,
            source226=d226['fingerprint'],source226_bundle_sha256=file_hash(args.stage226_bundle),roster=roster['fingerprint'],dataset=str(dataset),
            code_sha256=code,protocol_sha256=file_hash(PROTOCOL),commitment=commitment['fingerprint'],exposure_record_sha256=file_hash(args.exposure_record),
            design=dict(new_training_updates=0,noninferiority_margin_auc=.1,aggregation='four model metrics within source, then source equal',external_dataset=False,pretraining_overlap_verified=False)))
        publish_identical(root/'manifest.json',plan)
        config=dict(root=str(root),source226=str(args.stage226_root.resolve()),bundle=str(args.stage226_bundle.resolve()),dataset=str(dataset),checkpoint=str(args.checkpoint.resolve()),gpu=args.gpu)
        entries,_=load_entries(config,plan);native=runtime.open_runtime(config,plan,'stage227_frozen_confirmation')
        try:
            models,scope,verified=load_bound_models(config,native,ds)
            if any(set(r['training_fit_groups'].split('|'))&{e['group'] for e in specs} for r in scope):raise ValueError('Confirmation model trained on confirmation source')
            publish_identical(root/'source_receipt.json',old.sealed(dict(plan_fingerprint=plan['fingerprint'],models=verified,source226_root=config['source226'],roster_sha256=file_hash(args.roster))))
            experiment(root,plan,native,models,scope,entries,dataset,config,progress)
        finally:
            for h in native.handles:h.remove()


if __name__=='__main__':main()
