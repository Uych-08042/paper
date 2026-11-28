"""Matched spatial-quality gradient experiment on frozen prefix/parent caches."""
import argparse
import csv
import hashlib
import io
import json
import re
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
REPO=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(REPO/'tools'),str(REPO/'tracking')]
import stage208_state_interaction as base
import stage209_reference_common as reference
import stage215_same_model_replay as hardware
import stage222_localization_evidence as evidence
import stage223_quality_model as model_code
from stage27_uav_collect import writer_lock
from stage27_uav_common import publish_identical
from stage4_common import file_hash, fingerprint, write_csv
from experiment_progress import OverallProgress

old=base.old
SCHEMA='stage223_cached_quality_gradient_v1'
PROTOCOL=REPO/'docs/experiments/06_sgla_uav_tracking/STAGE223_SPATIAL_QUALITY_GRADIENT.md'
BUNDLE222=REPO/'docs/experiments/06_sgla_uav_tracking/results/stage222_results_20261128T163715Z_495089.txt'
TABLES=('scope','training','control_replay','cells','group_metrics','policy_summary','paired','execution')
ARMS=model_code.ARMS
METRICS=('output_iou','standard_iou','dense_best_iou','quality_readout_gain','good_fraction','severe_fraction','native_good_loss','native_good_to_severe','grid_good_fraction')


def nonfinite(root, metadata, step):
    publish_identical(root/'nonfinite_failure.json',old.sealed(dict(schema=SCHEMA,metadata=metadata,step=step,status='FAILED_NONFINITE')))
    raise FloatingPointError('Nonfinite Stage-223 computation; diagnostic sealed')


def reviewed222():
    raw=BUNDLE222.read_bytes()
    if hashlib.sha256(raw).hexdigest()!='2ed7576ddf32a44537b59c3a51e4babf6d4ed0005e18ec90d73e0a4e4ad71129':
        raise ValueError('Need exact reviewed Stage-222 packet')
    marks=list(re.finditer(rb'(?:^|\r?\n)===== ([\w.]+) =====\r?\n',raw))
    parts={m[1].decode():raw[m.end():marks[i+1].start() if i+1<len(marks) else len(raw)] for i,m in enumerate(marks)}
    d,p=[json.loads(parts[n]) for n in ('stage222_decision.json','manifest.json')]
    if d['fingerprint']!='79f6d1cdef5eff2bd64666ac30afbc961d477a5c47c57ec591445e3717f0c071' or d['plan_fingerprint']!=p['fingerprint'] or any(old.sealed({k:v for k,v in a.items() if k!='fingerprint'})!=a for a in (d,p)):
        raise ValueError('Changed evidence identity')
    if set(parts)!={'stage222_decision.json','manifest.json',*d['table_sha256']} or len(parts)!=len(marks):
        raise ValueError('Wrong packet inventory')
    for n,h in d['table_sha256'].items():
        b=parts[n]
        if not any(hashlib.sha256(v).hexdigest()==h for v in (b,b[:-1],b[:-2])):
            raise ValueError('Changed evidence table')
    return d,p


def runtime_binding(expected, actual, previous=None):
    result=hardware.bind_runtime(expected,actual,previous)
    result['reference_policy']='Frozen prefix banks, same-card raw decode controls; no new image/full-trajectory replay'
    return result


def tensor_batch(rt, bank, batch):
    return {k:rt.torch.as_tensor(np.stack([bank[g][k][i] for g,i in batch]),device=next(rt.net.parameters()).device,dtype=rt.torch.float32)
            for k in ('tokens','target','parent','factor','image_hw','truth')}


def train(root, plan, native, bank, fold, seed, arm, progress, artifacts):
    rt,torch=native.rt,native.rt.torch
    if set(bank)!=set(fold['fit']) or set(bank)&set(fold['held']):
        raise ValueError('Training bank must contain outer-fit sources only')
    model=model_code.build(torch,rt.identity['embed_dim'],rt.lens_z,rt.search_side,seed,arm).to(next(rt.net.parameters()).device).eval()
    initial=old.model_digest(model); adapter_initial=old.model_digest(model.adapter)
    draws=base.common.source.common.protocol.draws_for(fold,seed,{g:len(v['frame_id']) for g,v in bank.items()})
    meta=dict(plan_fingerprint=plan['fingerprint'],fold=fold['fold'],seed=seed,arm=arm,fit=fold['fit'],held=fold['held'],
              draws_sha256=fingerprint(draws),initial_sha256=initial,updates=256)
    path=root/'training'/f"f{fold['fold']}__s{seed}__{arm}.pt"
    saved=old.load_model(torch,path,meta)
    if saved is not None:
        model.load_state_dict(saved['state']);scope=saved['scope']
        if old.model_digest(model)!=scope['state_sha256']:
            raise ValueError('Changed committed model')
        old.record(root,path,artifacts);old.reused_work(progress,256)
        return model.requires_grad_(False),scope,saved['history']
    adapter_params=list(model.adapter.parameters());quality_params=list(model.quality.parameters())
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-5,weight_decay=1e-4)
    history=[]; max_path=0.; quality_grad=0.
    for step,batch in enumerate(draws,1):
        if any(g not in fold['fit'] or g in fold['held'] for g,i in batch):raise ValueError('Held training sample')
        opt.zero_grad(set_to_none=True)
        with model_code.Calls(rt,model) as calls:
            loss,local,quality,layers=model_code.objective(rt,model,arm,tensor_batch(rt,bank,batch))
            calls.check(layers,1)
        if not torch.isfinite(loss):nonfinite(root,meta,step)
        probe=model_code.quality_adapter_gradient(torch,quality,model) if step in (1,2,256) else None
        if probe is not None:max_path=max(max_path,probe)
        loss.backward()
        # Separate groups prevent detached auxiliary gradients changing adapter clipping.
        try:
            ag=float(torch.nn.utils.clip_grad_norm_(adapter_params,1.,error_if_nonfinite=True))
            qg=float(torch.nn.utils.clip_grad_norm_(quality_params,1.,error_if_nonfinite=True)) if arm!='localization' else 0.
        except RuntimeError:
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):nonfinite(root,meta,step)
            raise
        quality_grad=max(quality_grad,qg)
        if any(p.grad is not None for p in rt.net.parameters()):raise ValueError('Gradient reached frozen native parameters')
        opt.step()
        if any(not torch.isfinite(p).all() for p in model.parameters()):nonfinite(root,meta,step)
        history.append(dict(fold=fold['fold'],seed=seed,arm=arm,step=step,loss=float(loss.detach()),localization_loss=float(local.detach()),
                            quality_loss=float(quality.detach()),adapter_gradient_norm=ag,quality_gradient_norm=qg,quality_adapter_probe=probe,
                            candidate_batch_calls=len(set(layers.tolist())),candidate_examples=len(batch),selector_calls=1,quality_examples=len(batch)))
        progress.advance()
    native.assert_frozen()
    if old.model_digest(model.adapter)==adapter_initial or (arm=='joint' and max_path<=0) or (arm!='joint' and max_path!=0) or (arm!='localization' and quality_grad<=0):
        raise ValueError('Required gradient path inactive or unexpected')
    scope=dict(fold=fold['fold'],seed=seed,arm=arm,initial_sha256=initial,initial_adapter_sha256=adapter_initial,
               state_sha256=old.model_digest(model),adapter_sha256=old.model_digest(model.adapter),draws_sha256=meta['draws_sha256'],updates=256,examples=1024,
               trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),quality_adapter_gradient_max=max_path,
               quality_gradient_max=quality_grad,frozen_native_unchanged=True)
    old.save_model(torch,path,dict(state={k:v.detach().cpu() for k,v in model.state_dict().items()},scope=scope,history=history),meta)
    old.record(root,path,artifacts)
    return model.requires_grad_(False),scope,history


def readout(rt, model, data, progress):
    torch=rt.torch;device=next(rt.net.parameters()).device;rows=[]
    with torch.no_grad(),model_code.Calls(rt,model) as calls:
        for i,array in enumerate(data['tokens']):
            calls.reset()
            token=torch.as_tensor(array[None],device=device);layer=int(model_code.spatial.chosen(rt,token)[0])
            if layer!=int(data['native_layer'][i]):raise ValueError('Original route changed on cached prefix')
            # Both candidates use the same frozen selected block and CENTER.
            raw=rt.candidate(token,layer)
            def grid(out):
                return base.previous.common.old.dense_image_boxes(out['size_map'][0].cpu().numpy(),out['offset_map'][0].cpu().numpy(),
                       data['parent'][i],data['factor'][i],rt.tracker.params.search_size,data['image_hw'][i])
            rawgrid=grid(raw);rawcell=int((raw['score_map']*rt.tracker.output_window).flatten().argmax())
            error=float(np.max(np.abs(rawgrid[rawcell]-data['native_box'][i])))
            if error>1e-3:raise ValueError('Raw decode differs from frozen native box by more than 0.001px')
            encoded=model.adapter.adapt(token)
            features=rt.backbone.blocks[layer-1](encoded)
            features=rt.backbone.norm(rt.s1.recover_tokens(features,rt.lens_z,rt.lens_x,mode=rt.backbone.cat_mode))
            out=rt.net.forward_head(features)
            search=features[:,-rt.lens_x:].transpose(1,2).reshape(1,features.shape[-1],rt.search_side,rt.search_side)
            score=model.score(search,out['score_map']);candidate=grid(out)
            calls.check(torch.tensor([layer]),2)
            cell=int((score*rt.tracker.output_window).flatten().argmax());standard=int((out['score_map']*rt.tracker.output_window).flatten().argmax())
            gt=data['truth'][i];ious=old.tracking_iou(candidate,gt);native_iou=float(old.tracking_iou(data['native_box'][i],gt))
            row=dict(frame=int(data['frame_id'][i]),layer=layer,native_iou=native_iou,output_iou=float(ious[cell]),standard_iou=float(ious[standard]),
                     dense_best_iou=float(ious.max()),selected_cell=cell,standard_cell=standard,raw_box_max_error=error,
                     selected_block_examples=2,head_examples=2,selector_calls=1,quality_examples=1,prefix_calls=0,crop_calls=0)
            rows.append(row);progress.advance()
    return rows


def metrics(rows):
    ni=np.array([r['native_iou'] for r in rows]);y=np.array([r['output_iou'] for r in rows]);st=np.array([r['standard_iou'] for r in rows]);best=np.array([r['dense_best_iou'] for r in rows])
    return dict(output_iou=float(y.mean()),standard_iou=float(st.mean()),dense_best_iou=float(best.mean()),quality_readout_gain=float((y-st).mean()),
                good_fraction=float((y>=.5).mean()),severe_fraction=float((y<.2).mean()),native_good_loss=float(np.where(ni>=.5,np.maximum(ni-y,0),0).mean()),
                native_good_to_severe=float(((ni>=.5)&(y<.2)).mean()),grid_good_fraction=float((best>=.5).mean()))


def summarize(rows):
    summary=[];paired=[]
    for split in ('fit','held'):
        rr=[r for r in rows if r['split']==split];groups=sorted({r['group'] for r in rr})
        idx={}
        for arm in ARMS:
            for g in groups:
                sub=[r for r in rr if r['group']==g and r['arm']==arm]
                if sorted(r['seed'] for r in sub)!=[2132,2133]:raise ValueError('Incomplete readout seed grid')
                idx[arm,g]={k:float(np.mean([r[k] for r in sub])) for k in METRICS}
            summary.append(dict(split=split,arm=arm,groups=len(groups),**{k:float(np.mean([idx[arm,g][k] for g in groups])) for k in METRICS}))
        for a,b in (('joint','detached'),('joint','localization'),('detached','localization')):
            for metric in METRICS:
                paired.append(dict(split=split,contrast=a+'_minus_'+b,metric=metric,primary=(split,a,b,metric)==('held','joint','detached','output_iou'),
                                   **base.common.source.common.protocol.contrast([idx[a,g][metric]-idx[b,g][metric] for g in groups])))
    return summary,paired


def experiment(root,plan,native,bank,conditions,t208):
    rt=native.rt;rt.net.eval().requires_grad_(False)
    n=sum(len(v['frame_id']) for v in bank.values())
    progress=OverallProgress('Stage-223',12*256+12*n+1,unit='steps');progress.report('Matched cached spatial-quality training')
    tables={k:[] for k in TABLES};artifacts={};start=perf_counter()
    for fold in plan['folds']:
        for seed in (2132,2133):
            models={};scopes=[]
            for arm in ARMS:
                model,scope,history=train(root,plan,native,conditions[fold['fold'],seed]['own_pair'],fold,seed,arm,progress,artifacts)
                models[arm]=model;scopes.append(scope);tables['scope'].append(scope);tables['training'].extend(history)
            for k in ('initial_sha256','initial_adapter_sha256','draws_sha256','updates','examples'):
                if len({s[k] for s in scopes})!=1:raise ValueError('Unmatched training '+k)
            if scopes[0]['adapter_sha256']!=scopes[1]['adapter_sha256']:
                raise ValueError('Detached quality task indirectly altered adapter updates')
            ref=next(r for r in t208['scope_summary'] if int(r['fold'])==fold['fold'] and int(r['seed'])==seed and r['training_condition']=='own_pair' and r['arm']=='matched_spatial')
            tables['control_replay'].append(dict(fold=fold['fold'],seed=seed,localization_detached_adapter_exact=True,
                historical208_adapter_exact=scopes[0]['adapter_sha256']==ref['state_sha256'],historical208_adapter_sha256=ref['state_sha256'],
                current_adapter_sha256=scopes[0]['adapter_sha256'],note='Historical model equality recorded; same-card matched controls define primary comparison'))
            progress.report('Fixed native-parent readout; no new feedback')
            for arm,model in models.items():
                digest=old.model_digest(model)
                for g,data in bank.items():
                    meta=dict(plan_fingerprint=plan['fingerprint'],fold=fold['fold'],seed=seed,arm=arm,group=g,state_sha256=digest)
                    path=root/'readout'/f"f{fold['fold']}__s{seed}__{arm}__{g}.npz"
                    def compute():
                        rows=readout(rt,model,data,progress)
                        return {k:np.asarray([r[k] for r in rows]) for k in rows[0]}
                    v,reused=old.cache(path,meta,compute)
                    if reused:old.reused_work(progress,len(data['frame_id']))
                    np.testing.assert_array_equal(v['frame'],data['frame_id'])
                    rows=[{k:a[i].item() for k,a in v.items()} for i in range(len(v['frame']))]
                    common=dict(fold=fold['fold'],seed=seed,arm=arm,group=g,split='fit' if g in fold['fit'] else 'held')
                    tables['cells'].extend(dict(common,**r) for r in rows)
                    tables['group_metrics'].append(dict(common,samples=len(rows),**metrics(rows)))
                    old.record(root,path,artifacts)
                if old.model_digest(model)!=digest:raise ValueError('Evaluation changed model')
            native.assert_frozen()
    tables['policy_summary'],tables['paired']=summarize(tables['group_metrics'])
    tables['execution']=[dict(device=plan['runtime']['tracker']['device'],seconds=perf_counter()-start,image_reads=0,new_full_trajectories=0,confirmation_groups_opened=0,
                              optimizer_updates=len(tables['training']),cached_selected_block_examples=sum(r['selected_block_examples'] for r in tables['cells']),
                              cached_head_examples=sum(r['head_examples'] for r in tables['cells']),prefix_calls=0,crop_calls=0)]
    if (root/'source_receipt.json').exists():artifacts['source_receipt.json']=file_hash(root/'source_receipt.json')
    hashes={}
    for n,rows in tables.items():
        path=root/f'stage223_{n}.csv';write_csv(path,rows);hashes[path.name]=file_hash(path)
    d=old.sealed(dict(schema=SCHEMA,status='REVIEW_SPATIAL_QUALITY_GRADIENT',plan_fingerprint=plan['fingerprint'],new_training_updates=len(tables['training']),new_image_reads=0,
        new_full_trajectories=0,confirmation_groups_opened=0,primary=[r for r in tables['paired'] if r['primary']],table_sha256=hashes,artifact_sha256=artifacts))
    if progress.done!=progress.total-1:raise ValueError('Incomplete progress budget')
    publish_identical(root/'stage223_decision.json',d);progress.advance();progress.report('Complete');verify(root)


def verify(root):
    root=Path(root).resolve();base.guard(root);p=old.read_sealed(root/'manifest.json');d=old.read_sealed(root/'stage223_decision.json')
    if p['schema']!=SCHEMA or d['schema']!=SCHEMA or d['plan_fingerprint']!=p['fingerprint'] or d['new_training_updates']!=3072 or len(d['primary'])!=1 or d['status']!='REVIEW_SPATIAL_QUALITY_GRADIENT' or any(d[k]!=0 for k in ('new_image_reads','new_full_trajectories','confirmation_groups_opened')):
        raise ValueError('Incomplete experiment')
    if set(d['table_sha256'])!={f'stage223_{n}.csv' for n in TABLES}:raise ValueError('Wrong table inventory')
    for n,h in (d['table_sha256']|d['artifact_sha256']).items():
        path=(root/n).resolve()
        if not path.is_relative_to(root) or file_hash(path)!=h:raise ValueError('Changed experiment artifact')
    for n,h in p['code_sha256'].items():
        if file_hash(REPO/n)!=h:raise ValueError('Changed dependency '+n)
    if file_hash(PROTOCOL)!=p['protocol_sha256']:raise ValueError('Changed protocol')
    print('Stage-223 verified; cached fixed-state readout, not full-video AUC',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    keys=(194,207,76,89,93,121,170,188,191)
    for k in keys:parser.add_argument(f'--stage{k}-root',type=Path)
    parser.add_argument('--checkpoint',type=Path);parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--output-dir',required=True,type=Path);parser.add_argument('--check-results',action='store_true')
    args=parser.parse_args();root=args.output_dir.resolve()
    if args.check_results:verify(root);return
    if args.checkpoint is None or any(getattr(args,f'stage{k}_root') is None for k in keys):parser.error('Need original checkpoint and frozen feature/dataset roots')
    base.common.source.common.protocol.safe_output(root,[args.checkpoint,*[getattr(args,f'stage{k}_root') for k in keys],BUNDLE222.parent])
    with writer_lock(root):
        base.guard(root)
        if not (root/'manifest.json').exists() and any(p.name!='collect.lock' for p in root.iterdir()):raise ValueError('Use an empty experiment directory')
        if (root/'stage223_decision.json').exists():verify(root);return
        d222,p222=reviewed222();d208,p208,t208=reference.source208(REPO/'docs/experiments/06_sgla_uav_tracking/results/stage208_results_20261126T095430Z_1911332.txt')
        d207,p207,t207=base.common.source207(base.DEFAULT_BUNDLE);base.source.verify(args.stage207_root.resolve())
        if old.read_sealed(args.stage207_root/'manifest.json')!=p207 or old.read_sealed(args.stage207_root/'stage207_decision.json')!=d207:raise ValueError('Physical Stage-207 changed')
        p194,d194,reader,_=base.previous.inputs.load_source(args.stage194_root.resolve())
        for p in (p208,p207,p194):
            if any(p[k]!=p222[k] for k in ('entries','folds')):raise ValueError('Source roster/splits changed')
        import torch
        import stage192_development_grid_rescue as sources
        torch.set_num_threads(1)
        actual=sources.old.base.s103.s76.device_runtime(dict(runtime_identity=p208['runtime']),torch,args.gpu)
        existing=old.read_sealed(root/'manifest.json') if (root/'manifest.json').exists() else None
        binding=runtime_binding(p208['runtime'],actual,None if existing is None else existing['runtime'])
        code={n:file_hash(REPO/n) for n in p208['code_sha256']}
        base.check_code(p208)
        for n in ('tools/stage223_quality_model.py','tools/stage223_quality_experiment.py','tools/run_stage223_quality_gradient.sh','tools/stage209_reference_common.py','tools/stage215_same_model_replay.py'):
            code[n]=file_hash(REPO/n)
        plan=old.sealed(dict(schema=SCHEMA,source_stage222=d222['fingerprint'],source_stage208=d208['fingerprint'],source_stage207=d207['fingerprint'],
                             entries=p208['entries'],folds=p208['folds'],runtime=actual,runtime_binding=binding,code_sha256=code,protocol_sha256=file_hash(PROTOCOL),
                             design=dict(updates=256,batch=4,learning_rate=1e-5,weight_decay=1e-4,gradient_clip_per_group=1.,quality_weight=1.,initialization='fresh identical zero spatial/quality output residuals'),
                             policy='Frozen shared native-parent prefix bank; train on frozen fit own-pair support only; no state writeback'))
        publish_identical(root/'manifest.json',plan)
        config=dict(root=str(root),checkpoint=str(args.checkpoint.resolve()),gpu=args.gpu,source_paths={str(k):str(getattr(args,f'stage{k}_root').resolve()) for k in sources.SOURCES})
        entries,dataset=base.load_entries(config,plan);base.common.source.common.protocol.safe_output(root,[dataset])
        native=base.open_runtime(config,plan,'stage223_cached_training')
        try:
            rt=native.rt
            if (rt.identity['embed_dim'],rt.lens_z,rt.lens_x,rt.search_side)!=(192,64,256,16):raise ValueError('Original token layout changed')
            bank={}
            for spec in p194['entries']:
                v=reader.arrays(f"features/{spec['sequence']}.npz",dict(plan_fingerprint=p194['fingerprint'],sequence=spec['sequence'],kind='native_parent_prefix'))
                np.testing.assert_array_equal(v['frame_id'],spec['sample_frames']);bank[spec['group']]=v
            verified={}
            bank,conditions,support,sampling=base.common.paired_inputs(args.stage207_root.resolve(),d207,p207,t207,bank,entries,rt.tracker.params.search_size,verified)
            receipt=old.sealed(dict(plan_fingerprint=plan['fingerprint'],features=reader.verified,stage207=verified,support=support,sampling=sampling,source222_packet_sha256=file_hash(BUNDLE222)))
            publish_identical(root/'source_receipt.json',receipt)
            experiment(root,plan,native,bank,conditions,t208)
        finally:
            for h in native.handles:h.remove()


if __name__=='__main__':main()
