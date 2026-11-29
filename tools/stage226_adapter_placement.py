"""Matched pre/post-candidate adapters with native feedback and audited cost."""
import argparse
from contextlib import ExitStack,redirect_stdout,redirect_stderr
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import os
from time import perf_counter
import traceback
from unittest.mock import patch
import numpy as np
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO/'tools'),str(REPO/'tracking')]
import stage225_state_feedback as previous
from stage27_uav_collect import writer_lock
from stage27_uav_common import publish_identical
from stage4_common import file_hash,fingerprint,write_csv
from experiment_progress import OverallProgress

old = previous.old
runtime = previous.runtime
train_code = runtime.previous
spatial = train_code.spatial
PRE_OBJECTIVE = spatial.objective
protocol = previous.c.protocol
SEEDS = previous.c.SEEDS
POSITIONS = ('pre','post')
ARMS = ('native',*POSITIONS)
SCHEMA = 'stage226_adapter_placement_native_feedback_v1'
PROTOCOL = REPO/'docs/experiments/06_sgla_uav_tracking/STAGE226_ADAPTER_PLACEMENT.md'
DEFAULT225 = previous.RESULTS/'stage225_results_20261129T150257Z_1056301.txt'
SHA225 = '7e64377dea00491c8947e7fc7b16bfca9315eb9e75f81121159bba0746e9f114'
TABLES = ('source_support','scope','training','fit_pool','identity','smoke','source_replay','seed_video',
          'policy_summary','paired','calls','recovery_events','latency','latency_summary','execution')
METRICS = (*protocol.METRICS,'missed_pre_recoveries','pre_good_frame_loss')


def source225(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SHA225:raise ValueError('Need exact reviewed Stage-225 bundle')
    ms = list(re.finditer(rb'(?:^|\r?\n)===== ([\w.]+) =====\r?\n',raw))
    pp = {m[1].decode():raw[m.end():ms[i+1].start() if i+1<len(ms) else len(raw)] for i,m in enumerate(ms)}
    d,p = json.loads(pp['stage225_decision.json']),json.loads(pp['manifest.json'])
    for v in (d,p):
        if old.sealed({k:w for k,w in v.items() if k!='fingerprint'})!=v:raise ValueError('Changed source fingerprint')
    if (len(pp)!=len(ms) or set(pp)!={'manifest.json','stage225_decision.json',*d['table_sha256']}
        or d['full_evaluation_trajectories']!=342 or d['new_training_updates']!=0 or d['confirmation_groups_opened']!=0):raise ValueError('Changed source scope')
    for n,h in d['table_sha256'].items():
        b = pp[n]
        if not any(hashlib.sha256(v).hexdigest()==h for v in (b,b[:-1],b[:-2])):raise ValueError('Changed source table '+n)
    return d,p


def check_code(plan):
    for n,h in plan['code_sha256'].items():
        if file_hash(REPO/n)!=h:raise ValueError('Changed frozen dependency '+n)
    if file_hash(PROTOCOL)!=plan['protocol_sha256']:raise ValueError('Changed Stage-226 protocol')


def head(rt,tokens,heatmap=None):
    tokens = rt.s1.recover_tokens(tokens,rt.lens_z,rt.lens_x,mode=rt.backbone.cat_mode)
    return rt.net.forward_head(rt.backbone.norm(tokens),heatmap)


def post_objective(rt,model,tokens,reference,target):
    from stage18_tracking_loss import _center_heatmap,tracking_loss
    torch = rt.torch;layers = spatial.chosen(rt,tokens);terms = [];calls = 0
    for layer in sorted(set(layers.tolist())):
        mask = layers==layer
        with torch.no_grad():feature = rt.backbone.blocks[layer-1](tokens[mask])
        encoded = model.adapt(feature,reference[mask] if reference is not None else None)
        heatmap,_ = _center_heatmap(torch,target[mask],rt.search_side,rt.search_side)
        loss,_ = tracking_loss(torch,head(rt,encoded,heatmap[:,0]),target[mask])
        terms.append(loss*int(mask.sum())/len(tokens));calls+=1
    return sum(terms),layers,calls


def pair_bank(raw,fold,seed,sampling):
    result = {};support = []
    for g in fold['fit']:
        rows = [r for r in sampling if int(r['fold'])==fold['fold'] and int(r['seed'])==seed and r['group']==g]
        if [int(r['frame']) for r in rows]!=list(raw[g]['frame_id']):raise ValueError('Changed paired frame support')
        mask = np.asarray([str(r['paired'])=='True' for r in rows])
        if not mask.any():raise ValueError('Empty frozen paired source')
        result[g] = {k:np.asarray(v)[mask] for k,v in raw[g].items()}
        support.append(dict(fold=fold['fold'],seed=seed,group=g,frames=int(mask.sum()),
            frame_sha256=fingerprint(result[g]['frame_id'].tolist()),held=False))
    return result,support


def fit_pool(root,plan,native,model,bank,fold,seed,position,phase,progress,artifacts):
    rt = native.rt;path = root/'fit_pool'/f'f{fold["fold"]}__s{seed}__{position}__{phase}.npz'
    meta = dict(plan_fingerprint=plan['fingerprint'],state_sha256=old.model_digest(model),fold=fold['fold'],seed=seed,position=position,phase=phase)
    def compute():
        means = []
        with rt.torch.no_grad():
            for g in fold['fit']:
                losses = []
                for i in range(len(bank[g]['frame_id'])):
                    x = rt.torch.as_tensor(bank[g]['tokens'][i:i+1],device=next(rt.net.parameters()).device,dtype=rt.torch.float32)
                    y = rt.torch.as_tensor(bank[g]['target'][i:i+1],device=x.device,dtype=rt.torch.float32)
                    fn = PRE_OBJECTIVE if position=='pre' else post_objective
                    loss,_,_ = fn(rt,model,x,None,y);losses.append(float(loss));progress.advance()
                means.append(np.mean(losses))
        return dict(group_loss=np.asarray(means))
    v,reused = old.cache(path,meta,compute)
    if reused:old.reused_work(progress,sum(len(v['frame_id']) for v in bank.values()))
    old.record(root,path,artifacts)
    return dict(fold=fold['fold'],seed=seed,position=position,phase=phase,groups=len(fold['fit']),
        states=sum(len(v['frame_id']) for v in bank.values()),source_equal_task=float(v['group_loss'].mean()))


def fit(root,plan,native,bank,fold,seed,position,expected,progress,artifacts):
    # The old optimizer, loss, schedule, gradient checks and checkpoint format are unchanged.
    fn = PRE_OBJECTIVE if position=='pre' else post_objective
    refs = {g:np.zeros((native.rt.lens_z,native.rt.identity['embed_dim']),np.float32) for g in bank}
    local = {}
    with patch.object(spatial,'objective',fn):
        model,scope,history = train_code.fit(root/position,plan,native,bank,refs,fold,seed,'matched_spatial',progress,local)
    for name,h in local.items():artifacts[position+'/'+name] = h
    if any(scope[k]!=expected[k] for k in ('initial_sha256','draws_sha256','trainable_parameters','updates','examples')):
        raise ValueError('Training opportunity differs from frozen pre control')
    if position=='pre' and scope['state_sha256']!=expected['state_sha256']:
        raise ValueError('Retrained pre adapter does not exactly reproduce frozen weights')
    return model,dict(scope,position=position),[dict(r,position=position) for r in history]


def trace(native,model,position,files,initial,reader,dataset,progress):
    rt = native.rt;native.initialize(reader(dataset,files[0]),initial);parent = np.asarray(initial,float);rows = []
    counts = dict(block=np.zeros(12,int),head=0,selector=0);captured = {}
    def block_hook(i):
        def called(m,a,o):
            counts['block'][i]+=1
            if i==5:captured['prefix'] = o.detach().clone()
            if i>=6:captured['candidate'] = o.detach().clone()
        return called
    def counted(name):
        def called(*a):counts[name]+=1
        return called
    with ExitStack() as stack:
        for i,b in enumerate(rt.backbone.blocks):stack.callback(b.register_forward_hook(block_hook(i)).remove)
        stack.callback(rt.net.box_head.register_forward_hook(counted('head')).remove)
        stack.callback(rt.backbone.MLP.register_forward_hook(counted('selector')).remove)
        for frame,file in enumerate(files[1:],1):
            captured.clear();counts['block'][:]=0;counts['head']=counts['selector']=0
            image = reader(dataset,file);ns = rt.tracker.track.__func__.__globals__;sampler = ns['sample_target'];factors = []
            def sampled(*a,**kw):
                out = sampler(*a,**kw);factors.append(float(out[1]));return out
            train_code.sync(rt);start = perf_counter()
            with patch.dict(ns,sample_target=sampled):raw = native.step(image,parent)
            if len(factors)!=1 or counts['head']!=1 or counts['selector']!=1:raise ValueError('Changed native readout path')
            if position=='native':box = raw['box']
            else:
                with rt.torch.no_grad():
                    if position=='pre':out = rt.candidate(model.adapt(captured['prefix'],None),raw['layer'])
                    else:out = head(rt,model.adapt(captured['candidate'],None))
                    box = previous.dual.decode(rt,out,factors[0],parent,image)
            rt.tracker.state = np.asarray(raw['box']).tolist();train_code.sync(rt)
            rows.append(dict(frame_id=frame,parent=parent.copy(),boxes=box,reference_boxes=raw['box'],next_parent=raw['box'],layer=raw['layer'],
                block_calls=counts['block'].copy(),head_calls=counts['head'],selector_calls=counts['selector'],crop_calls=len(factors),pipeline_ms=1000*(perf_counter()-start)))
            parent = np.asarray(raw['box'],float);progress.advance()
    return {k:np.asarray([r[k] for r in rows]) for k in rows[0]}


def audit(v,initial,n,position):
    np.testing.assert_array_equal(v['frame_id'],np.arange(1,n+1))
    for k in ('boxes','reference_boxes','parent','next_parent'):
        if v[k].shape!=(n,4) or not np.isfinite(v[k]).all() or (v[k][:,2:]<=0).any():raise ValueError('Invalid trace '+k)
    np.testing.assert_array_equal(v['next_parent'],v['reference_boxes'])
    np.testing.assert_array_equal(v['parent'],np.vstack((initial,v['next_parent'][:-1])))
    if not np.isin(v['layer'],range(7,13)).all():raise ValueError('Changed route')
    calls = np.zeros((n,12),int);calls[:,:6]=1;calls[np.arange(n),v['layer']-1] = 2 if position=='pre' else 1
    np.testing.assert_array_equal(v['block_calls'],calls)
    for k,cnt in (('head_calls',1 if position=='native' else 2),('selector_calls',1),('crop_calls',1)):
        np.testing.assert_array_equal(v[k],np.full(n,cnt,int))


def jobs(plan,spec,models):
    fold = next(f['fold'] for f in plan['folds'] if spec['group'] in f['held'])
    return fold,[('native',0,None)]+[(pos,s,models[fold,s,pos]) for pos in POSITIONS for s in SEEDS]


def evaluate(root,plan,native,models,spec,entry,dataset,progress,phase):
    files,gt,_,reader,_ = entry
    if phase!='full':files = files[:5]
    fold,work = jobs(plan,spec,models)
    for pos,seed,model in work:
        path = previous.dual.path_for(root,phase,spec['sequence'],seed,pos)
        meta = previous.dual.meta_for(plan,spec['sequence'],fold,seed,pos,model,phase)
        v,reused = old.cache(path,meta,lambda:trace(native,model,pos,files,gt[0],reader,dataset,progress))
        if reused:old.reused_work(progress,len(files)-1)
        audit(v,gt[0],len(files)-1,pos)
        if model is not None and old.model_digest(model)!=meta['model_sha256']:raise ValueError('Mutated trained adapter')
    native.assert_frozen()


def collect(root,plan,models,spec,entry,phase,artifacts):
    fold,work = jobs(plan,spec,models);result = {};n = len(entry[0])-1 if phase=='full' else min(4,len(entry[0])-1)
    for pos,s,m in work:
        path = previous.dual.path_for(root,phase,spec['sequence'],s,pos)
        v = previous.dual.required(path,previous.dual.meta_for(plan,spec['sequence'],fold,s,pos,m,phase));audit(v,entry[1][0],n,pos)
        old.record(root,path,artifacts);result[pos,s]=v
    raw = result['native',0]
    for key,v in result.items():
        for a,b in (('parent','parent'),('reference_boxes','boxes'),('next_parent','boxes'),('layer','layer')):
            np.testing.assert_array_equal(v[a],raw[b],err_msg='Native chain changed '+str(key))
    return result


def load_models(root,plan,native):
    result = {};rt = native.rt
    for fold in plan['folds']:
        for s in SEEDS:
            for pos in POSITIONS:
                path = root/pos/'training'/f'f{fold["fold"]}__s{s}__matched_spatial.pt'
                meta = old.read_sealed(path.with_suffix('.receipt.json'))['metadata'];v = old.load_model(rt.torch,path,meta)
                expected = dict(plan_fingerprint=plan['fingerprint'],fold=fold['fold'],seed=s,arm='matched_spatial',updates=256,fit=fold['fit'],held=fold['held'])
                if v is None or any(meta[k]!=x for k,x in expected.items()):raise ValueError('Wrong trained placement model')
                m = spatial.build(rt.torch,rt.identity['embed_dim'],rt.lens_z,rt.search_side,s,'matched_spatial').to(next(rt.net.parameters()).device).eval()
                m.load_state_dict(v['state']);m.requires_grad_(False)
                if old.model_digest(m)!=v['scope']['state_sha256']:raise ValueError('Changed trained state')
                result[fold['fold'],s,pos] = m
    return result


def worker_main(config,sequences,phase,worker,channel):
    root = Path(config['root']);log = root/'worker_logs'/f'{phase}_{worker}.log';log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('w',encoding='utf8') as h,redirect_stdout(h),redirect_stderr(h):
        native = None
        try:
            plan = old.read_sealed(root/'manifest.json');check_code(plan);runtime.guard(root)
            native = runtime.open_runtime(config,plan,f'stage226_{phase}_{worker}');models = load_models(root,plan,native)
            entries,dataset = runtime.load_entries(config,plan);progress = runtime.WorkerProgress(channel,worker)
            for seq in sequences:evaluate(root,plan,native,models,next(e for e in plan['entries'] if e['sequence']==seq),entries[seq],dataset,progress,phase)
            progress.flush();channel.put(('complete',worker,0,0))
        except BaseException:
            traceback.print_exc();channel.put(('error',worker,traceback.format_exc(),0));raise
        finally:
            if native is not None:
                for h in native.handles:h.remove()


def historical(config,source,spec,models,verified):
    d,p = source;fold = next(f['fold'] for f in p['folds'] if spec['group'] in f['held']);result = {}
    for pos,s in [('native',0)]+[('pre',s) for s in SEEDS]:
        a = 'native' if pos=='native' else 'native_pair__nn';m = None if pos=='native' else models[fold,s,pos]
        meta = previous.dual.meta_for(p,spec['sequence'],fold,s,a,m,'full')
        rel = f'evaluation/{spec["sequence"]}__s{s}__{a}.npz'
        result[pos,s] = previous.c.source207.bound_arrays(Path(config['source225']),d,rel,meta,verified)
    return result


def summarize(rows):
    groups = sorted({r['group'] for r in rows});idx = {};summaries = [];pairs = []
    for a in ARMS:
        for g in groups:
            rr = [r for r in rows if r['arm']==a and r['group']==g]
            if sorted(r['seed'] for r in rr)!=([0] if a=='native' else list(SEEDS)):raise ValueError('Incomplete OOF grid')
            idx[a,g] = {m:float(np.mean([r[m] for r in rr])) for m in METRICS}
        summaries.append(dict(arm=a,videos=len(groups),introduced_failure_videos=len({r['group'] for r in rows if r['arm']==a and r['introduced_failure']}),
            introduced_pre_failure_videos=len({r['group'] for r in rows if r['arm']==a and r['introduced_pre_failure']}),
            **{m:float(np.mean([idx[a,g][m] for g in groups])) for m in METRICS}))
    for a,b in (('post','native'),('post','pre'),('pre','native')):
        for m in ('auc','low_iou_fraction','longest_failure_fraction','missed_native_recoveries','native_good_frame_loss','missed_pre_recoveries','pre_good_frame_loss'):
            pairs.append(dict(contrast=a+'_minus_'+b,metric=m,primary=(a,b,m)==('post','native','auc'),
                **protocol.contrast([idx[a,g][m]-idx[b,g][m] for g in groups])))
    return summaries,pairs


def latency(root,plan,native,models,specs,entries,dataset,progress,artifacts):
    rows = []
    for spec in specs:
        seq = spec['sequence'];entry = entries[seq];fold,work = jobs(plan,spec,models);files = entry[0][:41]
        for repeat in range(3):
            # Rotate order; one model at a time, no concurrent GPU workers.
            order = work[repeat:]+work[:repeat]
            for pos,s,m in order:
                path = root/'latency'/f'{seq}__s{s}__{pos}__r{repeat}.npz'
                meta = dict(plan_fingerprint=plan['fingerprint'],sequence=seq,position=pos,seed=s,repeat=repeat,model_sha256=None if m is None else old.model_digest(m))
                v,reused = old.cache(path,meta,lambda:trace(native,m,pos,files,entry[1][0],entry[3],dataset,progress))
                if reused:old.reused_work(progress,len(files)-1)
                audit(v,entry[1][0],len(files)-1,pos);old.record(root,path,artifacts)
                warmup = min(8,max(0,len(v['boxes'])-1))
                rows.append(dict(sequence=seq,position=pos,seed=s,repeat=repeat,warmup_frames=warmup,measured_frames=len(v['boxes'])-warmup,
                    median_ms=float(np.median(v['pipeline_ms'][warmup:])),mean_ms=float(v['pipeline_ms'][warmup:].mean()),
                    isolated=True,includes_audit_hooks=True,includes_image_read=False))
    summary = []
    for pos in ARMS:
        gs = [float(np.mean([r['median_ms'] for r in rows if r['position']==pos and r['sequence']==spec['sequence']])) for spec in specs]
        summary.append(dict(position=pos,sequences=len(gs),source_equal_median_ms=float(np.mean(gs)),isolated=True,includes_audit_hooks=True))
    return rows,summary


def experiment(root,plan,native,banks,expected,entries,dataset,config,source):
    specs = [next(e for e in plan['entries'] if e['group'] in f['held']) for f in plan['folds']]
    sf = sum(min(4,len(entries[e['sequence']][0])-1) for e in specs);frames = sum(len(e[0])-1 for e in entries.values())
    pool_states = sum(len(v['frame_id']) for bank in banks.values() for v in bank.values())
    latency_frames = 15*sum(min(40,len(entries[e['sequence']][0])-1) for e in specs)
    progress = OverallProgress('Stage-226',8*256+4*pool_states+10*sf+5*frames+latency_frames+len(plan['entries'])+len(specs)+1,unit='work')
    artifacts = {};tables = {n:[] for n in TABLES};models = {};verified = {}
    if (root/'source_receipt.json').exists():artifacts['source_receipt.json']=file_hash(root/'source_receipt.json')
    progress.report('Historical endpoints and zero-adapter identity; original CENTER frozen')
    for spec in plan['entries']:
        # Load source traces using bound historical model digests, before training.
        historical(config,source,spec,expected['models'],verified);progress.advance()
    for spec in specs:
        entry = entries[spec['sequence']];files = entry[0][:2];zero = spatial.build(native.rt.torch,native.rt.identity['embed_dim'],native.rt.lens_z,native.rt.search_side,SEEDS[0],'matched_spatial').to(next(native.rt.net.parameters()).device).eval()
        baseline = trace(native,None,'native',files,entry[1][0],entry[3],dataset,_Silent())
        for pos in POSITIONS:
            v = trace(native,zero,pos,files,entry[1][0],entry[3],dataset,_Silent());audit(v,entry[1][0],1,pos)
            np.testing.assert_array_equal(v['boxes'],baseline['boxes'])
        tables['identity'].append(dict(sequence=spec['sequence'],zero_pre_exact=True,zero_post_exact=True));progress.advance()
    progress.report('Matched pre/post training and actual fit-pool before/after losses')
    for fold in plan['folds']:
        for s in SEEDS:
            bank = banks[fold['fold'],s]
            for g,v in bank.items():tables['source_support'].append(dict(fold=fold['fold'],seed=s,group=g,states=len(v['frame_id']),frame_sha256=fingerprint(v['frame_id'].tolist())))
            scopes = []
            for pos in POSITIONS:
                init = spatial.build(native.rt.torch,native.rt.identity['embed_dim'],native.rt.lens_z,native.rt.search_side,s,'matched_spatial').to(next(native.rt.net.parameters()).device).eval()
                tables['fit_pool'].append(fit_pool(root,plan,native,init,bank,fold,s,pos,'before',progress,artifacts))
                model,scope,history = fit(root,plan,native,bank,fold,s,pos,expected['scope'][fold['fold'],s],progress,artifacts)
                models[fold['fold'],s,pos] = model;scopes.append(scope);tables['scope'].append(scope);tables['training'].extend(history)
                tables['fit_pool'].append(fit_pool(root,plan,native,model,bank,fold,s,pos,'after',progress,artifacts))
            for k in ('initial_sha256','draws_sha256','trainable_parameters','updates','examples'):
                if scopes[0][k]!=scopes[1][k]:raise ValueError('Placement comparison mismatch '+k)
    progress.report('Single-process isolated timing with warmup and rotated order')
    tables['latency'],tables['latency_summary'] = latency(root,plan,native,models,specs,entries,dataset,progress,artifacts)
    for phase,workers,sequences in (('serial',1,[e['sequence'] for e in specs]),('parallel',2,[e['sequence'] for e in specs]),('full',plan['workers'],[e['sequence'] for e in plan['entries']])):
        progress.report('Evaluation '+phase)
        elapsed = runtime.run_workers(config,sequences,phase,workers,progress,target=worker_main)
        tables['execution'].append(dict(phase=phase,workers=workers,wall_seconds=elapsed))
        for seq in sequences:
            spec = next(e for e in plan['entries'] if e['sequence']==seq);entry = entries[seq];vv = collect(root,plan,models,spec,entry,phase,artifacts)
            refs = historical(config,source,spec,models,verified)
            for key,ref in refs.items():
                v = vv[key]
                for k in ('frame_id','parent','boxes','layer','reference_boxes','next_parent'):
                    if key[0]=='native' and k in ('reference_boxes','next_parent'):continue
                    np.testing.assert_array_equal(v[k],ref[k][:len(v['boxes'])],err_msg='Historical placement bridge '+k)
                tables['source_replay'].append(dict(sequence=seq,phase=phase,position=key[0],seed=key[1],exact=True))
            if phase=='parallel':
                serial = collect(root,plan,models,spec,entry,'serial',artifacts)
                for key,v in vv.items():previous.hardware.bridge(v,serial[key]);tables['smoke'].append(dict(sequence=seq,position=key[0],seed=key[1],exact=True))
            if phase!='full':continue
            fold,_ = jobs(plan,spec,models)
            for (pos,s),v in vv.items():
                row = old.describe_trace(v,vv['native',0],entry[1],seq,pos,s,fold)
                other = [old.describe_trace(v,vv['pre',ss],entry[1],seq,pos,s,fold) for ss in (SEEDS if pos=='native' else [s])]
                row.update(missed_pre_recoveries=float(np.mean([r['missed_native_recoveries'] for r in other])),pre_good_frame_loss=float(np.mean([r['native_good_frame_loss'] for r in other])),introduced_pre_failure=any(r['introduced_failure'] for r in other))
                tables['seed_video'].append(row)
                for ss in (SEEDS if pos=='native' else [s]):
                    for refname,reftrace in (('native',vv['native',0]),('pre',vv['pre',ss])):
                        ref_iou=old.tracking_iou(reftrace['boxes'],entry[1][1:]);out_iou=old.tracking_iou(v['boxes'],entry[1][1:])
                        for event in old.failure_events(ref_iou):
                            if event['recovery'] is None:continue
                            rec=event['recovery']
                            tables['recovery_events'].append(dict(sequence=seq,position=pos,seed=s,reference=refname,reference_seed=ss,
                                recovery_frame=rec+1,retained=bool((out_iou[rec:rec+3]>=.5).all())))
                tables['calls'].append(dict(sequence=seq,position=pos,seed=s,frames=len(v['boxes']),block_calls=int(v['block_calls'].sum()),head_calls=int(v['head_calls'].sum()),crop_calls=int(v['crop_calls'].sum()),selector_calls=int(v['selector_calls'].sum())))
    tables['policy_summary'],tables['paired'] = summarize(tables['seed_video'])
    publish_identical(root/'evaluation_source_receipt.json',old.sealed(dict(plan_fingerprint=plan['fingerprint'],files=verified)));artifacts['evaluation_source_receipt.json']=file_hash(root/'evaluation_source_receipt.json')
    hashes = {}
    for n,rows in tables.items():
        path = root/f'stage226_{n}.csv'
        if n=='recovery_events' and not rows:
            tmp=path.with_suffix('.csv.tmp')
            with tmp.open('w',encoding='utf8',newline='') as f:
                csv.DictWriter(f,fieldnames=('sequence','position','seed','reference','reference_seed','recovery_frame','retained')).writeheader()
            os.replace(tmp,path)
        else:write_csv(path,rows)
        hashes[path.name]=file_hash(path)
    if progress.done!=progress.total-1:raise ValueError(f'Incomplete progress: {progress.done}/{progress.total}')
    primary=next(r for r in tables['paired'] if r['primary']);retention=next(r for r in tables['paired'] if r['contrast']=='post_minus_pre' and r['metric']=='auc')
    publish_identical(root/'stage226_decision.json',old.sealed(dict(schema=SCHEMA,status='REVIEW_ADAPTER_PLACEMENT',plan_fingerprint=plan['fingerprint'],
        source_groups=len(plan['entries']),training_runs=len(tables['scope']),training_updates=len(tables['training']),full_trajectories=len(tables['seed_video']),confirmation_groups_opened=0,
        post_gain_nominal_ci_positive=primary['ci_low']>0,post_vs_pre_noninferior=retention['ci_low']>-plan['design']['noninferiority_margin_auc'],
        primary=[r for r in tables['paired'] if r['primary']],table_sha256=hashes,artifact_sha256=artifacts)))
    progress.advance();verify(root);progress.report('Complete')


class _Silent:
    def advance(self,*a,**kw):pass


def verify(root):
    root = Path(root).resolve();runtime.guard(root);p=old.read_sealed(root/'manifest.json');d=old.read_sealed(root/'stage226_decision.json');check_code(p)
    if (d['schema']!=SCHEMA or d['plan_fingerprint']!=p['fingerprint'] or d['status']!='REVIEW_ADAPTER_PLACEMENT'
        or (d['source_groups'],d['training_runs'],d['training_updates'],d['full_trajectories'],d['confirmation_groups_opened'])!=(38,8,2048,190,0)
        or len(d['primary'])!=1 or set(d['table_sha256'])!={f'stage226_{n}.csv' for n in TABLES}):raise ValueError('Incomplete Stage-226')
    for n,h in (d['table_sha256']|d['artifact_sha256']).items():
        path=(root/n).resolve()
        if not path.is_relative_to(root) or file_hash(path)!=h:raise ValueError('Changed artifact '+n)
    print('Stage-226 verified; REVIEW only, no automatic adoption',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in (194,208,225,76,89,93,121,170,188,191):parser.add_argument(f'--stage{k}-root',type=Path)
    parser.add_argument('--stage225-bundle',type=Path,default=DEFAULT225)
    parser.add_argument('--stage208-bundle',type=Path,default=previous.DEFAULT208);parser.add_argument('--stage207-bundle',type=Path,default=previous.DEFAULT207)
    parser.add_argument('--checkpoint',type=Path);parser.add_argument('--gpu',type=int,default=0);parser.add_argument('--workers',type=int,choices=(1,2),default=2)
    parser.add_argument('--output-dir',type=Path,required=True);parser.add_argument('--check-results',action='store_true');args=parser.parse_args();root=args.output_dir.resolve()
    if args.check_results:verify(root);return
    import stage192_development_grid_rescue as inputs
    if args.checkpoint is None or any(getattr(args,f'stage{k}_root') is None for k in (194,208,225,*inputs.SOURCES)):parser.error('Need Stage194 features, Stage208 models, Stage225 traces, original checkpoint and image sources')
    protocol.safe_output(root,[args.checkpoint,*[getattr(args,f'stage{k}_root') for k in (194,208,225,*inputs.SOURCES)]])
    config=dict(root=str(root),checkpoint=str(args.checkpoint.resolve()),gpu=args.gpu,source208=str(args.stage208_root.resolve()),source225=str(args.stage225_root.resolve()),source_paths={str(k):str(getattr(args,f'stage{k}_root').resolve()) for k in inputs.SOURCES})
    with writer_lock(root):
        runtime.guard(root)
        if (root/'stage226_decision.json').exists():verify(root);return
        if not (root/'manifest.json').exists() and any(p.name!='collect.lock' for p in root.iterdir()):raise ValueError('Use empty independent output')
        d225,p225=source225(args.stage225_bundle);previous.check_code(p225)
        if old.read_sealed(args.stage225_root/'manifest.json')!=p225 or old.read_sealed(args.stage225_root/'stage225_decision.json')!=d225:raise ValueError('Wrong physical Stage-225')
        d208,p208,t208=previous.c.source208.source208(args.stage208_bundle);d207,p207,t207=previous.c.source207.source207(args.stage207_bundle)
        if old.read_sealed(args.stage208_root/'manifest.json')!=p208 or old.read_sealed(args.stage208_root/'stage208_decision.json')!=d208:raise ValueError('Wrong physical Stage-208')
        p194,d194,reader,_=train_code.inputs.load_source(args.stage194_root.resolve())
        if not p207['same_source_runtime'] or d194['fingerprint']!=p207['source_stage194'] or any(p194[k]!=p225[k] or p208[k]!=p225[k] for k in ('entries','folds')):raise ValueError('Frozen training feature origin changed')
        import torch
        torch.set_num_threads(1);actual=inputs.old.base.s103.s76.device_runtime(dict(runtime_identity=p225['runtime']),torch,args.gpu)
        prior=old.read_sealed(root/'manifest.json') if (root/'manifest.json').exists() else None
        binding=previous.hardware.bind_runtime(p225['runtime'],actual,None if prior is None else prior['runtime'])
        code=dict(p225['code_sha256'])
        for n in ('tools/stage226_adapter_placement.py','tools/run_stage226_adapter_placement.sh'):code[n]=file_hash(REPO/n)
        plan=old.sealed(dict(schema=SCHEMA,entries=p225['entries'],folds=p225['folds'],runtime=actual,runtime_binding=binding,workers=args.workers,
            code_sha256=code,protocol_sha256=file_hash(PROTOCOL),source225=d225['fingerprint'],source225_bundle_sha256=file_hash(args.stage225_bundle),source194=d194['fingerprint'],
            design=dict(positions=list(POSITIONS),seeds=list(SEEDS),updates=256,batch=4,noninferiority_margin_auc=.1,latency_repeats=3,latency_frames=40,latency_warmup=8)))
        publish_identical(root/'manifest.json',plan);entries,dataset=runtime.load_entries(config,plan);protocol.safe_output(root,[dataset]);native=runtime.open_runtime(config,plan,'stage226_train')
        try:
            verified={};frozen,scope=previous.load_models(config,native,{208:(d208,p208,t208),207:(d207,p207,t207)},verified)
            expected=dict(models={(f,s,'pre'):m for (f,s,o),m in frozen.items() if o=='native_pair'},scope={})
            for fold in plan['folds']:
                for s in SEEDS:
                    r=next(r for r in t208['scope_summary'] if int(r['fold'])==fold['fold'] and int(r['seed'])==s and r['training_condition']=='native_pair' and r['arm']=='matched_spatial')
                    expected['scope'][fold['fold'],s]={k:(int(r[k]) if k in ('trainable_parameters','updates','examples') else r[k]) for k in ('initial_sha256','draws_sha256','trainable_parameters','updates','examples','state_sha256')}
            raw={}
            for spec in plan['entries']:
                value=reader.arrays('features/'+spec['sequence']+'.npz',dict(plan_fingerprint=p194['fingerprint'],sequence=spec['sequence'],kind='native_parent_prefix'))
                np.testing.assert_array_equal(value['frame_id'],spec['sample_frames'])
                if value['tokens'].shape!=(len(value['frame_id']),320,192) or not all(np.isfinite(v).all() for v in value.values()):raise ValueError('Invalid frozen native prefix bank')
                raw[spec['group']]=value
            banks={(f['fold'],s):pair_bank(raw,f,s,t207['sampling'])[0] for f in plan['folds'] for s in SEEDS}
            publish_identical(root/'source_receipt.json',old.sealed(dict(plan_fingerprint=plan['fingerprint'],features=reader.verified,models=verified,source194_root=str(args.stage194_root.resolve()),source208_root=config['source208'],source225_root=config['source225'])))
            experiment(root,plan,native,banks,expected,entries,dataset,config,(d225,p225))
        finally:
            for h in native.handles:h.remove()


if __name__=='__main__':main()
