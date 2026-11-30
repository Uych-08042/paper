"""Matched retraining with one-sided native-relative supervised-loss protection."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO/'tools'), str(REPO/'tracking')]
import stage230_adapter_strength as prior
from experiment_progress import OverallProgress
from stage27_uav_collect import writer_lock
from stage27_uav_common import publish_identical
from stage4_common import file_hash, fingerprint, write_csv

source = prior.source
old = prior.old
deploy = prior.deploy
runtime = deploy.runtime
spatial = source.spatial
train_code = source.train_code
SCHEMA = 'stage233_native_relative_loss_protection_v1'
PROTOCOL = REPO/'docs/experiments/06_sgla_uav_tracking/STAGE233_LOSS_PROTECTION.md'
TRAINED = ('baseline', 'protected')
ARMS = ('native', *TRAINED)
DESIGN = dict(protection_weight=1., protection_margin=0., updates=256, batch=4,
              seeds=list(source.SEEDS), primary='protected_minus_baseline_auc',
              auc_retention_margin=.1, gradient_probes=[2, 64, 128, 256],
              final_step_only=True, new_gate=False, new_augmentation=False)
METRICS = (*prior.METRICS, 'longest_failure_fraction', 'missed_native_recoveries',
           'unrecovered_events', 'native_good_auc_contribution', 'native_other_auc_contribution')
TABLES = ('source_support', 'scope', 'training', 'fit_pool', 'identity', 'call_probe',
          'source_replay', 'seed_video', 'source_model', 'group_metrics', 'summary',
          'paired', 'sequence_equal', 'model_summary', 'recovery_events', 'execution')


def one_sided(torch, adapted, native):
    """No gradient to the native reference; improvements have exactly zero penalty."""
    return torch.relu(adapted-native.detach()).mean()


def protected_objective(rt, model, tokens, reference, target):
    from stage18_tracking_loss import _center_heatmap, tracking_loss
    torch = rt.torch
    layers = spatial.chosen(rt, tokens)
    terms, adapted_rows, native_rows = [], [], []
    for layer in sorted(set(layers.tolist())):
        mask = layers == layer
        y = target[mask]
        with torch.no_grad():
            feature = rt.backbone.blocks[layer-1](tokens[mask])
            heatmap, _ = _center_heatmap(torch, y, rt.search_side, rt.search_side)
            original = source.head(rt, feature, heatmap[:, 0])
        out = source.head(rt, model.adapt(feature, None), heatmap[:, 0])
        # Preserve Stage226's batch task reduction exactly, including focal.
        task, _ = tracking_loss(torch, out, y)
        terms.append(task*int(mask.sum())/len(tokens))
        for i in range(len(y)):
            take = lambda o: {k: o[k][i:i+1] for k in ('pred_boxes', 'score_map')}
            adapted_rows.append(tracking_loss(torch, take(out), y[i:i+1])[0])
            with torch.no_grad():
                native_rows.append(tracking_loss(torch, take(original), y[i:i+1])[0])
    adapted, native = torch.stack(adapted_rows), torch.stack(native_rows)
    penalty = one_sided(torch, adapted, native)
    task = sum(terms)
    return task+DESIGN['protection_weight']*penalty, layers, len(terms), dict(
        task=task, protection=penalty, native_example_loss=native.mean(),
        adapted_example_loss=adapted.mean(), violation_fraction=(adapted > native).float().mean())


def model_path(root, fold, seed, arm):
    return root/arm/'training'/f'f{fold}__s{seed}__matched_spatial.pt'


def training_meta(plan, bank, fold, seed, arm, initial, draws):
    if set(bank) != set(fold['fit']) or set(bank) & set(fold['held']):
        raise ValueError('Fit-bank scope changed or held-source training')
    return dict(plan_fingerprint=plan['fingerprint'],fold=fold['fold'],seed=seed,arm=arm,
                fit=fold['fit'],held=fold['held'],updates=len(draws),
                draws_sha256=fingerprint(draws),initial_sha256=initial)


def check_scope(scope, expected, arm):
    for k in ('initial_sha256','draws_sha256','trainable_parameters','updates','examples'):
        value = int(expected[k]) if k in ('trainable_parameters','updates','examples') else expected[k]
        if scope[k] != value:
            raise ValueError('Unmatched training opportunity '+k)
    if arm == 'baseline' and scope['state_sha256'] != expected['state_sha256']:
        raise ValueError('Fresh baseline does not exactly reproduce Stage226 post weights')


def fit(root, plan, native, bank, fold, seed, arm, expected, progress, artifacts):
    if arm not in TRAINED:
        raise ValueError('Unknown training arm')
    rt, torch = native.rt, native.rt.torch
    device = next(rt.net.parameters()).device
    model = spatial.build(torch,rt.identity['embed_dim'],rt.lens_z,rt.search_side,seed,'matched_spatial').to(device).eval()
    initial = old.model_digest(model)
    if set(bank) != set(fold['fit']) or set(bank) & set(fold['held']):
        raise ValueError('Fit-bank scope changed or held-source training')
    draws = train_code.common.old.draws_for(fold,seed,{g:len(v['frame_id']) for g,v in bank.items()})
    if len(draws) != DESIGN['updates'] or any(len(b) != DESIGN['batch'] for b in draws):
        raise ValueError('Changed training budget')
    meta = training_meta(plan,bank,fold,seed,arm,initial,draws)
    path = model_path(root,fold['fold'],seed,arm)
    saved = old.load_model(torch,path,meta)
    if saved is not None:
        model.load_state_dict(saved['state'],strict=True)
        if old.model_digest(model) != saved['scope']['state_sha256']:
            raise ValueError('Changed saved adapter')
        check_scope(saved['scope'],expected,arm)
        old.record(root,path,artifacts)
        old.reused_work(progress,len(draws))
        return model.requires_grad_(False),saved['scope'],saved['history']
    optimizer = torch.optim.AdamW(model.parameters(),lr=train_code.common.DESIGN['learning_rate'],
                                  weight_decay=train_code.common.DESIGN['weight_decay'])
    history, maxima = [], {k:0. for k in ('query','key','value','output')}
    protection_max = 0.
    start = perf_counter()
    for step,batch in enumerate(draws,1):
        if any(g not in fold['fit'] or g in fold['held'] for g,i in batch):
            raise ValueError('Held-source training')
        x = torch.as_tensor(np.stack([bank[g]['tokens'][i] for g,i in batch]),device=device,dtype=torch.float32)
        y = torch.as_tensor(np.stack([bank[g]['target'][i] for g,i in batch]),device=device,dtype=torch.float32)
        reference = torch.zeros((len(batch),rt.lens_z,rt.identity['embed_dim']),device=device)
        if step == 1 and not torch.equal(model.adapt(x,reference),x):
            raise ValueError('Nonidentity initialization')
        optimizer.zero_grad(set_to_none=True)
        if arm == 'baseline':
            loss,layers,calls = source.post_objective(rt,model,x,reference,y)
            info = dict(task=loss,protection=loss.detach()*0,
                        native_example_loss=None,adapted_example_loss=None,violation_fraction=None)
        else:
            loss,layers,calls,info = protected_objective(rt,model,x,reference,y)
        if not bool(torch.isfinite(loss)):
            train_code.nonfinite(root,meta,step)
        probe = ''
        if arm == 'protected' and step in DESIGN['gradient_probes']:
            grads = torch.autograd.grad(info['protection'],tuple(model.parameters()),retain_graph=True,allow_unused=True)
            probe = max((float(g.detach().abs().max()) for g in grads if g is not None),default=0.)
            if not np.isfinite(probe):
                train_code.nonfinite(root,meta,step)
            protection_max = max(protection_max,probe)
        loss.backward()
        try:
            norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(),train_code.common.DESIGN['gradient_clip'],error_if_nonfinite=True))
        except RuntimeError as error:
            if 'non-finite' in str(error).lower():
                train_code.nonfinite(root,meta,step)
            raise
        if any(p.grad is not None for p in rt.net.parameters()):
            raise ValueError('Gradient reached frozen native model')
        for name in maxima:
            maxima[name] = max(maxima[name],float(getattr(model,name).weight.grad.abs().max()))
        optimizer.step()
        if any(not bool(torch.isfinite(v).all()) for v in model.parameters()):
            train_code.nonfinite(root,meta,step)
        if any(not bool(torch.isfinite(v).all()) for st in optimizer.state.values() for v in st.values() if torch.is_tensor(v)):
            train_code.nonfinite(root,meta,step)
        history.append(dict(fold=fold['fold'],seed=seed,arm=arm,step=step,loss=float(loss.detach()),
            **{k:('' if v is None else float(v.detach())) for k,v in info.items()},
            protection_gradient_probe=probe,gradient_norm=norm,candidate_batch_calls=calls,
            candidate_examples=len(batch),selector_calls=1,
            **{f'L{k}_examples':int((layers==k).sum()) for k in range(7,13)}))
        progress.advance()
    train_code.sync(rt)
    native.assert_frozen()
    if any(v <= 0 for v in maxima.values()) or old.model_digest(model) == initial:
        raise ValueError('Inactive spatial parameter path')
    scope = dict(fold=fold['fold'],seed=seed,arm=arm,fit_groups='|'.join(fold['fit']),held_groups='|'.join(fold['held']),
        updates=len(draws),examples=sum(len(v) for v in draws),trainable_parameters=sum(p.numel() for p in model.parameters()),
        initial_sha256=initial,state_sha256=old.model_digest(model),draws_sha256=meta['draws_sha256'],
        maximum_protection_gradient=protection_max,protection_gradient_exercised=protection_max>0,
        violated_updates=sum(r['violation_fraction'] != '' and r['violation_fraction']>0 for r in history),
        candidate_batch_calls=sum(r['candidate_batch_calls'] for r in history),candidate_examples=sum(r['candidate_examples'] for r in history),
        selector_calls=len(draws),frozen_native_unchanged=True,training_seconds=perf_counter()-start,
        **{f'maximum_{k}_gradient':v for k,v in maxima.items()})
    check_scope(scope,expected,arm)
    old.save_model(torch,path,dict(state={k:v.detach().cpu() for k,v in model.state_dict().items()},
        optimizer=optimizer.state_dict(),scope=scope,history=history),meta)
    old.record(root,path,artifacts)
    return model.requires_grad_(False),scope,history


def fit_pool(root,plan,native,model,bank,fold,seed,arm,phase,progress,artifacts):
    rt,torch = native.rt,native.rt.torch
    path = root/'fit_pool'/f'f{fold["fold"]}__s{seed}__{arm}__{phase}.npz'
    meta = dict(plan_fingerprint=plan['fingerprint'],state_sha256=old.model_digest(model),fold=fold['fold'],seed=seed,arm=arm,phase=phase)
    def compute():
        rows = []
        with torch.no_grad():
            for g in fold['fit']:
                values = []
                for i in range(len(bank[g]['frame_id'])):
                    device = next(rt.net.parameters()).device
                    x = torch.as_tensor(bank[g]['tokens'][i:i+1],device=device,dtype=torch.float32)
                    y = torch.as_tensor(bank[g]['target'][i:i+1],device=device,dtype=torch.float32)
                    _,_,_,info = protected_objective(rt,model,x,None,y)
                    values.append([float(v) for v in info.values()])
                    progress.advance()
                rows.append(np.asarray(values).mean(0))
        return dict(group_metrics=np.asarray(rows))
    v,reused = old.cache(path,meta,compute)
    if reused:
        old.reused_work(progress,sum(len(v['frame_id']) for v in bank.values()))
    if v['group_metrics'].shape != (len(fold['fit']),5) or not np.isfinite(v['group_metrics']).all():
        raise ValueError('Invalid fit-pool audit')
    old.record(root,path,artifacts)
    names = ('task','protection','native_example_loss','adapted_example_loss','violation_fraction')
    return [dict(fold=fold['fold'],seed=seed,arm=arm,phase=phase,group=g,states=len(bank[g]['frame_id']),
                 **dict(zip(names,map(float,v['group_metrics'][i])))) for i,g in enumerate(fold['fit'])]


def jobs(plan,e,models):
    folds = [next(f['fold'] for f in plan['folds'] if e['group'] in f['held'])] if plan['cohort']=='dev' else [0,1]
    return [('native',-1,0,None)]+[(a,f,s,models[f,s,a]) for a in TRAINED for f in folds for s in source.SEEDS]


def trace_metrics(value,raw,gt):
    result = prior.transfer.metrics(value,raw,gt)
    iou,ri = old.tracking_iou(value['boxes'],gt[1:]),old.tracking_iou(raw['boxes'],gt[1:])
    events,refs = old.failure_events(iou),old.failure_events(ri)
    result.update(longest_failure_fraction=max((e['end']-e['start']+1 for e in events),default=0)/len(iou),
        missed_native_recoveries=sum(not bool((iou[e['recovery']:e['recovery']+3]>=.5).all()) for e in refs if e['recovery'] is not None),
        unrecovered_events=sum(e['recovery'] is None for e in events))
    delta = (iou[:,None] > np.linspace(0,1,21)).mean(1)-(ri[:,None] > np.linspace(0,1,21)).mean(1)
    for name,mask in [('native_good_auc_contribution',ri>=.5),('native_other_auc_contribution',ri<.5)]:
        result[name] = 100*float(np.where(mask,delta,0).mean())
    return result


def summarize(rows,plan):
    groups = sorted({e['group'] for e in plan['entries']})
    expected = {(e['sequence'],a,f,s) for e in plan['entries'] for a,f,s,m in jobs(plan,e,{(f,s,a):None for f in (0,1) for s in source.SEEDS for a in TRAINED})}
    if len(rows)!=len(expected) or {(r['sequence'],r['arm'],r['model_fold'],r['seed']) for r in rows} != expected:
        raise ValueError('Incomplete protection grid')
    sm,gm,su,se,ms = [],[],[],[],[]
    for a,f,s in sorted({(r['arm'],r['model_fold'],r['seed']) for r in rows}):
        rr = [r for r in rows if (r['arm'],r['model_fold'],r['seed'])==(a,f,s)]
        ms.append(dict(arm=a,model_fold=f,seed=s,sequences=len(rr),**{k:float(np.mean([r[k] for r in rr])) for k in METRICS}))
        for g in sorted({r['group'] for r in rr}):
            gg = [r for r in rr if r['group']==g]
            sm.append(dict(arm=a,model_fold=f,seed=s,group=g,sequences=len(gg),**{k:float(np.mean([r[k] for r in gg])) for k in METRICS}))
    for a in ARMS:
        for g in groups:
            rr = [r for r in sm if r['arm']==a and r['group']==g]
            gm.append(dict(arm=a,group=g,models=len(rr),**{k:float(np.mean([r[k] for r in rr])) for k in METRICS}))
        rr = [r for r in gm if r['arm']==a]
        su.append(dict(arm=a,source_groups=len(groups),**{k:float(np.mean([r[k] for r in rr])) for k in METRICS}))
        rr = [r for r in rows if r['arm']==a]
        se.append(dict(arm=a,sequences=len(plan['entries']),**{k:float(np.mean([r[k] for r in rr])) for k in METRICS}))
    idx = {(r['arm'],r['group']):r for r in gm}
    pairs = [dict(contrast=a+'_minus_'+b,metric=k,primary=(a,b,k)==('protected','baseline','auc'),
                  exploratory=plan['cohort']=='uav123',**source.protocol.contrast([idx[a,g][k]-idx[b,g][k] for g in groups]))
             for a,b in (('protected','baseline'),('protected','native'),('baseline','native')) for k in METRICS]
    return sm,gm,su,pairs,se,ms


def historical(config,sources,e,a,f,s,m,verified):
    config = dict(config,cohort=config['cohort'])
    return prior.historical(config,sources,e,'native' if a=='native' else 'full',f,s,m,verified)


def evaluate(root,plan,native,models,scope,entries,dataset,config,sources,progress,tables,artifacts):
    deploy.remove_observers(native)
    for m in models.values():
        m.cpu()
    verified = {}
    for e in plan['entries']:
        files,gt,_,reader,_ = entries[e['sequence']]
        vv = {}
        for a,f,s,m in jobs(plan,e,models):
            deploy.activate(native.rt,m)
            try:
                path = root/'evaluation'/f'{e["sequence"]}__f{f}__s{s}__{a}.npz'
                meta = dict(plan_fingerprint=plan['fingerprint'],sequence=e['sequence'],arm=a,model_fold=f,seed=s,
                            model_sha256=None if m is None else old.model_digest(m))
                value,reused = old.cache(path,meta,lambda:deploy.trace(native,m,'native' if a=='native' else 'post',files,gt[0],reader,dataset,progress))
                if reused:
                    old.reused_work(progress,len(files)-1)
                if m is not None and old.model_digest(m)!=meta['model_sha256']:
                    raise ValueError('Evaluation mutated adapter')
                if a in ('native','baseline'):
                    ref = historical(config,sources,e,a,f,s,m,verified)
                    deploy.bridge(value,ref)
                    tables['source_replay'].append(dict(sequence=e['sequence'],arm=a,model_fold=f,seed=s,exact=True))
                raw = value if a=='native' else vv['native',-1,0]
                np.testing.assert_array_equal(value['frame_id'],np.arange(1,len(files)))
                for k,other in [('parent','parent'),('layer','layer'),('reference_boxes','boxes'),('next_parent','boxes')]:
                    np.testing.assert_array_equal(value[k],raw[other])
                np.testing.assert_array_equal(value['parent'],np.vstack((gt[0],raw['boxes'][:-1])))
                if value['boxes'].shape!=(len(files)-1,4) or not np.isfinite(value['boxes']).all() or (value['boxes'][:,2:]<=0).any():
                    raise ValueError('Invalid protected output')
                old.record(root,path,artifacts)
                vv[a,f,s] = value
                tables['seed_video'].append(dict(sequence=e['sequence'],group=e['group'],arm=a,model_fold=f,seed=s,**trace_metrics(value,raw,gt)))
                ri,oi = old.tracking_iou(raw['boxes'],gt[1:]),old.tracking_iou(value['boxes'],gt[1:])
                for ev in old.failure_events(ri):
                    rec = ev['recovery']
                    if rec is not None:
                        tables['recovery_events'].append(dict(sequence=e['sequence'],group=e['group'],arm=a,model_fold=f,seed=s,
                            recovery_frame=rec+1,retained=bool((oi[rec:rec+3]>=.5).all())))
                if e in plan['entries'][:2]:
                    tables['call_probe'].append(dict(sequence=e['sequence'],arm=a,model_fold=f,seed=s,
                        **deploy.call_probe(native,m,'native' if a=='native' else 'post',files,gt[0],reader,dataset)))
                    progress.advance()
            finally:
                if m is not None:
                    m.cpu()
        if e in plan['entries'][:2]:
            rt = native.rt
            zero = spatial.build(rt.torch,rt.identity['embed_dim'],rt.lens_z,rt.search_side,source.SEEDS[0],'matched_spatial').to(next(rt.net.parameters()).device).eval().requires_grad_(False)
            z = deploy.trace(native,zero,'post',files[:2],gt[0],reader,dataset,source._Silent())
            np.testing.assert_array_equal(z['boxes'],vv['native',-1,0]['boxes'][:1])
            tables['identity'].append(dict(sequence=e['sequence'],zero_post_exact_native=True))
            progress.advance()
        native.assert_frozen()
    receipt = root/'evaluation_source_receipt.json'
    publish_identical(receipt,old.sealed(dict(plan_fingerprint=plan['fingerprint'],files=verified)))
    artifacts[receipt.name] = file_hash(receipt)


def write_tables(root,tables):
    hashes = {}
    empty = dict(source_support=('fold','seed','group','states','frame_sha256'),
        training=('fold','seed','arm','step','loss','task','protection'),
        fit_pool=('fold','seed','arm','phase','group','states','task','protection'),
        recovery_events=('sequence','group','arm','model_fold','seed','recovery_frame','retained'))
    for name,rows in tables.items():
        path = root/f'stage233_{name}.csv'
        if rows:
            write_csv(path,rows)
        else:
            tmp = path.with_suffix('.csv.tmp')
            with tmp.open('w',encoding='utf-8',newline='') as h:
                csv.DictWriter(h,fieldnames=empty[name]).writeheader()
            os.replace(tmp,path)
        hashes[path.name] = file_hash(path)
    return hashes


def experiment(root,plan,native,banks,expected,models,scope,entries,dataset,config,sources):
    dev = plan['cohort']=='dev'
    frames = sum(len(v[0])-1 for v in entries.values())
    pool_states = sum(len(v['frame_id']) for bank in banks.values() for v in bank.values()) if dev else 0
    per = 5 if dev else 9
    progress = OverallProgress('Stage-233 '+plan['cohort'],(2048+4*pool_states if dev else 0)+per*frames+2*per+2+1,unit='work')
    tables = {n:[] for n in TABLES}
    artifacts = {}
    started = perf_counter()
    for name in ('input_receipt.json','model_receipt.json'):
        if (root/name).exists():
            artifacts[name] = file_hash(root/name)
    if dev:
        models = {}
        progress.report('Fresh matched retraining; lambda=1 one-sided native-relative task protection')
        for fold in plan['folds']:
            for seed in source.SEEDS:
                bank = banks[fold['fold'],seed]
                for g,v in bank.items():
                    tables['source_support'].append(dict(fold=fold['fold'],seed=seed,group=g,states=len(v['frame_id']),frame_sha256=fingerprint(v['frame_id'].tolist())))
                for arm in TRAINED:
                    rt = native.rt
                    initial = spatial.build(rt.torch,rt.identity['embed_dim'],rt.lens_z,rt.search_side,seed,'matched_spatial').to(next(rt.net.parameters()).device).eval()
                    tables['fit_pool'].extend(fit_pool(root,plan,native,initial,bank,fold,seed,arm,'before',progress,artifacts))
                    model,sc,history = fit(root,plan,native,bank,fold,seed,arm,expected[fold['fold'],seed],progress,artifacts)
                    models[fold['fold'],seed,arm] = model
                    tables['scope'].append(sc)
                    tables['training'].extend(history)
                    tables['fit_pool'].extend(fit_pool(root,plan,native,model,bank,fold,seed,arm,'after',progress,artifacts))
                for k in ('initial_sha256','draws_sha256','updates','examples','trainable_parameters'):
                    ss = [r for r in tables['scope'] if (r['fold'],r['seed'])==(fold['fold'],seed)]
                    if ss[0][k]!=ss[1][k]:
                        raise ValueError('Unmatched training arms '+k)
    else:
        tables['scope'] = [dict(r,new_training_updates=0) for r in scope]
    progress.report('Frozen native feedback; native and fresh baseline must exactly replay historical endpoints')
    evaluate(root,plan,native,models,scope,entries,dataset,config,sources,progress,tables,artifacts)
    for name,rows in zip(('source_model','group_metrics','summary','paired','sequence_equal','model_summary'),summarize(tables['seed_video'],plan)):
        tables[name] = rows
    tables['execution'].append(dict(cohort=plan['cohort'],sequences=len(plan['entries']),source_groups=len({e['group'] for e in plan['entries']}),
        training_runs=8 if dev else 0,new_training_updates=len(tables['training']),full_trajectories=len(tables['seed_video']),
        workers=1,offline=True,exploratory=not dev,confirmation_groups_opened=0,wall_seconds=perf_counter()-started,
        inference='7block/2CENTER for baseline/protected; 7block/1CENTER native',deployment_latency_measured=False))
    hashes = write_tables(root,tables)
    primary = next(r for r in tables['paired'] if r['primary'])
    find = lambda a,k:next(r for r in tables['paired'] if (r['contrast'],r['metric'])==(a,k))
    gain = find('protected_minus_native','auc')
    harm = find('protected_minus_baseline','native_good_frame_loss')
    if progress.done != progress.total-1:
        raise ValueError(f'Incomplete work {progress.done}/{progress.total}')
    publish_identical(root/'stage233_decision.json',old.sealed(dict(schema=SCHEMA,status='REVIEW_NATIVE_RELATIVE_LOSS_PROTECTION',
        plan_fingerprint=plan['fingerprint'],cohort=plan['cohort'],full_trajectories=len(tables['seed_video']),
        training_runs=8 if dev else 0,new_training_updates=len(tables['training']),confirmation_groups_opened=0,primary=primary,
        primary_auc_gain_nominal_ci=primary['ci_low']>0,auc_retention_noninferior=primary['ci_low']>-DESIGN['auc_retention_margin'],
        good_frame_loss_reduced_nominal_ci=harm['ci_high']<0,protected_beats_native_nominal_ci=gain['ci_low']>0,
        protection_gradient_exercised=all(r['protection_gradient_exercised'] for r in tables['scope'] if r['arm']=='protected'),
        exploratory=not dev,table_sha256=hashes,artifact_sha256=artifacts)))
    progress.advance()
    verify(root)
    progress.report('Complete; REVIEW only, no automatic adoption or target-domain tuning')


def check_code(plan):
    if plan['design'] != DESIGN or file_hash(PROTOCOL)!=plan['protocol_sha256']:
        raise ValueError('Changed protection design/protocol')
    for name,sha in plan['code_sha256'].items():
        if file_hash(REPO/name)!=sha:
            raise ValueError('Changed frozen dependency '+name)


def verify(root):
    root = Path(root).resolve()
    runtime.guard(root)
    p,d = old.read_sealed(root/'manifest.json'),old.read_sealed(root/'stage233_decision.json')
    check_code(p)
    dev = p['cohort']=='dev'
    if (d['schema']!=SCHEMA or d['plan_fingerprint']!=p['fingerprint'] or d['status']!='REVIEW_NATIVE_RELATIVE_LOSS_PROTECTION'
        or (d['full_trajectories'],d['training_runs'],d['new_training_updates'],d['confirmation_groups_opened'])!=((190,8,2048,0) if dev else (1107,0,0,0))
        or d['cohort']!=p['cohort'] or d['exploratory']==dev or set(d['table_sha256'])!={f'stage233_{n}.csv' for n in TABLES}):
        raise ValueError('Incomplete Stage233')
    for name,sha in (d['table_sha256']|d['artifact_sha256']).items():
        path = (root/name).resolve()
        if not path.is_relative_to(root) or file_hash(path)!=sha:
            raise ValueError('Changed Stage233 artifact '+name)
    return d,p


def load_models(root,plan,native,decision):
    models,scope,verified = {},[],{}
    rt = native.rt
    for fold in plan['folds']:
        for seed in source.SEEDS:
            for arm in TRAINED:
                path = model_path(root,fold['fold'],seed,arm)
                for q in (path,path.with_suffix('.receipt.json')):
                    rel = q.relative_to(root).as_posix()
                    if decision['artifact_sha256'].get(rel)!=file_hash(q):
                        raise ValueError('Source model file not bound by dev decision')
                    verified[rel] = file_hash(q)
                meta = old.read_sealed(path.with_suffix('.receipt.json'))['metadata']
                if any(meta[k]!=v for k,v in dict(plan_fingerprint=plan['fingerprint'],fold=fold['fold'],seed=seed,arm=arm,fit=fold['fit'],held=fold['held'],updates=256).items()):
                    raise ValueError('Wrong development model scope')
                payload = old.load_model(rt.torch,path,meta)
                model = spatial.build(rt.torch,rt.identity['embed_dim'],rt.lens_z,rt.search_side,seed,'matched_spatial').eval().requires_grad_(False)
                model.load_state_dict(payload['state'],strict=True)
                if old.model_digest(model)!=payload['scope']['state_sha256']:
                    raise ValueError('Changed trained model state')
                models[fold['fold'],seed,arm] = model
                scope.append(payload['scope'])
    return models,scope,verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort',choices=('dev','uav123'),required=True)
    for k in (194,226,229,76,89,93,121,170,188,191):
        parser.add_argument(f'--stage{k}-root',type=Path)
    parser.add_argument('--stage233-dev-root',type=Path)
    parser.add_argument('--stage226-bundle',type=Path,default=prior.frozen.DEFAULT226)
    parser.add_argument('--stage229-bundle',type=Path,default=prior.DEFAULT229)
    parser.add_argument('--stage207-bundle',type=Path,default=source.previous.DEFAULT207)
    parser.add_argument('--uav123-root',type=Path)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--check-results',action='store_true')
    args = parser.parse_args()
    root = args.output_dir.resolve()
    if args.check_results:
        verify(root)
        print('Stage233 verified; REVIEW only')
        return
    if args.stage226_root is None or args.checkpoint is None:
        parser.error('Need physical Stage226 and original checkpoint')
    ds226 = prior.frozen.source226(args.stage226_bundle)
    d226,p226,t226 = ds226
    source.check_code(p226)
    if old.read_sealed(args.stage226_root/'manifest.json')!=p226 or old.read_sealed(args.stage226_root/'stage226_decision.json')!=d226:
        raise ValueError('Wrong physical Stage226')
    config = dict(root=str(root),source226=str(args.stage226_root.resolve()),checkpoint=str(args.checkpoint.resolve()),gpu=args.gpu,cohort=args.cohort)
    ds207 = dev_source = None
    if args.cohort=='dev':
        import stage192_development_grid_rescue as inputs
        if args.stage194_root is None or any(getattr(args,f'stage{k}_root') is None for k in inputs.SOURCES):
            parser.error('Need frozen Stage194 features and seven development source trees')
        ds207 = source.previous.c.source207.source207(args.stage207_bundle)
        if not ds207[1]['same_source_runtime'] or any(ds207[1][k]!=p226[k] for k in ('entries','folds')):
            raise ValueError('Changed paired native training origin')
        config['source_paths'] = {str(k):str(getattr(args,f'stage{k}_root').resolve()) for k in inputs.SOURCES}
        sources,prior_plan,specs = ds226,p226,p226['entries']
    else:
        if args.stage233_dev_root is None or args.stage229_root is None or args.uav123_root is None:
            parser.error('Need completed Stage233 dev, physical Stage229 and UAV123')
        dev_source = verify(args.stage233_dev_root)
        if dev_source[1]['cohort']!='dev' or dev_source[1]['source226']!=d226['fingerprint']:
            raise ValueError('Wrong development training source')
        sources = prior.source229(args.stage229_bundle)
        prior.transfer.check_code(sources[1])
        if sources[1]['source226']!=d226['fingerprint'] or old.read_sealed(args.stage229_root/'manifest.json')!=sources[1] or old.read_sealed(args.stage229_root/'stage229_decision.json')!=sources[0]:
            raise ValueError('Wrong physical Stage229')
        config.update(source229=str(args.stage229_root.resolve()),dataset=str(args.uav123_root.resolve()))
        prior_plan,specs = sources[1],sources[1]['entries']
    protected = [args.checkpoint,args.stage226_root,args.stage226_bundle,args.stage207_bundle,*map(Path,config.get('source_paths',{}).values())]
    protected.extend(p for p in (args.stage194_root,args.stage229_root,args.uav123_root,args.stage229_bundle) if p is not None)
    if args.cohort=='uav123':
        protected.append(args.stage233_dev_root)
    source.protocol.safe_output(root,protected)
    with writer_lock(root):
        runtime.guard(root)
        if (root/'stage233_decision.json').exists():
            verify(root)
            return
        if not (root/'manifest.json').exists() and any(p.name!='collect.lock' for p in root.iterdir()):
            raise ValueError('Use independent empty protection output')
        import torch
        import stage192_development_grid_rescue as device
        torch.set_num_threads(1)
        actual = device.old.base.s103.s76.device_runtime(dict(runtime_identity=prior_plan['runtime']),torch,args.gpu)
        previous = old.read_sealed(root/'manifest.json') if (root/'manifest.json').exists() else None
        binding = source.previous.hardware.bind_runtime(prior_plan['runtime'],actual,None if previous is None else previous['runtime'])
        code = dict(p226['code_sha256'])
        for n in ('tools/stage227_confirmation.py','tools/stage79_confirmation.py','tools/stage228_deployment_cost.py','tools/stage229_uav123_transfer.py',
                  'tools/stage230_adapter_strength.py','tools/stage233_loss_protection.py','tools/run_stage233_loss_protection.sh'):
            code[n] = file_hash(REPO/n)
        plan = old.sealed(dict(schema=SCHEMA,cohort=args.cohort,entries=specs,folds=p226['folds'],runtime=actual,runtime_binding=binding,
            source226=d226['fingerprint'],historical_source=sources[0]['fingerprint'],checkpoint_sha256=file_hash(args.checkpoint),
            source207=None if ds207 is None else ds207[0]['fingerprint'],source233_dev=None if dev_source is None else dev_source[0]['fingerprint'],
            source_paths=config.get('source_paths'),dataset=config.get('dataset'),input_roots=dict(stage194=None if args.stage194_root is None else str(args.stage194_root.resolve()),
            stage226=config['source226'],stage229=config.get('source229'),stage233_dev=None if args.stage233_dev_root is None else str(args.stage233_dev_root.resolve())),
            code_sha256=code,protocol_sha256=file_hash(PROTOCOL),design=DESIGN))
        publish_identical(root/'manifest.json',plan)
        if args.cohort=='dev':
            entries,dataset = runtime.load_entries(config,plan)
        else:
            dataset = Path(config['dataset'])
            entries = {}
            for e in specs:
                files,gt,reader = prior.transfer.load_entry(dataset,e)
                entries[e['sequence']] = (files,gt,None,reader,'uav123_exploratory')
        source.protocol.safe_output(root,[dataset])
        native = runtime.open_runtime(config,plan,'stage233_'+args.cohort)
        try:
            banks,expected,models,scope = {},{},{},[]
            if args.cohort=='dev':
                frozen_models,_,verified = prior.frozen.load_bound_models(config,native,ds226)
                del frozen_models
                p194,d194,reader,_ = train_code.inputs.load_source(args.stage194_root.resolve())
                if d194['fingerprint']!=ds207[1]['source_stage194'] or any(p194[k]!=p226[k] for k in ('entries','folds')):
                    raise ValueError('Changed frozen feature origin')
                raw = {}
                for e in specs:
                    v = reader.arrays('features/'+e['sequence']+'.npz',dict(plan_fingerprint=p194['fingerprint'],sequence=e['sequence'],kind='native_parent_prefix'))
                    np.testing.assert_array_equal(v['frame_id'],e['sample_frames'])
                    if v['tokens'].shape!=(len(v['frame_id']),320,192) or not all(np.isfinite(a).all() for a in v.values()):
                        raise ValueError('Invalid frozen prefix bank')
                    raw[e['group']] = v
                for fold in plan['folds']:
                    for seed in source.SEEDS:
                        banks[fold['fold'],seed] = source.pair_bank(raw,fold,seed,ds207[2]['sampling'])[0]
                        expected[fold['fold'],seed] = next(r for r in t226['scope'] if (int(r['fold']),int(r['seed']),r['position'])==(fold['fold'],seed,'post'))
                publish_identical(root/'input_receipt.json',old.sealed(dict(plan_fingerprint=plan['fingerprint'],source194=d194['fingerprint'],
                    source207=ds207[0]['fingerprint'],source207_bundle_sha256=file_hash(args.stage207_bundle),feature_files=reader.verified,model_files=verified)))
            else:
                ddev,pdev = dev_source
                models,scope,verified = load_models(args.stage233_dev_root.resolve(),pdev,native,ddev)
                publish_identical(root/'model_receipt.json',old.sealed(dict(plan_fingerprint=plan['fingerprint'],source233_dev=ddev['fingerprint'],
                    dev_plan_fingerprint=pdev['fingerprint'],files=verified,weight_states={f'{f}/{s}/{a}':old.model_digest(m) for (f,s,a),m in models.items()},new_training_updates=0)))
            experiment(root,plan,native,banks,expected,models,scope,entries,dataset,config,sources)
        finally:
            for h in native.handles:
                h.remove()


if __name__=='__main__':
    main()
