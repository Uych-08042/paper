"""Four-arm crop stability/visible-anchor experiment, including full OOF tracks."""
import argparse
from contextlib import nullcontext, redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import sys
from time import perf_counter
import traceback
from unittest.mock import patch
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO/'tools'), str(REPO/'tracking')]
import stage208_state_interaction as base
import stage209_reference_common as reference
import stage215_same_model_replay as hardware
import stage224_crop_common as common
import stage224_crop_model as model_code
from stage27_uav_collect import writer_lock
from stage27_uav_common import publish_identical
from stage4_common import file_hash, fingerprint, write_csv
from experiment_progress import OverallProgress

old = base.old
SCHEMA = common.SCHEMA
ARMS = model_code.ARMS
PROTOCOL = REPO/'docs/experiments/06_sgla_uav_tracking/STAGE224_CROP_STABILITY_TRUNCATION.md'
REPAIR_PROTOCOL = REPO/'docs/experiments/06_sgla_uav_tracking/STAGE224_ZERO_IDENTITY_FIX.md'
NUMERIC_REVISION = 'zero_identity_singleton_v2'
PROBE_REVISION = 'physical_support_adaptive_probe_v3'
PROBE_PROTOCOL = REPO/'docs/experiments/06_sgla_uav_tracking/STAGE224_SUPPORT_PROBE_FIX.md'
SOURCE_V2_HASHES = {
    'tools/stage224_crop_experiment.py':'f56eccd9c3f3f6af81470e96c3656ce3c85cf1d3ae76bf730a647583049f0df1',
    'tools/stage224_crop_common.py':'72d82f9bcfe2ba1c4abba1c7bbbb3c1a2b4dd20138deb1deef84d3d57286cdb6',
    'tools/run_stage224_crop_factorial.sh':'53c17c0cd38a6c9efad69ed477fabc66f5678360f59669ae0f3f548c92fdf244'}
FILES = ('tools/stage224_crop_model.py', 'tools/stage224_crop_common.py',
         'tools/stage224_crop_experiment.py', 'tools/run_stage224_crop_factorial.sh')


def check_code(plan):
    for n,h in plan['code_sha256'].items():
        if file_hash(REPO/n) != h:
            raise ValueError('Changed frozen dependency '+n)
    if file_hash(PROTOCOL) != plan['protocol_sha256']:
        raise ValueError('Changed Stage-224 protocol')
    if plan.get('numeric_revision') != NUMERIC_REVISION or file_hash(REPAIR_PROTOCOL) != plan.get('repair_protocol_sha256'):
        raise ValueError('Changed numeric repair binding; use the new identity-v2 output directory')
    if plan.get('probe_revision') != PROBE_REVISION or file_hash(PROBE_PROTOCOL) != plan.get('probe_protocol_sha256'):
        raise ValueError('Changed support/probe binding; use the new probe-v3 output directory')


def checked_feature_source(source, root, plan):
    source = Path(source).resolve()
    common.protocol.safe_output(root,[source])
    prior = old.read_sealed(source/'manifest.json')
    for k in ('schema','source194','source223_packet_sha256','entries','folds','runtime','design',
              'numeric_revision','protocol_sha256','repair_protocol_sha256'):
        if prior.get(k) != plan.get(k):
            raise ValueError('Feature source changed '+k)
    if set(prior['code_sha256']) != set(plan['code_sha256']):
        raise ValueError('Wrong feature-source dependency inventory')
    for name,sha in prior['code_sha256'].items():
        if sha != SOURCE_V2_HASHES.get(name,plan['code_sha256'][name]):
            raise ValueError('Feature source is not the known identity-v2 release: '+name)
    if prior.get('probe_revision') is not None:
        raise ValueError('Only original identity-v2 raw banks can be imported')
    return prior


def fail(root, metadata, step):
    publish_identical(root/'nonfinite_failure.json', old.sealed(dict(schema=SCHEMA, metadata=metadata, step=step)))
    raise FloatingPointError('Nonfinite Stage-224 computation; diagnostic sealed')


def tensor_batch(rt, bank, pairs):
    return {k: rt.torch.as_tensor(np.stack([bank[g][k][i] for g,i in pairs]),
             device=next(rt.net.parameters()).device, dtype=rt.torch.float32)
            for k in ('features', 'target', 'bounds', 'side', 'origin', 'pair_valid', 'pair_distance')}


def image_box(rt, head, maps, parent, factor, image_hw):
    """Execute the public tracker's selected-box Torch/Python arithmetic order.

    Do not replace cal_bbox/mean/search_size/factor by a NumPy dense surrogate:
    tiny rounding differences can exceed the pixel tolerance on large crops.
    """
    from lib.utils.box_ops import clip_box
    score,size,offset = maps
    if len(score) != 1:
        raise ValueError('Online image-box decoding requires a singleton view')
    box = head.cal_bbox(score*rt.tracker.output_window,size,offset).view(-1,4)
    cx,cy,w,h = (box.mean(dim=0)*rt.tracker.params.search_size/float(factor)).tolist()
    px,py,pw,ph = map(float,parent)
    half = .5*rt.tracker.params.search_size/float(factor)
    cx_real = cx+(px+.5*pw-half)
    cy_real = cy+(py+.5*ph-half)
    decoded = clip_box([cx_real-.5*w,cy_real-.5*h,w,h],int(image_hw[0]),int(image_hw[1]),margin=10)
    return np.asarray(decoded,float)


def zero_control(root,plan,rt,head,data,group,artifacts):
    """Retain per-view evidence before rejecting any zero-identity mismatch."""
    path = root/'zero_readout_diagnostics'/(group+'.npz')
    metadata = dict(plan_fingerprint=plan['fingerprint'],group=group,frame=int(data['frame_id'][0]),
                    kind='native_singleton_vs_zero_singleton_with_batch_diagnostic')
    def compute():
        feature = rt.torch.as_tensor(data['features'][0],device=next(rt.net.parameters()).device)
        zero = model_code.inference_maps(head,feature)
        raw = model_code.inference_maps(rt.net.box_head,feature)
        batched = rt.net.box_head.get_score_map(feature)
        rows = []
        for j,view in enumerate(model_code.VIEWS):
            one = lambda maps: tuple(v[j:j+1] for v in maps)
            zbox = image_box(rt,head,one(zero),data['parent'][0,j],data['factor'][0,j],data['image_hw'][0,j])
            rbox = image_box(rt,rt.net.box_head,one(raw),data['parent'][0,j],data['factor'][0,j],data['image_hw'][0,j])
            cell = lambda maps: int((maps[0][j]*rt.tracker.output_window).flatten().argmax())
            rows.append(dict(view=view,zero_cell=cell(zero),raw_singleton_cell=cell(raw),raw_batch4_cell=cell(batched),
                zero_box_error=float(np.abs(zbox-data['native_box'][0,j]).max()),
                raw_singleton_box_error=float(np.abs(rbox-data['native_box'][0,j]).max()),
                zero_score_error=float((zero[0][j]-raw[0][j]).abs().max()),
                zero_size_error=float((zero[1][j]-raw[1][j]).abs().max()),
                zero_offset_error=float((zero[2][j]-raw[2][j]).abs().max()),
                batch4_score_error=float((batched[0][j]-raw[0][j]).abs().max())))
        return {k:np.asarray([r[k] for r in rows]) for k in rows[0]}
    with rt.torch.no_grad():
        data_diag,_ = old.cache(path,metadata,compute)
    old.record(root,path,artifacts)
    report = old.sealed(dict(metadata,views=[{k:v[j].item() for k,v in data_diag.items()} for j in range(4)],
        tolerance_px=.001,numeric_revision=NUMERIC_REVISION))
    json_path = path.with_suffix('.json'); publish_identical(json_path,report)
    artifacts[json_path.relative_to(root).as_posix()] = file_hash(json_path)
    maximum = float(data_diag['zero_box_error'].max())
    if maximum > 1e-3 or not np.isfinite(data_diag['zero_box_error']).all():
        j = int(data_diag['zero_box_error'].argmax())
        raise ValueError(f'Zero-residual head mismatch: group={group}, frame={metadata["frame"]}, '
            f'view={data_diag["view"][j]}, max_error={maximum:.9g}px (>0.001px); diagnostics: {json_path}')
    return maximum,float(data_diag['raw_singleton_box_error'].max()),int((data_diag['raw_batch4_cell']!=data_diag['raw_singleton_cell']).sum())


def capture(native, image, parent, frame):
    rt = native.rt
    captured, factors = [], []
    handle = rt.net.box_head.register_forward_pre_hook(lambda module,args: captured.append(args[0].detach().cpu().numpy()[0].copy()))
    namespace = rt.tracker.track.__func__.__globals__
    sampler = namespace['sample_target']
    def sampled(*args, **kw):
        out = sampler(*args, **kw)
        factors.append(float(out[1]))
        return out
    try:
        rt.tracker.frame_id = int(frame)-1
        with patch.dict(namespace, sample_target=sampled):
            out = native.step(image, parent)
    finally:
        handle.remove()
    if len(captured) != 1 or len(factors) != 1:
        raise ValueError('Expected one original search and CENTER input')
    return captured[0], factors[0], out


def collect(root, plan, native, entries, dataset, source_bank, progress, artifacts, feature_source=None):
    rt = native.rt
    bank, sampling, controls = {}, [], []
    zero_head = model_code.build(rt.torch,rt.net.box_head,rt.identity['embed_dim']).to(next(rt.net.parameters()).device).requires_grad_(False)
    prior = checked_feature_source(feature_source,root,plan) if feature_source else None
    for spec in plan['entries']:
        g, seq = spec['group'], spec['sequence']
        src = source_bank[g]
        files, truth, _, reader, _ = entries[seq]
        np.testing.assert_array_equal(src['frame_id'], spec['sample_frames'])
        np.testing.assert_array_equal(src['truth'], truth[src['frame_id']])
        path = root/'features'/(seq+'.npz')
        meta = dict(plan_fingerprint=plan['fingerprint'], group=g, source_arrays_sha256=fingerprint({
            k: fingerprint(np.asarray(src[k]).tolist()) for k in ('frame_id','parent','factor','truth')}))
        def compute():
            if prior is not None:
                source_path = Path(feature_source)/'features'/(seq+'.npz')
                if source_path.with_suffix('.receipt.json').exists():
                    oldmeta = dict(meta,plan_fingerprint=prior['fingerprint'])
                    raw,_ = old.cache(source_path,oldmeta,lambda:(_ for _ in ()).throw(ValueError('Missing source feature')))
                    repaired = common.repair_support(raw,rt.tracker.params.search_size)
                    derived = {'coverage_fraction','stratum','pair_valid','pair_distance'}
                    for k in set(raw)-derived:
                        np.testing.assert_array_equal(repaired[k],raw[k],err_msg='Raw feature import changed '+k)
                    receipt_path = root/'feature_imports'/(seq+'.json')
                    publish_identical(receipt_path,old.sealed(dict(plan_fingerprint=plan['fingerprint'],source_plan=prior['fingerprint'],
                        source_path=str(source_path.resolve()),source_sha256=file_hash(source_path),
                        source_receipt_sha256=file_hash(source_path.with_suffix('.receipt.json')),
                        derived_fields_recomputed=sorted(derived),old_pairs=int(raw['pair_valid'].sum()),
                        new_pairs=int(repaired['pair_valid'].sum()),raw_arrays_unchanged=True)))
                    old.reused_work(progress,4*len(raw['frame_id']))
                    return repaired
            native.initialize(reader(dataset, files[0]), truth[0])
            rows = []
            for i, frame in enumerate(src['frame_id']):
                image = reader(dataset, files[int(frame)])
                parents = common.requested_parents(src['parent'][i], truth[frame], frame, g, rt.tracker.params.search_factor)
                current = []
                for parent in parents:
                    feature, factor, out = capture(native, image, parent, frame)
                    side, origin, bounds = common.window_geometry(parent, factor, rt.tracker.params.search_size, image.shape[:2])
                    target = old.executed_crop_roi(truth[frame], parent, factor, rt.tracker.params.search_size)
                    fraction,stratum = common.coverage(truth[frame],parent,factor,rt.tracker.params.search_size,image.shape[:2])
                    current.append(dict(features=feature, target=target, bounds=bounds, side=side, origin=origin,
                        parent=parent, factor=factor, image_hw=image.shape[:2], native_box=out['box'],
                        layer=out['layer'], coverage_fraction=fraction, stratum=stratum))
                    progress.advance()
                if float(np.max(np.abs(current[0]['native_box']-src['native_box'][i]))) > 1e-3:
                    raise ValueError('Native historical fixed-state box bridge failed (>0.001px)')
                distance = common.pair_distance(current[1]['origin'],current[2]['origin'])
                valid = current[1]['stratum'] == current[2]['stratum'] == 'full' and distance >= 1
                row = {k: np.asarray([v[k] for v in current]) for k in current[0]}
                rows.append(dict(row, frame_id=int(frame), truth=truth[frame], pair_valid=valid, pair_distance=max(distance, 1.)))
            return {k: np.asarray([v[k] for v in rows]) for k in rows[0]}
        value, reused = old.cache(path, meta, compute)
        if reused:
            old.reused_work(progress, 4*len(src['frame_id']))
        np.testing.assert_array_equal(value['frame_id'], src['frame_id'])
        for k in ('features','target','bounds','side','origin','parent','factor','native_box','truth'):
            if not np.isfinite(value[k]).all():
                raise ValueError('Nonfinite collected crop data')
        bank[g] = value
        old.record(root, path, artifacts)
        imported = root/'feature_imports'/(seq+'.json')
        if imported.exists():
            artifacts[imported.relative_to(root).as_posix()] = file_hash(imported)
        zero_error,raw_error,batch_changes = zero_control(root,plan,rt,zero_head,value,g,artifacts)
        progress.advance()
        controls.append(dict(group=g, samples=len(value['frame_id']), raw_box_max_error=float(np.abs(value['native_box'][:,0]-src['native_box']).max()),
            zero_head_box_max_error=zero_error,zero_head_control_views=4,
            raw_singleton_box_max_error=raw_error,batch4_peak_changes=batch_changes,
            raw_factor_max_error=float(np.abs(value['factor'][:,0]-src['factor']).max()),
            layer_differences=int((value['layer'][:,0]!=src['native_layer']).sum())))
        if controls[-1]['layer_differences'] or controls[-1]['raw_factor_max_error'] > 1e-12:
            raise ValueError('Native source route/crop bridge changed')
        for i, frame in enumerate(value['frame_id']):
            for j, view in enumerate(model_code.VIEWS):
                sampling.append(dict(group=g, frame=int(frame), view=view, stratum=str(value['stratum'][i,j]),
                    coverage_fraction=float(value['coverage_fraction'][i,j]), pair_valid=bool(value['pair_valid'][i]),
                    side=float(value['side'][i,j]), native_iou=float(old.tracking_iou(value['native_box'][i,j], value['truth'][i]))))
    native.assert_frozen()
    return bank, sampling, controls


def pool_metrics(rt, model, arm, bank, fold, seed, phase, progress):
    total = dict(task=0., consistency=0., regression=0., focal=0.)
    count = pair_count = zeros = 0
    with rt.torch.no_grad():
        for g in fold['fit']:
            for i in range(len(bank[g]['frame_id'])):
                _, stats = model_code.objective(rt.torch, model, arm, tensor_batch(rt, bank, [(g,i)]), rt.tracker.output_window)
                for key in total:
                    total[key] += float(stats[key])
                count += 1; pair_count += stats['pair_count']; zeros += stats['zero_heatmaps']; progress.advance()
    return dict(fold=fold['fold'], seed=seed, arm=arm, phase=phase, base_states=count, views=4*count,
        pair_count=pair_count, zero_heatmaps=zeros, **{k:v/count for k,v in total.items()})


def consistency_support(bank, fold, draws):
    scheduled = {1,2,len(draws)}
    eligible_steps = [step for step,(g,i) in enumerate(draws,1) if bool(bank[g]['pair_valid'][i])]
    return dict(fit_eligible_pairs=sum(int(np.asarray(bank[g]['pair_valid']).sum()) for g in fold['fit']),
        drawn_eligible_steps=len(eligible_steps),scheduled_eligible_steps=[step for step in eligible_steps if step in scheduled])


def probe_due(step, updates, pair_count, enabled, probe_max):
    return enabled and bool(pair_count) and (probe_max<=0 or step in (1,2,updates))


def train(root, plan, native, bank, fold, seed, arm, progress, artifacts):
    rt, torch = native.rt, native.rt.torch
    if set(fold['fit']) & set(fold['held']) or any(g not in bank for g in fold['fit']):
        raise ValueError('Invalid fit-only support')
    model = model_code.build(torch, rt.net.box_head, rt.identity['embed_dim']).to(next(rt.net.parameters()).device).eval()
    initial = old.model_digest(model)
    rng = np.random.default_rng(seed+100*fold['fold'])
    draws = [(fold['fit'][int(rng.integers(len(fold['fit'])))], 0) for _ in range(plan['design']['updates'])]
    draws = [(g, int(rng.integers(len(bank[g]['frame_id'])))) for g,_ in draws]
    meta = dict(plan_fingerprint=plan['fingerprint'], fold=fold['fold'], seed=seed, arm=arm,
        fit=fold['fit'], held=fold['held'], initial_sha256=initial, draws_sha256=fingerprint(draws), updates=len(draws))
    path = root/'training'/f"f{fold['fold']}__s{seed}__{arm}.pt"
    diagnostic = root/'probe_diagnostics'/f"f{fold['fold']}__s{seed}__{arm}.json"
    saved = old.load_model(torch, path, meta)
    if saved is not None:
        model.load_state_dict(saved['state'])
        if old.model_digest(model) != saved['scope']['state_sha256']:
            raise ValueError('Changed trained head')
        old.record(root, path, artifacts)
        if not diagnostic.exists():
            raise ValueError('Missing committed gradient audit')
        support_file = diagnostic.with_name(diagnostic.stem+'__support.json')
        if file_hash(diagnostic)!=saved.get('audit_sha256') or file_hash(support_file)!=saved.get('support_sha256'):
            raise ValueError('Changed committed gradient/support audit')
        artifacts[diagnostic.relative_to(root).as_posix()] = file_hash(diagnostic)
        artifacts[support_file.relative_to(root).as_posix()] = file_hash(support_file)
        old.reused_work(progress, len(draws)+2*sum(len(bank[g]['frame_id']) for g in fold['fit']))
        return model.requires_grad_(False), saved['scope'], saved['history'], saved['fit_pool']
    enabled = arm in ('stability','joint')
    support = consistency_support(bank,fold,draws)
    support_path = diagnostic.with_name(diagnostic.stem+'__support.json')
    publish_identical(support_path,old.sealed(dict(meta,probe_revision=PROBE_REVISION,**support)))
    artifacts[support_path.relative_to(root).as_posix()] = file_hash(support_path)
    if enabled and support['drawn_eligible_steps']==0:
        publish_identical(diagnostic,old.sealed(dict(meta,status='NO_ELIGIBLE_DRAWN_PAIRS',probe_revision=PROBE_REVISION,**support)))
        raise ValueError('No eligible consistency pairs drawn; diagnostics: '+str(diagnostic))
    pools = [pool_metrics(rt,model,arm,bank,fold,seed,'before',progress)]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-4)
    history = []; probe_max = 0.; probe_calls = 0
    for step,(g,i) in enumerate(draws, 1):
        opt.zero_grad(set_to_none=True)
        loss, stats = model_code.objective(torch,model,arm,tensor_batch(rt,bank,[(g,i)]),rt.tracker.output_window)
        if not torch.isfinite(loss):
            fail(root,meta,step)
        probe = 0.
        probed = probe_due(step,len(draws),stats['pair_count'],enabled,probe_max)
        if probed:
            grads = torch.autograd.grad(stats['consistency'],tuple(model.parameters()),retain_graph=True,allow_unused=True)
            if any(v is not None and not torch.isfinite(v).all() for v in grads):
                fail(root,meta,step)
            probe = max((float(v.abs().max()) for v in grads if v is not None),default=0.)
            probe_max = max(probe_max,probe); probe_calls += 1
        loss.backward()
        try:
            grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True))
        except RuntimeError:
            fail(root,meta,step)
        if any(p.grad is not None for p in rt.net.parameters()):
            raise ValueError('Gradient reached frozen encoder/native head')
        opt.step()
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            fail(root,meta,step)
        history.append(dict(fold=fold['fold'], seed=seed, arm=arm, step=step, group=g, sample=i,
            loss=float(loss.detach()), task=float(stats['task'].detach()), consistency=float(stats['consistency'].detach()),
            pair_count=stats['pair_count'], zero_heatmaps=stats['zero_heatmaps'], gradient_norm=grad, sensitivity_gradient_probe=probe,
            probe_executed=bool(probed),
            head_examples=4, prefix_examples=0))
        progress.advance()
    native.assert_frozen()
    audit = dict(meta,probe_revision=PROBE_REVISION,**support,probe_calls=probe_calls,gradient_max=probe_max,
        status='DISABLED_CONTROL' if not enabled else ('EFFECTIVE_GRADIENT_OBSERVED' if probe_max>0 else 'NO_EFFECTIVE_GRADIENT_ALL_ELIGIBLE'))
    if enabled and probe_max<=0:
        diagnostic.parent.mkdir(parents=True,exist_ok=True)
        hp = diagnostic.with_name(diagnostic.stem+'__history.csv'); write_csv(hp,history)
        audit.update(history_sha256=file_hash(hp),history_file=hp.name)
    publish_identical(diagnostic,old.sealed(audit))
    artifacts[diagnostic.relative_to(root).as_posix()] = file_hash(diagnostic)
    if enabled and probe_max <= 0:
        raise ValueError('No effective consistency gradient after every eligible update was checked; diagnostics: '+str(diagnostic))
    if old.model_digest(model) == initial:
        raise ValueError('Head did not update')
    pools.append(pool_metrics(rt,model,arm,bank,fold,seed,'after',progress))
    scope = dict(fold=fold['fold'], seed=seed, arm=arm, initial_sha256=initial, draws_sha256=meta['draws_sha256'],
        state_sha256=old.model_digest(model), updates=len(draws), examples=4*len(draws),
        trainable_parameters=sum(p.numel() for p in model.parameters()), sensitivity_gradient_probe_max=probe_max,
        consistency_probe_calls=probe_calls,drawn_eligible_steps=support['drawn_eligible_steps'],
        frozen_native_unchanged=True)
    old.save_model(torch,path,dict(state={k:v.detach().cpu() for k,v in model.state_dict().items()},scope=scope,history=history,fit_pool=pools,
        audit_sha256=file_hash(diagnostic),support_sha256=file_hash(support_path)),meta)
    old.record(root,path,artifacts)
    return model.requires_grad_(False),scope,history,pools


def readout(rt, model, data, progress):
    rows = []; torch = rt.torch
    with torch.no_grad():
        for i,frame in enumerate(data['frame_id']):
            feature = torch.as_tensor(data['features'][i],device=next(rt.net.parameters()).device)
            score,size,offset = model_code.inference_maps(model,feature)
            for j,view in enumerate(model_code.VIEWS):
                box = image_box(rt,model,(score[j:j+1],size[j:j+1],offset[j:j+1]),data['parent'][i,j],
                    data['factor'][i,j],data['image_hw'][i,j])
                cell = int((score[j]*rt.tracker.output_window).flatten().argmax())
                rows.append(dict(frame=int(frame),view=view,stratum=str(data['stratum'][i,j]),
                    output_iou=float(old.tracking_iou(box,data['truth'][i])),
                    native_iou=float(old.tracking_iou(data['native_box'][i,j],data['truth'][i])), selected_cell=cell))
            progress.advance()
    return rows


def trace(native, model, files, initial, reader, dataset, progress):
    rt = native.rt
    ctx = patch.object(rt.net.box_head,'get_score_map',model.get_score_map) if model is not None else nullcontext()
    native.initialize(reader(dataset,files[0]),initial)
    parent = np.asarray(initial,float); rows = []
    with ctx:
        for frame,file in enumerate(files[1:],1):
            image = reader(dataset,file)
            namespace = rt.tracker.track.__func__.__globals__; sampler = namespace['sample_target']; counts = [0]
            def sample(*a,**kw):
                counts[0] += 1
                return sampler(*a,**kw)
            base.previous.sync(rt); start = perf_counter()
            with patch.dict(namespace,sample_target=sample):
                out = native.step(image,parent)
            base.previous.sync(rt)
            if counts[0] != 1:
                raise ValueError('Expected single online crop')
            rows.append(dict(frame_id=frame,parent=parent.copy(),boxes=out['box'],layer=out['layer'],block_calls=out['block_calls'],
                head_calls=out['head_calls'],selector_calls=out['selector_calls'],crop_calls=counts[0],pipeline_ms=1000*(perf_counter()-start)))
            parent = out['box']; progress.advance()
    native.assert_frozen()
    return {k:np.asarray([r[k] for r in rows]) for k in rows[0]}


def jobs(plan,spec):
    fold = next(f['fold'] for f in plan['folds'] if spec['group'] in f['held'])
    return fold, [('native',0)]+[(a,s) for s in common.SEEDS for a in ARMS]


def load_models(root, plan, native):
    models = {}; rt = native.rt
    for fold in plan['folds']:
        for seed in common.SEEDS:
            for arm in ARMS:
                path = root/'training'/f"f{fold['fold']}__s{seed}__{arm}.pt"
                receipt = old.read_sealed(path.with_suffix('.receipt.json')); meta = receipt['metadata']
                if any(meta[k] != v for k,v in dict(plan_fingerprint=plan['fingerprint'],fold=fold['fold'],seed=seed,arm=arm,
                    fit=fold['fit'],held=fold['held'],updates=plan['design']['updates']).items()):
                    raise ValueError('Wrong worker model identity')
                saved = old.load_model(rt.torch,path,meta)
                if saved is None:
                    raise ValueError('Missing committed trained model')
                model = model_code.build(rt.torch,rt.net.box_head,rt.identity['embed_dim']).to(next(rt.net.parameters()).device).eval()
                model.load_state_dict(saved['state']); model.requires_grad_(False)
                if old.model_digest(model) != saved['scope']['state_sha256']:
                    raise ValueError('Worker state digest changed')
                models[fold['fold'],seed,arm] = model
    return models


def evaluate_video(root,plan,native,models,spec,entry,dataset,progress,phase):
    files,truth,_,reader,_ = entry
    if phase != 'full':
        files = files[:5]
    fold, arms = jobs(plan,spec)
    directory = root/'evaluation' if phase == 'full' else root/('smoke_'+phase)/'evaluation'
    for arm,seed in arms:
        model = None if arm == 'native' else models[fold,seed,arm]
        digest = None if model is None else old.model_digest(model)
        meta = dict(plan_fingerprint=plan['fingerprint'],sequence=spec['sequence'],fold=fold,seed=seed,arm=arm,state_sha256=digest,phase=phase)
        path = directory/f"{spec['sequence']}__s{seed}__{arm}.npz"
        value,reused = old.cache(path,meta,lambda:trace(native,model,files,truth[0],reader,dataset,progress))
        if reused:
            old.reused_work(progress,len(files)-1)
        old.audit_trace(value,truth[0],len(files)-1)
        if model is not None and old.model_digest(model) != digest:
            raise ValueError('Online evaluation modified trained state')


def worker_main(config,sequences,phase,worker,channel):
    root = Path(config['root']); log = root/'worker_logs'/f'{phase}_{worker}.log'; log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('w',encoding='utf8') as handle,redirect_stdout(handle),redirect_stderr(handle):
        native = None
        try:
            plan = old.read_sealed(root/'manifest.json'); check_code(plan); base.guard(root)
            native = base.open_runtime(config,plan,f'stage224_{phase}_{worker}')
            entries,dataset = base.load_entries(config,plan); models = load_models(root,plan,native)
            progress = base.WorkerProgress(channel,worker)
            for seq in sequences:
                spec = next(e for e in plan['entries'] if e['sequence'] == seq)
                evaluate_video(root,plan,native,models,spec,entries[seq],dataset,progress,phase)
            progress.flush(); channel.put(('complete',worker,0,0))
        except BaseException:
            traceback.print_exc(); channel.put(('error',worker,traceback.format_exc(),0)); raise
        finally:
            if native is not None:
                for h in native.handles:
                    h.remove()


def aggregate(root,plan,entries,tables,artifacts):
    for spec in plan['entries']:
        fold, arms = jobs(plan,spec); truth = entries[spec['sequence']][1]; baseline = None
        for arm,seed in arms:
            path = root/'evaluation'/f"{spec['sequence']}__s{seed}__{arm}.npz"
            receipt = old.read_sealed(path.with_suffix('.receipt.json'))
            value,_ = old.cache(path,receipt['metadata'],lambda:(_ for _ in ()).throw(ValueError('Incomplete trajectory')))
            old.audit_trace(value,truth[0],len(truth)-1)
            if arm == 'native':
                baseline = value
            row = old.describe_trace(value,baseline,truth,spec['sequence'],arm,seed,fold)
            row['group'] = spec['group']; tables['seed_video'].append(row); old.record(root,path,artifacts)
    tables['policy_summary'],tables['paired'] = common.summarize(tables['seed_video'],metrics=(
        'auc','low_iou_fraction','longest_failure_fraction','missed_native_recoveries','native_good_frame_loss'))


def compare_smoke(root,plan,specs,entries,artifacts):
    rows = []
    for spec in specs:
        _, arms = jobs(plan,spec)
        for arm,seed in arms:
            values = []
            for mode in ('serial','parallel'):
                path = root/f'smoke_{mode}'/'evaluation'/f"{spec['sequence']}__s{seed}__{arm}.npz"
                receipt = old.read_sealed(path.with_suffix('.receipt.json'))
                value,_ = old.cache(path,receipt['metadata'],lambda:(_ for _ in ()).throw(ValueError('Missing smoke')))
                old.audit_trace(value,entries[spec['sequence']][1][0],min(4,len(entries[spec['sequence']][0])-1))
                values.append(value); old.record(root,path,artifacts)
            if set(values[0]) != set(values[1]):
                raise ValueError('Parallel output keys changed')
            for k in values[0]:
                if k != 'pipeline_ms':
                    np.testing.assert_array_equal(values[0][k],values[1][k],err_msg='Serial/parallel mismatch '+k)
            rows.append(dict(sequence=spec['sequence'],arm=arm,seed=seed,frames=len(values[0]['boxes']),exact=True))
    return rows


def experiment(root,plan,native,entries,dataset,source_bank,config):
    n = sum(len(v['frame_id']) for v in source_bank.values())
    frames = sum(len(v[0])-1 for v in entries.values())
    smoke_specs = plan['entries'][:2]
    smoke_frames = sum(min(4,len(entries[e['sequence']][0])-1) for e in smoke_specs)
    trained = len(plan['folds'])*len(common.SEEDS)*len(ARMS)
    fit_states = sum(sum(len(source_bank[g]['frame_id']) for g in f['fit']) for f in plan['folds'])
    per_fold = len(common.SEEDS)*len(ARMS)
    trajectories_per_source = 1+per_fold
    total = (4*n+len(plan['entries'])+trained*plan['design']['updates']+2*per_fold*fit_states+
             trained*n+2*trajectories_per_source*smoke_frames+trajectories_per_source*frames+1)
    progress = OverallProgress('Stage-224',total,unit='work')
    tables = {k:[] for k in common.TABLES}; artifacts = {}; started = perf_counter()
    if (root/'source_receipt.json').exists():
        artifacts['source_receipt.json'] = file_hash(root/'source_receipt.json')
    progress.report('Four-view F7 collection / verified reuse; controlled GT crops are offline only')
    bank,tables['sampling'],tables['source_replay'] = collect(root,plan,native,entries,dataset,source_bank,progress,artifacts,config.get('feature_source'))
    models = {}
    for fold in plan['folds']:
        for seed in common.SEEDS:
            scopes = []
            for arm in ARMS:
                model,scope,history,pools = train(root,plan,native,bank,fold,seed,arm,progress,artifacts)
                models[fold['fold'],seed,arm] = model
                scopes.append(scope); tables['scope'].append(scope); tables['training'].extend(history); tables['fit_pool'].extend(pools)
                for g,data in bank.items():
                    path = root/'readout'/f"f{fold['fold']}__s{seed}__{arm}__{g}.npz"
                    meta = dict(plan_fingerprint=plan['fingerprint'],fold=fold['fold'],seed=seed,arm=arm,group=g,state_sha256=scope['state_sha256'])
                    def compute():
                        rr = readout(native.rt,model,data,progress)
                        return {k:np.asarray([r[k] for r in rr]) for k in rr[0]}
                    value,reused = old.cache(path,meta,compute)
                    if reused:
                        old.reused_work(progress,len(data['frame_id']))
                    for i in range(len(value['frame'])):
                        tables['cells'].append(dict(fold=fold['fold'],seed=seed,arm=arm,group=g,split='fit' if g in fold['fit'] else 'held',
                            **{k:v[i].item() for k,v in value.items()}))
                    old.record(root,path,artifacts)
            for k in ('initial_sha256','draws_sha256','trainable_parameters','updates','examples'):
                if len({s[k] for s in scopes}) != 1:
                    raise ValueError('Factorial training mismatch '+k)
            states = {s['arm']:s['state_sha256'] for s in scopes}
            for arm in ('stability','truncation'):
                if states[arm] == states['baseline']:
                    raise ValueError('Factorial intervention did not change trained state: '+arm)
    tables['group_metrics'] = common.group_readout(tables['cells'])
    tables['readout_summary'],tables['readout_paired'] = common.summarize(tables['group_metrics'],strata=('all','full','partial','absent'),
        metrics=('output_iou','good_fraction','severe_fraction','native_good_to_severe'))
    progress.report('Independent serial/parallel smoke, then all 38 sources full OOF')
    smoke_sequences = [e['sequence'] for e in smoke_specs]
    serial_seconds = base.run_workers(config,smoke_sequences,'serial',1,progress,target=worker_main)
    parallel_seconds = base.run_workers(config,smoke_sequences,'parallel',2,progress,target=worker_main)
    tables['parallel_smoke'] = compare_smoke(root,plan,smoke_specs,entries,artifacts)
    full_seconds = base.run_workers(config,[e['sequence'] for e in plan['entries']],'full',config['workers'],progress,target=worker_main)
    aggregate(root,plan,entries,tables,artifacts)
    tables['execution'] = [dict(seconds=perf_counter()-started,full_seconds=full_seconds,serial_smoke_seconds=serial_seconds,
        parallel_smoke_seconds=parallel_seconds,workers=config['workers'],new_full_trajectories=len(tables['seed_video']),
        collection_search_budget=4*n,collection_image_read_budget=n+len(plan['entries']),
        imported_feature_searches=sum(4*len(bank[e['group']]['frame_id']) for e in plan['entries']
            if (root/'feature_imports'/(e['sequence']+'.json')).exists()),train_head_examples=4*len(tables['training']),
        zero_head_control_examples=4*len(plan['entries']),
        native_head_replay_examples=8*len(plan['entries']),
        consistency_probe_extra_backwards=sum(int(r['probe_executed']) for r in tables['training']),
        fixed_readout_head_examples=4*trained*n,fit_pool_head_examples=8*per_fold*fit_states,confirmation_groups_opened=0)]
    hashes = {}
    for name,rows in tables.items():
        path = root/f'stage224_{name}.csv'; write_csv(path,rows); hashes[path.name] = file_hash(path)
    decision = old.sealed(dict(schema=SCHEMA,status='REVIEW_CROP_STABILITY_VISIBLE_ANCHOR',plan_fingerprint=plan['fingerprint'],
        training_runs=trained,training_updates=len(tables['training']),full_trajectories=len(tables['seed_video']),
        confirmation_groups_opened=0,primary=[r for r in tables['paired'] if r['primary']],table_sha256=hashes,artifact_sha256=artifacts))
    if progress.done != progress.total-1:
        raise ValueError(f'Work budget mismatch {progress.done} vs {progress.total-1}')
    publish_identical(root/'stage224_decision.json',decision); progress.advance(); verify(root); progress.report('Complete')


def verify(root):
    root = Path(root).resolve(); base.guard(root)
    plan,decision = old.read_sealed(root/'manifest.json'),old.read_sealed(root/'stage224_decision.json')
    check_code(plan)
    if (plan['schema'] != SCHEMA or decision['schema'] != SCHEMA or decision['plan_fingerprint'] != plan['fingerprint']
        or decision['training_runs'] != 2*len(common.SEEDS)*len(ARMS)
        or decision['training_updates'] != decision['training_runs']*plan['design']['updates']
        or decision['full_trajectories'] != (1+len(common.SEEDS)*len(ARMS))*len(plan['entries']) or decision['confirmation_groups_opened'] != 0
        or len(decision['primary']) != 1 or decision['status'] != 'REVIEW_CROP_STABILITY_VISIBLE_ANCHOR'):
        raise ValueError('Incomplete Stage-224 scope')
    if set(decision['table_sha256']) != {f'stage224_{n}.csv' for n in common.TABLES}:
        raise ValueError('Wrong result inventory')
    for name,sha in (decision['table_sha256']|decision['artifact_sha256']).items():
        path = (root/name).resolve()
        if not path.is_relative_to(root) or file_hash(path) != sha:
            raise ValueError('Changed Stage-224 artifact '+name)
    print('Stage-224 verified: execution/exports only; REVIEW is not method adoption',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    keys = (194,76,89,93,121,170,188,191)
    for k in keys:
        parser.add_argument(f'--stage{k}-root',type=Path)
    parser.add_argument('--checkpoint',type=Path); parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--workers',type=int,choices=(1,2),default=2)
    parser.add_argument('--output-dir',type=Path,required=True); parser.add_argument('--check-results',action='store_true')
    parser.add_argument('--feature-source',type=Path,help='Verified identity-v2 raw bank; support is recomputed, models are not imported')
    args = parser.parse_args(); root = args.output_dir.resolve()
    if args.check_results:
        verify(root); return
    if args.checkpoint is None or any(getattr(args,f'stage{k}_root') is None for k in keys):
        parser.error('Need original checkpoint, Stage194 and all seven frozen dataset source roots')
    common.protocol.safe_output(root,[args.checkpoint,*[getattr(args,f'stage{k}_root') for k in keys]])
    if args.feature_source:
        common.protocol.safe_output(root,[args.feature_source])
    with writer_lock(root):
        base.guard(root)
        if (root/'stage224_decision.json').exists():
            verify(root); return
        if not (root/'manifest.json').exists() and any(p.name!='collect.lock' for p in root.iterdir()):
            raise ValueError('Use an empty independent experiment directory')
        _,p208,_ = reference.source208(REPO/'docs/experiments/06_sgla_uav_tracking/results/stage208_results_20261126T095430Z_1911332.txt')
        p194,d194,reader,_ = base.previous.inputs.load_source(args.stage194_root.resolve())
        if any(p194[k]!=p208[k] for k in ('entries','folds')):
            raise ValueError('Changed frozen roster/split')
        import torch
        import stage192_development_grid_rescue as sources
        torch.set_num_threads(1)
        actual = sources.old.base.s103.s76.device_runtime(dict(runtime_identity=p208['runtime']),torch,args.gpu)
        previous = old.read_sealed(root/'manifest.json') if (root/'manifest.json').exists() else None
        binding = hardware.bind_runtime(p208['runtime'],actual,None if previous is None else previous['runtime'])
        base.check_code(p208)
        code = {n:file_hash(REPO/n) for n in p208['code_sha256']}
        for n in (*FILES,'tools/stage209_reference_common.py','tools/stage215_same_model_replay.py'):
            code[n] = file_hash(REPO/n)
        packet = REPO/'docs/experiments/06_sgla_uav_tracking/results/stage223_results_20261128T171446Z_524144.txt'
        if file_hash(packet) != '8bca754ce70570e5af5f7d7019ff32e553579249035fafde1aff86cc9f5c934f':
            raise ValueError('Changed reviewed Stage223 design evidence')
        plan = old.sealed(dict(schema=SCHEMA,source194=d194['fingerprint'],source223_packet_sha256=file_hash(packet),
            numeric_revision=NUMERIC_REVISION,repair_protocol_sha256=file_hash(REPAIR_PROTOCOL),
            probe_revision=PROBE_REVISION,probe_protocol_sha256=file_hash(PROBE_PROTOCOL),
            entries=p208['entries'],folds=p208['folds'],runtime=actual,runtime_binding=binding,code_sha256=code,
            protocol_sha256=file_hash(PROTOCOL),design=dict(updates=common.UPDATES,views=list(model_code.VIEWS),
                seeds=list(common.SEEDS),arms=list(ARMS),learning_rate=1e-5,weight_decay=1e-4,gradient_clip=1.,consistency_weight=1.,
                cut_fraction=.5,full_shift_fraction=.15,trainable='copied CENTER plus common zero corner residual',workers=args.workers)))
        if args.feature_source:
            prior = checked_feature_source(args.feature_source,root,plan)
            body = {k:v for k,v in plan.items() if k!='fingerprint'}
            body['feature_source'] = dict(root=str(args.feature_source.resolve()),plan_fingerprint=prior['fingerprint'],
                manifest_sha256=file_hash(args.feature_source/'manifest.json'))
            plan = old.sealed(body)
        publish_identical(root/'manifest.json',plan)
        config = dict(root=str(root),checkpoint=str(args.checkpoint.resolve()),gpu=args.gpu,workers=args.workers,
            feature_source=str(args.feature_source.resolve()) if args.feature_source else None,
            source_paths={str(k):str(getattr(args,f'stage{k}_root').resolve()) for k in sources.SOURCES})
        entries,dataset = base.load_entries(config,plan); common.protocol.safe_output(root,[dataset])
        native = base.open_runtime(config,plan,'stage224_training')
        try:
            rt = native.rt
            if (rt.identity['embed_dim'],rt.lens_z,rt.lens_x,rt.search_side)!=(192,64,256,16):
                raise ValueError('Original V1 token layout changed')
            source_bank = {}
            for spec in p194['entries']:
                value = reader.arrays(f"features/{spec['sequence']}.npz",dict(plan_fingerprint=p194['fingerprint'],sequence=spec['sequence'],kind='native_parent_prefix'))
                np.testing.assert_array_equal(value['frame_id'],spec['sample_frames']); source_bank[spec['group']] = value
            publish_identical(root/'source_receipt.json',old.sealed(dict(plan_fingerprint=plan['fingerprint'],features=reader.verified)))
            experiment(root,plan,native,entries,dataset,source_bank,config)
        finally:
            for h in native.handles:
                h.remove()


if __name__ == '__main__':
    main()
