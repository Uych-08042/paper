"""Frozen OOF deployment equivalence and isolated, audit-free latency measurement."""
import argparse
from contextlib import ExitStack
import gc
import json
from pathlib import Path
import sys
from time import perf_counter
import uuid
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO/'tools'), str(REPO/'tracking')]
import stage227_confirmation as frozen
import stage208_factor_common as bound
from stage27_uav_collect import writer_lock
from stage27_uav_common import inside, read_rgb, publish_identical
from stage4_common import file_hash, fingerprint, write_csv
from experiment_progress import OverallProgress

source = frozen.source
old = source.old
runtime = source.runtime
PROTOCOL = REPO/'docs/experiments/06_sgla_uav_tracking/STAGE228_DEPLOYMENT_COST.md'
SCHEMA = 'stage228_frozen_deployment_cost_v1'
DESIGN = dict(search_frames=200, warmup_frames=20, repeats=5,
              bootstrap_samples=20000, bootstrap_seed=24194,
              new_training_updates=0, confirmation_groups_opened=0,
              batch_size=1, precision='float32', workers=1)
TABLES = ('model_scope', 'correctness', 'call_probe', 'latency', 'source_latency',
          'summary', 'paired', 'resources', 'execution')
QUALITY = ('frame_id', 'parent', 'boxes', 'reference_boxes', 'next_parent', 'layer')
TIMES = ('pipeline_median_ms', 'pipeline_p95_ms', 'io_pipeline_median_ms', 'io_pipeline_p95_ms')


def check_code(plan):
    for name, sha in plan['code_sha256'].items():
        if file_hash(REPO/name) != sha:
            raise ValueError('Changed frozen dependency '+name)
    if file_hash(PROTOCOL) != plan['protocol_sha256'] or plan['design'] != DESIGN:
        raise ValueError('Changed deployment protocol/design')


def remove_observers(native):
    for handle in native.handles:
        handle.remove()
    native.handles.clear()
    assert_no_hooks(native.rt)


def assert_no_hooks(rt, model=None):
    for net in (rt.net, model):
        if net is None:
            continue
        if any(m._forward_hooks or m._forward_pre_hooks for m in net.modules()):
            raise ValueError('Deployment measurement requires zero forward hooks')


def deploy_step(rt, model, position, image):
    """One shared crop/prefix/route; raw readout alone advances search state.

    Runtime prefix/selector and Stage-226 head/decode are frozen functions. Token
    references here are functional inputs, not cloned audit snapshots. The pre
    candidate's existing functional clone remains in Runtime.candidate.
    """
    if position not in source.ARMS or (model is None) != (position == 'native'):
        raise ValueError('Unknown deployment arm/model')
    parent = np.asarray(rt.tracker.state, float)
    rt.tracker.frame_id += 1
    with rt.torch.no_grad():
        search, factor = rt.prepare(image)
        prefix = rt.prefix(search)
        layer = rt.selected_layer(rt.selector(prefix))
        candidate = rt.backbone.blocks[layer-1](prefix)
        raw_output = source.head(rt, candidate)
        reference = source.previous.dual.decode(rt, raw_output, factor, parent, image)
        if position == 'native':
            box = reference
        else:
            if position == 'pre':
                output = rt.candidate(model.adapt(prefix, None), layer)
            else:
                output = source.head(rt, model.adapt(candidate, None))
            box = source.previous.dual.decode(rt, output, factor, parent, image)
    rt.tracker.state = reference.tolist()
    return box, reference, layer


def trace(native, model, position, files, initial, reader, dataset, progress):
    rt = native.rt
    assert_no_hooks(rt, model)
    native.initialize(reader(dataset, files[0]), initial)
    rows = []
    for frame, file in enumerate(files[1:], 1):
        parent = np.asarray(rt.tracker.state, float).copy()
        box, reference, layer = deploy_step(rt, model, position, reader(dataset, file))
        rows.append(dict(frame_id=frame, parent=parent, boxes=box,
                         reference_boxes=reference, next_parent=reference, layer=layer))
        progress.advance()
    return {k: np.asarray([r[k] for r in rows]) for k in QUALITY}


def bridge(value, reference):
    for key in QUALITY:
        np.testing.assert_array_equal(value[key], reference[key], err_msg='Deployment changed '+key)


def call_probe(native, model, position, files, initial, reader, dataset):
    rt = native.rt
    assert_no_hooks(rt, model)
    native.initialize(reader(dataset, files[0]), initial)
    counts = dict(block=np.zeros(12, int), head=0, selector=0)
    def block_hook(i):
        def called(*args): counts['block'][i] += 1
        return called
    def count(name):
        def called(*args): counts[name] += 1
        return called
    with ExitStack() as stack:
        for i, b in enumerate(rt.backbone.blocks):
            stack.callback(b.register_forward_hook(block_hook(i)).remove)
        stack.callback(rt.net.box_head.register_forward_hook(count('head')).remove)
        stack.callback(rt.backbone.MLP.register_forward_hook(count('selector')).remove)
        _, _, layer = deploy_step(rt, model, position, reader(dataset, files[1]))
    expected = np.zeros(12, int)
    expected[:6] = 1
    expected[layer-1] = 2 if position == 'pre' else 1
    np.testing.assert_array_equal(counts['block'], expected)
    if counts['head'] != (1 if position == 'native' else 2) or counts['selector'] != 1:
        raise ValueError('Changed deployment call structure')
    assert_no_hooks(rt, model)
    return dict(block_calls=int(counts['block'].sum()), head_calls=counts['head'],
                selector_calls=counts['selector'], layer=layer, timing_excluded=True)


def plain_reader(dataset, record):
    # SHA and dimensions are validated outside timing. This includes real file
    # read + decode + RGB conversion, but no integrity-audit overhead.
    return read_rgb(inside(dataset, record['file']))


def check_frames(dataset, files):
    for record in files:
        if file_hash(inside(dataset, record['file'])) != record['sha256']:
            raise ValueError('Changed deployment image '+record['file'])


def memory(rt, action):
    device = next(rt.net.parameters()).device
    if device.type != 'cuda':
        return -1  # CPU fixtures exercise control flow, never report GPU memory.
    if action == 'reset':
        rt.torch.cuda.reset_peak_memory_stats(device)
        return int(rt.torch.cuda.memory_allocated(device))
    if action == 'peak':
        return int(rt.torch.cuda.max_memory_allocated(device))
    return int(rt.torch.cuda.max_memory_reserved(device))


def measure(native, model, position, files, initial, reader, dataset, expected, session, progress):
    rt = native.rt
    assert_no_hooks(rt, model)
    native.initialize(reader(dataset, files[0]), initial)
    warmup = min(DESIGN['warmup_frames'], max(0, len(files)-2))
    pipeline, total, boxes, references, layers = [], [], [], [], []
    baseline = -1
    for frame, file in enumerate(files[1:], 1):
        if frame == warmup+1:
            source.train_code.sync(rt)
            baseline = memory(rt, 'reset')
        source.train_code.sync(rt)
        io_start = perf_counter()
        image = reader(dataset, file)
        start = perf_counter()
        box, reference, layer = deploy_step(rt, model, position, image)
        source.train_code.sync(rt)
        end = perf_counter()
        pipeline.append(1000*(end-start))
        total.append(1000*(end-io_start))
        boxes.append(box); references.append(reference); layers.append(layer)
        progress.advance()  # Outside both measured intervals; no per-frame files.
    for name, value in (('boxes', boxes), ('reference_boxes', references), ('layer', layers)):
        np.testing.assert_array_equal(value, expected[name][:len(boxes)], err_msg='Timing changed '+name)
    peak, reserved = memory(rt, 'peak'), memory(rt, 'reserved')
    assert_no_hooks(rt, model)
    return dict(pipeline_ms=np.asarray(pipeline), io_pipeline_ms=np.asarray(total),
                warmup_frames=np.asarray(warmup), baseline_allocated_bytes=np.asarray(baseline),
                peak_allocated_bytes=np.asarray(peak), peak_reserved_bytes=np.asarray(reserved),
                session_id=np.asarray(session), output_exact=np.asarray(True))


def timing_row(value, spec, fold, pos, seed, repeat, order):
    warm = int(value['warmup_frames'])
    if not bool(value['output_exact']) or len(value['pipeline_ms']) <= warm:
        raise ValueError('Missing measured frames or output gate')
    row = dict(group=spec['group'], sequence=spec['sequence'], fold=fold, position=pos,
               seed=seed, repeat=repeat, order=order, warmup_frames=warm,
               measured_frames=len(value['pipeline_ms'])-warm, session_id=str(value['session_id']),
               isolated=True, includes_audit_hooks=False, integrity_check_timed=False,
               io_cache_policy='warm_OS_cache_not_cold_disk', output_exact=True)
    for scope in ('pipeline', 'io_pipeline'):
        times = value[scope+'_ms'][warm:]
        if not np.isfinite(times).all() or (times <= 0).any():
            raise ValueError('Invalid latency')
        row[scope+'_median_ms'] = float(np.median(times))
        row[scope+'_p95_ms'] = float(np.quantile(times, .95))
        row[scope+'_mean_ms'] = float(times.mean())
    for name in ('baseline_allocated_bytes', 'peak_allocated_bytes', 'peak_reserved_bytes'):
        row[name] = int(value[name])
    return row


def summarize(rows, groups):
    cells, summaries, pairs = [], [], []
    for pos in source.ARMS:
        for group in groups:
            rr = [r for r in rows if r['group'] == group and r['position'] == pos]
            expected = {(s, r) for s in ([0] if pos == 'native' else source.SEEDS) for r in range(DESIGN['repeats'])}
            if len(rr) != len(expected) or {(r['seed'], r['repeat']) for r in rr} != expected:
                raise ValueError('Incomplete timing grid')
            cells.append(dict(group=group, position=pos,
                              **{k: float(np.mean([r[k] for r in rr])) for k in TIMES}))
        cc = [r for r in cells if r['position'] == pos]
        summaries.append(dict(position=pos, source_groups=len(groups),
                              **{'source_equal_'+k: float(np.mean([r[k] for r in cc])) for k in TIMES}))
    idx = {(r['position'], r['group']): r for r in cells}
    for a, b in (('post', 'pre'), ('post', 'native'), ('pre', 'native')):
        for metric in TIMES:
            ratios = np.asarray([idx[a, g][metric]/idx[b, g][metric] for g in groups])
            rng = np.random.default_rng(DESIGN['bootstrap_seed'])
            boot = ratios[rng.integers(len(groups), size=(DESIGN['bootstrap_samples'], len(groups)))].mean(1)
            pairs.append(dict(contrast=a+'_over_'+b, metric=metric,
                primary=(a, b, metric) == ('post', 'pre', 'pipeline_median_ms'),
                source_groups=len(groups), mean_ratio=float(ratios.mean()), median_ratio=float(np.median(ratios)),
                ci_low=float(np.quantile(boot, .025)), ci_high=float(np.quantile(boot, .975)),
                faster_sources=int((ratios < 1).sum()), slower_sources=int((ratios > 1).sum()),
                source_equal_delta_ms=float(np.mean([idx[a, g][metric]-idx[b, g][metric] for g in groups]))))
    return cells, summaries, pairs


def metadata(plan, spec, fold, pos, seed, model, phase, repeat=-1):
    return dict(plan_fingerprint=plan['fingerprint'], sequence=spec['sequence'], fold=fold,
                position=pos, seed=seed, phase=phase, repeat=repeat,
                model_sha256=None if model is None else old.model_digest(model))


def historical(config, sources, spec, fold, pos, seed, model, verified):
    d, p, _ = sources
    rel = f'evaluation/{spec["sequence"]}__s{seed}__{pos}.npz'
    meta = source.previous.dual.meta_for(p, spec['sequence'], fold, seed, pos, model, 'full')
    return bound.bound_arrays(Path(config['source226']), d, rel, meta, verified)


def activate(rt, model):
    if next(rt.net.parameters()).device.type == 'cuda':
        gc.collect()
        rt.torch.cuda.empty_cache()
    if model is not None:
        model.to(next(rt.net.parameters()).device)


def experiment(root, plan, native, models, scope, entries, dataset, config, sources):
    specs = plan['entries']; groups = [e['group'] for e in specs]
    full = sum(len(entries[e['sequence']][0])-1 for e in specs)
    timed = sum(min(DESIGN['search_frames'], len(entries[e['sequence']][0])-1) for e in specs)
    progress = OverallProgress('Stage-228', 5*full+25*timed+1, unit='frames')
    tables = {k: [] for k in TABLES}; tables['model_scope'] = scope
    artifacts, verified = {}, {}; rt = native.rt
    if (root/'model_receipt.json').exists():
        artifacts['model_receipt.json'] = file_hash(root/'model_receipt.json')
    device = next(rt.net.parameters()).device
    remove_observers(native)
    for m in models.values(): m.cpu()
    session = uuid.uuid4().hex
    started = perf_counter()
    progress.report('Full 38-source OOF equivalence before any deployment timing')
    # All 190 full correctness gates finish before the first timing segment.
    for spec in specs:
        seq = spec['sequence']; entry = entries[seq]
        fold, work = source.jobs(plan, spec, models)
        for pos, seed, model in work:
            meta = metadata(plan, spec, fold, pos, seed, model, 'correctness')
            path = root/'correctness'/f'{seq}__s{seed}__{pos}.npz'
            activate(rt, model)
            try:
                value, reused = old.cache(path, meta, lambda: trace(native, model, pos, entry[0], entry[1][0], entry[3], dataset, progress))
                if reused: old.reused_work(progress, len(entry[0])-1)
                reference = historical(config, sources, spec, fold, pos, seed, model, verified)
                bridge(value, reference)
                if model is not None and old.model_digest(model) != meta['model_sha256']:
                    raise ValueError('Changed frozen adapter')
                if spec == next(e for e in specs if e['group'] in plan['folds'][fold]['held']):
                    probe = call_probe(native, model, pos, entry[0], entry[1][0], entry[3], dataset)
                    tables['call_probe'].append(dict(sequence=seq, position=pos, seed=seed, **probe))
                old.record(root, path, artifacts)
                tables['correctness'].append(dict(group=spec['group'], sequence=seq, fold=fold,
                    position=pos, seed=seed, frames=len(value['boxes']), exact=True,
                    source_trajectory_sha256=verified[f'evaluation/{seq}__s{seed}__{pos}.npz'],
                    deployment_boxes_sha256=fingerprint(value['boxes'].tolist())))
            finally:
                if model is not None: model.cpu()
    native.assert_frozen()
    progress.report('Isolated audit-free timing; five rotated repeats on all development sources')
    for spec in specs:
        seq = spec['sequence']; entry = entries[seq]
        files = entry[0][:DESIGN['search_frames']+1]
        fold, work = source.jobs(plan, spec, models)
        check_frames(dataset, files)
        for repeat in range(DESIGN['repeats']):
            order = work[repeat:]+work[:repeat]
            for index, (pos, seed, model) in enumerate(order):
                meta = metadata(plan, spec, fold, pos, seed, model, 'timing', repeat)
                path = root/'timing'/f'{seq}__s{seed}__{pos}__r{repeat}.npz'
                expected_meta = metadata(plan, spec, fold, pos, seed, model, 'correctness')
                expected = source.previous.dual.required(root/'correctness'/f'{seq}__s{seed}__{pos}.npz', expected_meta)
                activate(rt, model)
                try:
                    value, reused = old.cache(path, meta, lambda: measure(native, model, pos, files, entry[1][0], plain_reader, dataset, expected, session, progress))
                    if reused: old.reused_work(progress, len(files)-1)
                    tables['latency'].append(timing_row(value, spec, fold, pos, seed, repeat, index))
                    old.record(root, path, artifacts)
                    if model is not None and old.model_digest(model) != meta['model_sha256']:
                        raise ValueError('Changed adapter during timing')
                finally:
                    if model is not None: model.cpu()
        check_frames(dataset, files)
    native.assert_frozen()
    assert_no_hooks(rt)
    tables['source_latency'], tables['summary'], tables['paired'] = summarize(tables['latency'], groups)
    base_parameters = sum(p.numel() for p in rt.net.parameters())
    for pos in source.ARMS:
        rr = [r for r in tables['latency'] if r['position'] == pos]
        counts = {sum(p.numel() for p in m.parameters()) for (f, s, a), m in models.items() if a == pos}
        if pos != 'native' and len(counts) != 1: raise ValueError('Inconsistent adapter size')
        extra = 0 if pos == 'native' else counts.pop()
        tables['resources'].append(dict(position=pos, native_parameters=base_parameters,
            adapter_parameters=extra, deployed_parameters=base_parameters+extra,
            resident_adapters=0 if pos == 'native' else 1, batch_size=1, precision='float32',
            peak_allocated_bytes_max=max(r['peak_allocated_bytes'] for r in rr),
            peak_reserved_bytes_max=max(r['peak_reserved_bytes'] for r in rr),
            gpu_memory_measured=device.type == 'cuda'))
    tables['execution'].append(dict(source_groups=len(specs), full_trajectories=len(tables['correctness']),
        timing_segments=len(tables['latency']), new_training_updates=0, confirmation_groups_opened=0,
        wall_seconds=perf_counter()-started, isolated=True, workers=1, offline=True,
        timing_sessions=len({r['session_id'] for r in tables['latency']}),
        resumed_segments=sum(r['session_id'] != session for r in tables['latency'])))
    receipt = root/'source_receipt.json'
    publish_identical(receipt, old.sealed(dict(plan_fingerprint=plan['fingerprint'], trajectories=verified)))
    artifacts[receipt.name] = file_hash(receipt)
    hashes = {}
    for name, rows in tables.items():
        path = root/f'stage228_{name}.csv'; write_csv(path, rows); hashes[path.name] = file_hash(path)
    primary = next(r for r in tables['paired'] if r['primary'])
    publish_identical(root/'stage228_decision.json', old.sealed(dict(schema=SCHEMA,
        status='REVIEW_FROZEN_DEPLOYMENT_COST', plan_fingerprint=plan['fingerprint'],
        new_training_updates=0, confirmation_groups_opened=0, source_groups=38,
        full_trajectories=190, timing_segments=950, all_outputs_exact=True,
        post_faster_than_pre_nominal_ci=primary['ci_high'] < 1, primary=primary,
        table_sha256=hashes, artifact_sha256=artifacts)))
    if progress.done != progress.total-1: raise ValueError('Incomplete progress')
    progress.advance(); verify(root); progress.report('Complete; review deployment cost alongside frozen AUC')


def verify(root):
    root = Path(root).resolve(); runtime.guard(root)
    plan = old.read_sealed(root/'manifest.json'); check_code(plan)
    decision = old.read_sealed(root/'stage228_decision.json')
    if (decision['schema'] != SCHEMA or decision['status'] != 'REVIEW_FROZEN_DEPLOYMENT_COST'
        or decision['plan_fingerprint'] != plan['fingerprint']
        or (decision['source_groups'], decision['full_trajectories'], decision['timing_segments'],
            decision['new_training_updates'], decision['confirmation_groups_opened']) != (38, 190, 950, 0, 0)
        or not decision['all_outputs_exact'] or not decision['primary']['primary']
        or set(decision['table_sha256']) != {f'stage228_{n}.csv' for n in TABLES}):
        raise ValueError('Incomplete Stage-228')
    for name, sha in (decision['table_sha256'] | decision['artifact_sha256']).items():
        path = (root/name).resolve()
        if not path.is_relative_to(root) or file_hash(path) != sha:
            raise ValueError('Changed Stage-228 artifact '+name)
    print('Stage-228 verified; frozen deployment evidence, no automatic adoption', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage226-root', type=Path)
    parser.add_argument('--stage226-bundle', type=Path, default=frozen.DEFAULT226)
    for k in (76, 89, 93, 121, 170, 188, 191): parser.add_argument(f'--stage{k}-root', type=Path)
    parser.add_argument('--checkpoint', type=Path); parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--check-results', action='store_true')
    args = parser.parse_args(); root = args.output_dir.resolve()
    if args.check_results: verify(root); return
    import stage192_development_grid_rescue as inputs
    if args.stage226_root is None or args.checkpoint is None or any(getattr(args, f'stage{k}_root') is None for k in inputs.SOURCES):
        parser.error('Need Stage226 frozen models/trajectories, original checkpoint and seven development input trees')
    sources = frozen.source226(args.stage226_bundle); d226, p226, _ = sources
    source.check_code(p226)
    if old.read_sealed(args.stage226_root/'manifest.json') != p226 or old.read_sealed(args.stage226_root/'stage226_decision.json') != d226:
        raise ValueError('Wrong physical Stage226 run')
    config = dict(root=str(root), source226=str(args.stage226_root.resolve()),
        checkpoint=str(args.checkpoint.resolve()), gpu=args.gpu,
        source_paths={str(k): str(getattr(args, f'stage{k}_root').resolve()) for k in inputs.SOURCES})
    source.protocol.safe_output(root, [args.checkpoint, args.stage226_root, args.stage226_bundle,
                                      *map(Path, config['source_paths'].values())])
    with writer_lock(root):
        runtime.guard(root)
        if (root/'stage228_decision.json').exists(): verify(root); return
        if not (root/'manifest.json').exists() and any(p.name != 'collect.lock' for p in root.iterdir()):
            raise ValueError('Use an empty independent Stage228 output')
        import torch
        torch.set_num_threads(1)
        actual = inputs.old.base.s103.s76.device_runtime(dict(runtime_identity=p226['runtime']), torch, args.gpu)
        prior = old.read_sealed(root/'manifest.json') if (root/'manifest.json').exists() else None
        binding = source.previous.hardware.bind_runtime(p226['runtime'], actual, None if prior is None else prior['runtime'])
        code = dict(p226['code_sha256'])
        for name in ('tools/stage227_confirmation.py', 'tools/stage79_confirmation.py',
                     'tools/stage228_deployment_cost.py', 'tools/run_stage228_deployment_cost.sh'):
            code[name] = file_hash(REPO/name)
        plan = old.sealed(dict(schema=SCHEMA, entries=p226['entries'], folds=p226['folds'],
            runtime=actual, runtime_binding=binding, source226=d226['fingerprint'],
            source226_bundle_sha256=file_hash(args.stage226_bundle), design=DESIGN,
            code_sha256=code, protocol_sha256=file_hash(PROTOCOL), source_paths=config['source_paths']))
        publish_identical(root/'manifest.json', plan)
        entries, dataset = runtime.load_entries(config, plan)
        source.protocol.safe_output(root, [dataset])
        native = runtime.open_runtime(config, plan, 'stage228_deployment')
        try:
            if any(p.dtype != torch.float32 for p in native.rt.net.parameters()):
                raise ValueError('Deployment requires unchanged float32 precision')
            models, scope, verified = frozen.load_bound_models(config, native, sources)
            publish_identical(root/'model_receipt.json', old.sealed(dict(plan_fingerprint=plan['fingerprint'], files=verified)))
            experiment(root, plan, native, models, scope, entries, dataset, config, sources)
        finally:
            for handle in native.handles: handle.remove()


if __name__ == '__main__': main()
