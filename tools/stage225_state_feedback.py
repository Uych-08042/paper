"""Complete the frozen training-state x feedback experiment, without new training."""
import argparse
from contextlib import redirect_stdout,redirect_stderr
from pathlib import Path
import sys
from time import perf_counter
import traceback
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO/'tools'),str(REPO/'tracking')]
import stage225_state_feedback_common as c
import stage208_state_interaction as runtime
import stage212_state_experiment as dual
import stage215_same_model_replay as hardware
from experiment_progress import OverallProgress
from stage27_uav_collect import writer_lock
from stage27_uav_common import publish_identical
from stage4_common import file_hash,write_csv

old = c.old
PROTOCOL = REPO/'docs/experiments/06_sgla_uav_tracking/STAGE225_TRAINING_STATE_FEEDBACK.md'
RESULTS = REPO/'docs/experiments/06_sgla_uav_tracking/results'
DEFAULT207 = RESULTS/'stage207_results_20261126T070603Z_1751488.txt'
DEFAULT208 = RESULTS/'stage208_results_20261126T095430Z_1911332.txt'
DEFAULT212 = RESULTS/'stage212_results_20261126T153146Z_2174614.txt'


def check_code(plan):
    for n,h in plan['code_sha256'].items():
        if file_hash(REPO/n)!=h:
            raise ValueError('Changed frozen dependency '+n)
    if file_hash(PROTOCOL)!=plan['protocol_sha256']:
        raise ValueError('Changed Stage-225 protocol')


def load_models(config,native,sources,verified):
    d,p,t = sources[208]; t207 = sources[207][2]; rt = native.rt; models = {}; scope = []
    root = Path(config['source208']); device = next(rt.net.parameters()).device
    for fold in p['folds']:
        for seed in c.SEEDS:
            checks = []
            for origin in c.ORIGINS:
                rel = f"conditions/{origin}/training/f{fold['fold']}__s{seed}__matched_spatial.pt"
                path = c.source207.source.source_file(root,d,rel,verified)
                receipt = old.read_sealed(c.source207.source.source_file(root,d,path.with_suffix('.receipt.json').relative_to(root).as_posix(),verified))
                meta = receipt['metadata']; payload = old.load_model(rt.torch,path,meta)
                expected = dict(plan_fingerprint=runtime.training_plan(p,origin)['fingerprint'],fold=fold['fold'],seed=seed,
                    arm='matched_spatial',updates=256,fit=fold['fit'],held=fold['held'])
                if payload is None or any(meta[k]!=v for k,v in expected.items()):
                    raise ValueError('Wrong frozen training-state model')
                r = next(r for r in t['scope_summary'] if r['training_condition']==origin and r['arm']=='matched_spatial'
                         and int(r['fold'])==fold['fold'] and int(r['seed'])==seed)
                c.source207.previous.inputs.compare_scope(payload['scope'],{k:v for k,v in r.items() if k!='training_condition'})
                r207 = next(r for r in t207['scope_summary'] if r['training_condition']==origin and int(r['fold'])==fold['fold'] and int(r['seed'])==seed)
                if payload['scope']['state_sha256']!=r207['state_sha256']:
                    raise ValueError('Stage-208 correct model does not reproduce Stage-207')
                model = c.source207.spatial.build(rt.torch,rt.identity['embed_dim'],rt.lens_z,rt.search_side,seed,'matched_spatial').to(device).eval()
                model.load_state_dict(payload['state'],strict=True); model.requires_grad_(False)
                if old.model_digest(model)!=r['state_sha256']:
                    raise ValueError('Changed adapter state')
                models[fold['fold'],seed,origin] = model
                checks.append((meta['draws_sha256'],meta['initial_sha256']))
                scope.append(dict(fold=fold['fold'],seed=seed,training_origin=origin,state_sha256=r['state_sha256'],
                    source_file_sha256=verified[rel],initial_sha256=meta['initial_sha256'],draws_sha256=meta['draws_sha256'],
                    trainable_parameters=int(r['trainable_parameters']),new_training_updates=0,both_feedback_modes_same_weights=True))
            if len(set(checks))!=1:
                raise ValueError('Historical training budgets/draws/initialization not matched')
    return models,scope


def load_bound(config,native):
    sources = c.read_sources(config); verified = {}; models,scope = load_models(config,native,sources,verified)
    return models,scope,sources,verified


def jobs(plan,spec,models):
    fold = next(f['fold'] for f in plan['folds'] if spec['group'] in f['held'])
    return fold,[('native',0,None)]+[(a,s,models[fold,s,a.split('__')[0]]) for s in c.SEEDS for a in c.CELLS]


def evaluate_video(root,plan,native,models,spec,entry,dataset,progress,phase):
    files,gt,_,reader,_ = entry
    if phase!='full':
        files = files[:5]
    fold,work = jobs(plan,spec,models)
    for arm,seed,model in work:
        path = dual.path_for(root,phase,spec['sequence'],seed,arm)
        meta = dual.meta_for(plan,spec['sequence'],fold,seed,arm,model,phase)
        def compute():
            if arm=='native':
                return runtime.previous.trace(native,None,None,files,gt[0],reader,dataset,progress)
            return dual.dual_trace(native,model,arm.split('__')[1],files,gt[0],reader,dataset,progress)
        v,reused = old.cache(path,meta,compute)
        if reused:
            old.reused_work(progress,len(files)-1)
        c.state.audit(v,gt[0],len(files)-1,'native' if arm=='native' else arm.split('__')[1])
        if model is not None and old.model_digest(model)!=meta['model_sha256']:
            raise ValueError('Evaluation mutated adapter')
    native.assert_frozen()


def collect(root,plan,models,spec,entry,phase,artifacts):
    fold,work = jobs(plan,spec,models); values = {}
    frames = len(entry[0])-1 if phase=='full' else min(4,len(entry[0])-1)
    for a,s,model in work:
        path = dual.path_for(root,phase,spec['sequence'],s,a)
        v = dual.required(path,dual.meta_for(plan,spec['sequence'],fold,s,a,model,phase))
        c.state.audit(v,entry[1][0],frames,'native' if a=='native' else a.split('__')[1]);old.record(root,path,artifacts)
        values[a,s] = v
    return values


def check_controls(values,seq,phase):
    rows = []; raw = values['native',0]
    for seed in c.SEEDS:
        for origin in c.ORIGINS:
            v = values[origin+'__nn',seed]
            for a,b in (('frame_id','frame_id'),('parent','parent'),('reference_boxes','boxes'),('layer','layer'),('next_parent','boxes')):
                np.testing.assert_array_equal(v[a],raw[b],err_msg='nn native chain mismatch '+origin+' '+a)
            rows.append(dict(sequence=seq,phase=phase,seed=seed,training_origin=origin,native_state_exact=True))
    return rows


def historical(config,sources,spec,models,verified):
    result = {}; fold = next(f['fold'] for f in sources[208][1]['folds'] if spec['group'] in f['held']);seq = spec['sequence']
    for a,s in [('native',0)]+[(o+'__mm',s) for o in c.ORIGINS for s in c.SEEDS]+[('own_pair__nn',s) for s in c.SEEDS]:
        k = 212 if a=='own_pair__nn' else 208; d,p,_ = sources[k]
        source_arm = 'nn' if k==212 else ('native' if a=='native' else a.split('__')[0]+'__matched_spatial')
        model = None if a=='native' else models[fold,s,a.split('__')[0]]
        meta = dual.meta_for(p,seq,fold,s,source_arm,model,'full')
        rel = f'evaluation/{seq}__s{s}__{source_arm}.npz'
        local = {}; value = c.source207.bound_arrays(Path(config['source'+str(k)]),d,rel,meta,local)
        verified.update({str(k)+'/'+n:h for n,h in local.items()});result[a,s] = value
    return result


def bridge_sources(values,expected,seq,phase):
    rows = []
    for (a,s),ref in expected.items():
        v = values[a,s]; n = len(v['boxes'])
        keys = ('frame_id','parent','boxes','layer') if a.endswith('__mm') else tuple(k for k in v if k!='pipeline_ms')
        for k in keys:
            np.testing.assert_array_equal(v[k],ref[k][:n],err_msg='Historical bridge '+a+' '+k)
        rows.append(dict(sequence=seq,phase=phase,arm=a,seed=s,source_stage=212 if a=='own_pair__nn' else 208,
            exact=True,compared_fields='|'.join(keys),frames=n))
    return rows


def worker_main(config,sequences,phase,worker,channel):
    root = Path(config['root']); log = root/'worker_logs'/f'{phase}_{worker}.log';log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('w',encoding='utf8') as h,redirect_stdout(h),redirect_stderr(h):
        native = None
        try:
            plan = old.read_sealed(root/'manifest.json');check_code(plan);runtime.guard(root)
            native = runtime.open_runtime(config,plan,f'stage225_{phase}_{worker}')
            models,_,_,_ = load_bound(config,native);entries,dataset = runtime.load_entries(config,plan)
            progress = runtime.WorkerProgress(channel,worker)
            for seq in sequences:
                spec = next(e for e in plan['entries'] if e['sequence']==seq)
                evaluate_video(root,plan,native,models,spec,entries[seq],dataset,progress,phase)
            progress.flush();channel.put(('complete',worker,0,0))
        except BaseException:
            traceback.print_exc();channel.put(('error',worker,traceback.format_exc(),0));raise
        finally:
            if native is not None:
                for h in native.handles:h.remove()


def experiment(root,plan,native,models,scope,entries,dataset,config,sources):
    specs = [next(e for e in plan['entries'] if e['group'] in f['held']) for f in plan['folds']]
    sf = sum(min(4,len(entries[e['sequence']][0])-1) for e in specs)
    frames = sum(len(e[0])-1 for e in entries.values())
    progress = OverallProgress('Stage-225',len(plan['entries'])+18*sf+9*frames+1,unit='work')
    tables = {n:[] for n in c.TABLES};tables['model_scope'] = scope;artifacts = {};verified = {};start = perf_counter()
    if (root/'source_receipt.json').exists():artifacts['source_receipt.json'] = file_hash(root/'source_receipt.json')
    progress.report('Validate historical endpoints before new inference; no training')
    for spec in plan['entries']:
        historical(config,sources,spec,models,verified);progress.advance()
    progress.report('One-crop, matched dual-readout serial / independent spawn smoke')
    serial = runtime.run_workers(config,[e['sequence'] for e in specs],'serial',1,progress,target=worker_main)
    for spec in specs:
        v = collect(root,plan,models,spec,entries[spec['sequence']],'serial',artifacts)
        tables['control_replay'].extend(check_controls(v,spec['sequence'],'serial'))
        tables['source_replay'].extend(bridge_sources(v,historical(config,sources,spec,models,verified),spec['sequence'],'serial'))
    parallel = runtime.run_workers(config,[e['sequence'] for e in specs],'parallel',2,progress,target=worker_main)
    for spec in specs:
        seq = spec['sequence'];a = collect(root,plan,models,spec,entries[seq],'serial',artifacts);b = collect(root,plan,models,spec,entries[seq],'parallel',artifacts)
        tables['control_replay'].extend(check_controls(b,seq,'parallel'))
        tables['source_replay'].extend(bridge_sources(b,historical(config,sources,spec,models,verified),seq,'parallel'))
        for key in a:
            hardware.bridge(a[key],b[key]);tables['smoke'].append(dict(sequence=seq,arm=key[0],seed=key[1],exact=True,timing_excluded=True))
    progress.report('Full OOF training-state x feedback: 342 trajectories, zero updates')
    elapsed = runtime.run_workers(config,[e['sequence'] for e in plan['entries']],'full',plan['workers'],progress,target=worker_main)
    for spec in plan['entries']:
        seq = spec['sequence'];entry = entries[seq];values = collect(root,plan,models,spec,entry,'full',artifacts)
        tables['control_replay'].extend(check_controls(values,seq,'full'))
        tables['source_replay'].extend(bridge_sources(values,historical(config,sources,spec,models,verified),seq,'full'))
        fold,_ = jobs(plan,spec,models)
        for (a,s),v in values.items():
            row = old.describe_trace(v,values['native',0],entry[1],seq,a,s,fold)
            refs = c.SEEDS if a=='native' else [s]
            other = [old.describe_trace(v,values['own_pair__mm',ss],entry[1],seq,a,s,fold) for ss in refs]
            row.update(missed_matched_recoveries=float(np.mean([r['missed_native_recoveries'] for r in other])),
                matched_good_frame_loss=float(np.mean([r['native_good_frame_loss'] for r in other])),introduced_matched_failure=any(r['introduced_failure'] for r in other))
            tables['seed_video_summary'].append(row)
            tables['calls'].append(dict(sequence=seq,arm=a,seed=s,frames=len(v['boxes']),block_calls=int(v['block_calls'].sum()),
                head_calls=int(v['head_calls'].sum()),selector_calls=int(v['selector_calls'].sum()),crop_calls=int(v['crop_calls'].sum())))
            for layer in range(7,13):tables['routing'].append(dict(sequence=seq,arm=a,seed=s,fold=fold,layer=layer,frames=int((v['layer']==layer).sum())))
    tables['policy_summary'],tables['paired'],tables['factor_summary'],tables['seed_summary'] = c.summarize(tables['seed_video_summary'])
    tables['execution'] = [dict(phase=phase,workers=w,wall_seconds=t,new_training_updates=0) for phase,w,t in
        (('serial_smoke',1,serial),('parallel_smoke',2,parallel),('full',plan['workers'],elapsed))]
    publish_identical(root/'evaluation_source_receipt.json',old.sealed(dict(plan_fingerprint=plan['fingerprint'],files=verified)))
    artifacts['evaluation_source_receipt.json'] = file_hash(root/'evaluation_source_receipt.json')
    hashes = {}
    for n,rows in tables.items():
        path = root/f'stage225_{n}.csv';write_csv(path,rows);hashes[path.name] = file_hash(path)
    if progress.done!=progress.total-1:raise ValueError('Incomplete work budget')
    publish_identical(root/'stage225_decision.json',old.sealed(dict(schema=c.SCHEMA,status='REVIEW_TRAINING_STATE_FEEDBACK',plan_fingerprint=plan['fingerprint'],
        source_groups=len(plan['entries']),new_training_updates=0,full_evaluation_trajectories=len(tables['seed_video_summary']),confirmation_groups_opened=0,
        primary=[r for r in tables['paired'] if r['primary']],table_sha256=hashes,artifact_sha256=artifacts,wall_seconds=perf_counter()-start,
        interpretation='Frozen conditional training-source effects and feedback interaction; nonsignificance is not equivalence; no method adoption')))
    progress.advance();verify(root);progress.report('Complete')


def verify(root):
    root = Path(root).resolve();runtime.guard(root);p = old.read_sealed(root/'manifest.json');d = old.read_sealed(root/'stage225_decision.json');check_code(p)
    if (p['schema']!=c.SCHEMA or d['schema']!=c.SCHEMA or d['status']!='REVIEW_TRAINING_STATE_FEEDBACK' or d['plan_fingerprint']!=p['fingerprint']
        or (d['source_groups'],d['new_training_updates'],d['full_evaluation_trajectories'],d['confirmation_groups_opened'])!=(38,0,342,0)
        or len(d['primary'])!=1 or set(d['table_sha256'])!={f'stage225_{n}.csv' for n in c.TABLES}):
        raise ValueError('Incomplete Stage-225 result')
    if hardware.bind_runtime(p['runtime_binding']['source_runtime'],p['runtime'],p['runtime_binding']['bound_runtime'])!=p['runtime_binding']:
        raise ValueError('Changed runtime binding')
    for n,h in (d['table_sha256']|d['artifact_sha256']).items():
        path = (root/n).resolve()
        if not path.is_relative_to(root) or file_hash(path)!=h:raise ValueError('Changed artifact '+n)
    print('Stage-225 verified: frozen experiment, REVIEW only',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in (208,212,76,89,93,121,170,188,191):parser.add_argument(f'--stage{k}-root',type=Path)
    for k,default in ((207,DEFAULT207),(208,DEFAULT208),(212,DEFAULT212)):parser.add_argument(f'--stage{k}-bundle',type=Path,default=default)
    parser.add_argument('--checkpoint',type=Path);parser.add_argument('--gpu',type=int,default=0);parser.add_argument('--workers',type=int,choices=(1,2),default=2)
    parser.add_argument('--output-dir',type=Path,required=True);parser.add_argument('--check-results',action='store_true')
    args = parser.parse_args();root = args.output_dir.resolve()
    if args.check_results:verify(root);return
    import stage192_development_grid_rescue as inputs
    if args.checkpoint is None or any(getattr(args,f'stage{k}_root') is None for k in (208,212,*inputs.SOURCES)):
        parser.error('Need physical Stage208/212 runs, original checkpoint and all seven image source roots')
    config = dict(root=str(root),gpu=args.gpu,workers=args.workers,checkpoint=str(args.checkpoint.resolve()),
        **{'source'+str(k):str(getattr(args,f'stage{k}_root').resolve()) for k in (208,212)},
        **{'bundle'+str(k):str(getattr(args,f'stage{k}_bundle').resolve()) for k in (207,208,212)},
        source_paths={str(k):str(getattr(args,f'stage{k}_root').resolve()) for k in inputs.SOURCES})
    c.protocol.safe_output(root,[args.checkpoint,*[getattr(args,f'stage{k}_root') for k in (208,212,*inputs.SOURCES)]])
    with writer_lock(root):
        runtime.guard(root)
        if (root/'stage225_decision.json').exists():verify(root);return
        if not (root/'manifest.json').exists() and any(p.name!='collect.lock' for p in root.iterdir()):raise ValueError('Use an empty independent Stage-225 directory')
        sources = c.read_sources(config);_,source_plan,_ = sources[212]
        dual.check_code(source_plan);runtime.check_code(sources[208][1])
        import torch
        torch.set_num_threads(1)
        actual = inputs.old.base.s103.s76.device_runtime(dict(runtime_identity=source_plan['runtime']),torch,args.gpu)
        prior = old.read_sealed(root/'manifest.json') if (root/'manifest.json').exists() else None
        binding = hardware.bind_runtime(source_plan['runtime'],actual,None if prior is None else prior['runtime'])
        code = dict(source_plan['code_sha256'])
        for name in ('tools/stage225_state_feedback.py','tools/stage225_state_feedback_common.py','tools/run_stage225_state_feedback.sh','tools/stage215_same_model_replay.py'):
            code[name] = file_hash(REPO/name)
        plan = old.sealed(dict(schema=c.SCHEMA,entries=source_plan['entries'],folds=source_plan['folds'],runtime=actual,runtime_binding=binding,
            workers=args.workers,arms=list(c.ARMS),sources={str(k):dict(decision=sources[k][0]['fingerprint'],bundle_sha256=file_hash(config['bundle'+str(k)]),root=config.get('source'+str(k))) for k in sources},
            code_sha256=code,protocol_sha256=file_hash(PROTOCOL),design=dict(new_training_updates=0,origins=list(c.ORIGINS),feedback_modes=list(c.MODES),
                seeds=list(c.SEEDS),smoke_updates=4,primary='own_pair__nn_minus_native_pair__nn',historical_bridge='exact arrays; timing excluded')))
        publish_identical(root/'manifest.json',plan)
        entries,dataset = runtime.load_entries(config,plan);c.protocol.safe_output(root,[dataset]);native = runtime.open_runtime(config,plan,'stage225_training_state_feedback')
        try:
            models,scope,sources,verified = load_bound(config,native)
            publish_identical(root/'source_receipt.json',old.sealed(dict(plan_fingerprint=plan['fingerprint'],models=verified,source208_root=config['source208'])))
            experiment(root,plan,native,models,scope,entries,dataset,config,sources)
        finally:
            for h in native.handles:h.remove()


if __name__=='__main__':main()
