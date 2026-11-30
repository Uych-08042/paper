"""Read-only CPU audit of oracle gains and frozen probe fit/held/target errors."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter
import numpy as np
REPO=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(REPO/'tools'),str(REPO/'tracking')]
import stage231_selectability as prior
import stage232_gain_common as c
old=prior.old;source=prior.source
from stage4_common import file_hash,fingerprint,write_csv
from stage27_uav_common import publish_identical
from stage27_uav_collect import writer_lock
from experiment_progress import OverallProgress
from validation_metrics import tracking_iou
SCHEMA='stage232_cached_gain_diagnostic_v1'
PROTOCOL=REPO/'docs/experiments/06_sgla_uav_tracking/STAGE232_GAIN_DIAGNOSTIC.md'
BUNDLES={'dev':prior.RESULTS/'stage231_dev_results_20261130T121204Z_1873284.txt','uav123':prior.RESULTS/'stage231_uav123_results_20261130T123616Z_1873284.txt'}
SHAS={'dev':'9bd5801d0fe87232ad2973d23deb2c678a0a50fc6b265c73c4744034185830fa','uav123':'1c619cfc6281d38c244e5ccb0305d47c751f3e693ba299d1d952cc3480e7031b'}
TABLES=('probe_reconstruction','source_replay','case_metrics','gain_errors','gain_error_source','gain_error_summary',
        'oracle_decomposition','oracle_source','oracle_summary','feature_shift','feature_summary','calibration','calibration_summary','paired','execution')


def bundle(path,prefix,sha):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=sha:raise ValueError('Need exact reviewed '+prefix+' bundle')
    parts=re.split(rb'\r?\n===== ([^\r\n]+) =====\r?\n',raw);pp={parts[i].decode():parts[i+1] for i in range(1,len(parts),2)}
    d,p=[json.loads(pp[n]) for n in (prefix+'_decision.json','manifest.json')]
    for v in (d,p):
        if old.sealed({k:w for k,w in v.items() if k!='fingerprint'})!=v:raise ValueError('Changed source fingerprint')
    if len(pp)!=len(d['table_sha256'])+2:raise ValueError('Incomplete source tables')
    tables={}
    for name,h in d['table_sha256'].items():
        if hashlib.sha256(pp[name]).hexdigest()!=h:raise ValueError('Changed source table '+name)
        tables[name.removeprefix(prefix+'_').removesuffix('.csv')]=list(csv.DictReader(io.StringIO(pp[name].decode())))
    return d,p,tables


def physical(root,sources,prefix):
    d,p,_=sources
    if old.read_sealed(root/'manifest.json')!=p or old.read_sealed(root/(prefix+'_decision.json'))!=d:raise ValueError('Wrong physical '+prefix)


def bound(root,sources,rel,meta,verified):
    return prior.deploy.bound.bound_arrays(root,sources[0],rel,meta,verified)


def case_data(config,sources,phase,e,f,s,entries,verified):
    cohort='uav123' if phase=='uav123' else 'dev';s231=sources['231_'+cohort];s230=sources['230_'+cohort]
    root231=Path(config['root231_'+cohort]);root230=Path(config['root230_'+cohort]);p=s231[1]
    native_rel=prior.native_path(root231,e).relative_to(root231).as_posix()
    raw=bound(root231,s231,native_rel,prior.native_meta(p,e),verified['231_'+cohort]);files,gt=entries[cohort][e['sequence']]
    if len(raw['boxes'])!=len(files)-1 or raw['x'].shape!=(len(files)-1,4) or not np.isfinite(raw['x']).all():raise ValueError('Changed native features')
    np.testing.assert_array_equal(raw['frame_id'],np.arange(1,len(files)))
    np.testing.assert_array_equal(raw['parent'],np.vstack((gt[0],raw['boxes'][:-1])))
    np.testing.assert_array_equal(raw['reference_boxes'],raw['boxes']);np.testing.assert_array_equal(raw['next_parent'],raw['boxes'])
    scope=next(r for r in s230[2]['model_scope'] if (int(r['model_fold']),int(r['seed']))==(f,s))
    base_hash=scope['state_sha256'];values=[raw['boxes']];hashes={e['sequence']+'/native':file_hash(root231/native_rel)}
    for a,alpha in (('half',.5),('full',1.)):
        if phase=='fit':
            rel=f'fit_trace/{e["sequence"]}__f{f}__s{s}__{a}.npz'
            meta=dict(plan_fingerprint=p['fingerprint'],sequence=e['sequence'],fold=f,seed=s,alpha=alpha,base_model_sha256=base_hash,role='fit_sources_only')
            value=bound(root231,s231,rel,meta,verified['231_'+cohort]);h=file_hash(root231/rel)
        else:
            rel=f'evaluation/{e["sequence"]}__f{f}__s{s}__{a}.npz'
            meta=dict(plan_fingerprint=s230[1]['fingerprint'],sequence=e['sequence'],arm=a,model_fold=f,seed=s,alpha=alpha,base_model_sha256=base_hash)
            value=bound(root230,s230,rel,meta,verified['230_'+cohort]);h=file_hash(root230/rel)
        prior.assert_chain(value,raw);values.append(value['boxes']);hashes[e['sequence']+'/'+a]=h
    boxes=np.stack(values,axis=1);iou=np.column_stack([tracking_iou(v,gt[1:]) for v in values])
    hashes[e['sequence']+'/iou']=fingerprint(iou.tolist())
    return dict(raw=raw,x=raw['x'],boxes=boxes,gt=gt,iou=iou,hashes=hashes)


def read_probe(config,sources,f,s,cohort,verified):
    ss=sources['231_'+cohort];root=Path(config['root231_'+cohort]);rel=f'probes/f{f}__s{s}.npz'
    receipt=old.read_sealed(root/rel.replace('.npz','.receipt.json'));meta=receipt['metadata']
    if meta['plan_fingerprint']!=ss[1]['fingerprint']:raise ValueError('Probe provenance mismatch')
    if cohort=='dev':
        fold=next(v for v in ss[1]['folds'] if v['fold']==f)
        if meta['fold']!=f or meta['seed']!=s or meta['fit']!=fold['fit'] or meta['held']!=fold['held'] or meta['ridge']!=prior.c.RIDGE:raise ValueError('Changed probe fit scope')
    else:
        parent=Path(config['root231_dev'])/rel
        expected=dict(plan_fingerprint=ss[1]['fingerprint'],source_decision=sources['231_dev'][0]['fingerprint'],source_file_sha256=file_hash(parent),fold=f,seed=s)
        if meta!=expected:raise ValueError('Changed target probe copy provenance')
    return bound(root,ss,rel,meta,verified['231_'+cohort]),meta,file_hash(root/rel)


def check_code(plan):
    for n,h in plan['code_sha256'].items():
        if file_hash(REPO/n)!=h:raise ValueError('Changed cached diagnostic code '+n)
    if file_hash(PROTOCOL)!=plan['protocol_sha256']:raise ValueError('Changed diagnostic protocol')


def analyze_case(root,plan,phase,e,f,s,data,model,edges,probe_sha,config,sources,verified,artifacts):
    identity=dict(phase=phase,sequence=e['sequence'],group=e['group'],model_fold=f,seed=s)
    action,gain=prior.c.predict(model,data['x']);action_exact=True
    if phase!='fit':
        cohort='dev' if phase=='held' else 'uav123';ss=sources['231_'+cohort]
        rel=f'actions/{e["sequence"]}__f{f}__s{s}.npz'
        meta=dict(plan_fingerprint=ss[1]['fingerprint'],sequence=e['sequence'],fold=f,seed=s,probe_sha256=probe_sha,source230=ss[1]['source230'])
        arrays=bound(Path(config['root231_'+cohort]),ss,rel,meta,verified['231_'+cohort])
        np.testing.assert_array_equal(action,arrays['probe']);np.testing.assert_allclose(gain,arrays['predicted_iou_gains'],rtol=0,atol=1e-12)
        np.testing.assert_array_equal(np.argmax(data['iou'],axis=1),arrays['oracle'])
        np.testing.assert_array_equal(np.bincount(arrays['probe'],minlength=3),np.bincount(arrays['shuffled'],minlength=3))
    path=root/'cases'/f'{phase}__{e["sequence"]}__f{f}__s{s}.npz'
    gt_hash=hashlib.sha256(np.asarray(data['gt'],dtype='<f8').tobytes()).hexdigest()
    meta=dict(plan_fingerprint=plan['fingerprint'],**identity,inputs=fingerprint(data['hashes']),probe_sha256=probe_sha,edges=edges.tolist(),gt_sha256=gt_hash)
    def compute():return dict(payload=np.asarray(json.dumps(c.analyze(data['x'],data['boxes'],data['gt'],model,edges,identity),allow_nan=False)))
    value,reused=old.cache(path,meta,compute);out=json.loads(str(value['payload']));old.record(root,path,artifacts)
    if phase!='fit':
        rows=sources['231_dev' if phase=='held' else '231_uav123'][2]['seed_video']
        for a in ('native','half','full','probe','oracle','fit_best'):
            ff,ss=(-1,0) if a=='native' else (f,s)
            row=next(r for r in rows if (r['sequence'],r['arm'],int(r['model_fold']),int(r['seed']))==(e['sequence'],a,ff,ss))
            if abs(out['case'][a+'_auc']-float(row['auc']))>1e-10:raise ValueError('Diagnostic AUC does not reproduce Stage231')
    replay=dict(identity,frames=len(data['x']),probe_actions_exact=action_exact,source231_auc_reproduced=phase!='fit',cache_reused=reused)
    return out,replay


def experiment(root,plan,config,sources,entries):
    n=4*19*2+4*123;progress=OverallProgress('Stage-232 CPU',n+4+1,unit='cases')
    tables={k:[] for k in TABLES};artifacts={};verified={k:{} for k in sources};started=perf_counter()
    dev_plan=sources['231_dev'][1];uav_plan=sources['231_uav123'][1]
    progress.report('Reconstruct frozen development probes from bound fit caches; no image reads or inference')
    for fold in dev_plan['folds']:
        f=fold['fold']
        for s in prior.source.SEEDS:
            model,meta,probe_sha=read_probe(config,sources,f,s,'dev',verified)
            pool={};records={};cases=[]
            for g in fold['fit']:
                e=next(e for e in dev_plan['entries'] if e['group']==g)
                data=case_data(config,sources,'fit',e,f,s,entries,verified);pool[g]=dict(x=data['x'],iou=data['iou']);records.update(data['hashes']);cases.append((e,data))
            if meta['pool_sha256']!=fingerprint(records):raise ValueError('Reconstructed fit label pool changed')
            rebuilt=prior.c.fit(pool,fold['fit'],fold['held']);max_error=0.
            if set(model)!=set(rebuilt):raise ValueError('Changed probe fields')
            for k in rebuilt:
                if np.asarray(rebuilt[k]).dtype.kind in 'fc':
                    np.testing.assert_allclose(model[k],rebuilt[k],rtol=0,atol=1e-12);max_error=max(max_error,float(np.abs(model[k]-rebuilt[k]).max()))
                else:np.testing.assert_array_equal(model[k],rebuilt[k])
            target,_,target_sha=read_probe(config,sources,f,s,'uav123',verified)
            for k in model:np.testing.assert_array_equal(target[k],model[k])
            edges=c.fit_edges(model,pool,fold['fit'])
            tables['probe_reconstruction'].append(dict(model_fold=f,seed=s,fit_groups='|'.join(fold['fit']),held_groups='|'.join(fold['held']),
                fit_frames=int(model['fit_frames']),closed_form_max_abs_error=max_error,target_parameters_exact=True,probe_sha256=probe_sha,target_probe_sha256=target_sha,
                half_edges='|'.join(map(str,edges[0])),full_edges='|'.join(map(str,edges[1]))))
            progress.advance()
            for g in fold['held']:
                e=next(e for e in dev_plan['entries'] if e['group']==g);cases.append((e,None))
            work=[('fit',e,data) for e,data in cases[:19]]+[('held',e,data) for e,data in cases[19:]]
            work += [('uav123',e,None) for e in uav_plan['entries']]
            for phase,e,data in work:
                if data is None:data=case_data(config,sources,phase,e,f,s,entries,verified)
                out,replay=analyze_case(root,plan,phase,e,f,s,data,model if phase!='uav123' else target,edges,
                    probe_sha if phase!='uav123' else target_sha,config,sources,verified,artifacts)
                tables['source_replay'].append(replay);tables['case_metrics'].append(out['case'])
                for key,name in (('gain','gain_errors'),('oracle','oracle_decomposition'),('feature','feature_shift'),('calibration','calibration')):tables[name].extend(out[key])
                progress.advance()
    tables['gain_error_source'],tables['gain_error_summary']=c.aggregate(tables['gain_errors'],('target',),c.ERROR_KEYS)
    tables['oracle_source'],tables['oracle_summary']=c.aggregate(tables['oracle_decomposition'],('partition','stratum'),c.ORACLE_KEYS)
    _,tables['feature_summary']=c.aggregate(tables['feature_shift'],('feature',),c.FEATURE_KEYS)
    _,tables['calibration_summary']=c.aggregate(tables['calibration'],('target','bin'),c.CALIB_KEYS)
    for r in tables['calibration_summary']:
        frac=r['frame_fraction']
        for a,b in (('conditional_actual_gain','actual_contribution'),('conditional_predicted_gain','predicted_contribution'),('conditional_bias','bias_contribution')):r[a]=r[b]/frac if frac else ''
    pairs=[];grouped=tables['gain_error_source']
    for phase in c.PHASES:
        for target in c.TARGETS:
            rr=[r for r in grouped if r['phase']==phase and r['target']==target]
            pairs.append(dict(contrast='prediction_bias_vs_zero',phase=phase,target=target,metric='bias',primary=(phase,target)==('held','full'),
                exploratory=phase=='uav123',**source.protocol.contrast([r['bias'] for r in rr])))
    for target in c.TARGETS:
        by={(r['phase'],r['group']):r for r in grouped if r['target']==target}
        groups=sorted({r['group'] for r in grouped if r['phase']=='fit'})
        for metric in ('actual_gain','predicted_gain','bias'):
            pairs.append(dict(contrast='held_minus_fit',phase='dev_paired_source_different_adapter_fold',target=target,metric=metric,primary=False,exploratory=False,
                **source.protocol.contrast([by['held',g][metric]-by['fit',g][metric] for g in groups])))
    tables['paired']=pairs
    receipt=root/'source_receipt.json';publish_identical(receipt,old.sealed(dict(plan_fingerprint=plan['fingerprint'],files=verified)));artifacts[receipt.name]=file_hash(receipt)
    tables['execution'].append(dict(analysis_cases=n,closed_form_reconstructions=4,new_predictors=0,new_adapter_updates=0,new_trajectories=0,new_image_reads=0,
        cpu_only=True,offline=True,wall_seconds=perf_counter()-started))
    hashes={}
    for name,rows in tables.items():
        path=root/f'stage232_{name}.csv';write_csv(path,rows);hashes[path.name]=file_hash(path)
    primary=next(r for r in pairs if r['primary'])
    publish_identical(root/'stage232_decision.json',old.sealed(dict(schema=SCHEMA,status='REVIEW_CACHED_GAIN_DIAGNOSTIC',plan_fingerprint=plan['fingerprint'],
        cases=n,primary=primary,held_full_optimism_nominal_ci=primary['ci_low']>0,probe_reconstruction_passed=True,target_parameters_exact=True,
        table_sha256=hashes,artifact_sha256=artifacts,interpretation='Diagnostic only. No new gate/threshold/strength selection. No causal attribution from fit/held differences.')))
    if progress.done!=progress.total-1:raise ValueError('Incomplete cached diagnostic progress')
    progress.advance();verify(root);progress.report('Complete CPU audit; interpret before changing the method')


def verify(root):
    root=Path(root).resolve();p=old.read_sealed(root/'manifest.json');d=old.read_sealed(root/'stage232_decision.json');check_code(p)
    if d['schema']!=SCHEMA or d['status']!='REVIEW_CACHED_GAIN_DIAGNOSTIC' or d['plan_fingerprint']!=p['fingerprint'] or d['cases']!=644 or not d['target_parameters_exact']:raise ValueError('Incomplete Stage232')
    if set(d['table_sha256'])!={f'stage232_{n}.csv' for n in TABLES}:raise ValueError('Incomplete diagnostic tables')
    for n,h in (d['table_sha256']|d['artifact_sha256']).items():
        path=(root/n).resolve()
        if not path.is_relative_to(root) or file_hash(path)!=h:raise ValueError('Changed diagnostic artifact '+n)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for stage in (230,231):
        for cohort in ('dev','uav123'):parser.add_argument(f'--stage{stage}-{cohort}-root',type=Path)
    parser.add_argument('--uav123-root',type=Path)
    for k in (76,89,93,121,170,188,191):parser.add_argument(f'--stage{k}-root',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True);parser.add_argument('--check-results',action='store_true')
    args=parser.parse_args();root=args.output_dir.resolve()
    if args.check_results:verify(root);return
    config={};sources={}
    for stage in (230,231):
        for cohort in ('dev','uav123'):
            path=getattr(args,f'stage{stage}_{cohort}_root')
            if path is None:parser.error('Need both physical Stage230 and Stage231 cohort trees')
            config[f'root{stage}_{cohort}']=str(path.resolve())
            source_path=prior.BUNDLES[cohort] if stage==230 else BUNDLES[cohort]
            sha=prior.SHAS[cohort] if stage==230 else SHAS[cohort]
            ss=bundle(source_path,f'stage{stage}',sha);physical(path,ss,f'stage{stage}')
            (prior.prior if stage==230 else prior).check_code(ss[1]);sources[f'{stage}_{cohort}']=ss
    if sources['231_uav123'][1]['probe_source']!=sources['231_dev'][0]['fingerprint']:raise ValueError('Wrong target probe parent')
    for cohort in ('dev','uav123'):
        if sources['231_'+cohort][1]['source230']!=sources['230_'+cohort][0]['fingerprint']:raise ValueError('Wrong strength source binding')
    pdev=sources['231_dev'][1];config['source_paths']=dict(pdev['source_paths'])
    for k in (76,89,93,121,170,188,191):
        if getattr(args,f'stage{k}_root') is not None:config['source_paths'][str(k)]=str(getattr(args,f'stage{k}_root').resolve())
    config['uav123_root']=str((args.uav123_root or Path(sources['231_uav123'][1]['dataset'])).resolve())
    source.protocol.safe_output(root,[*map(Path,[config[k] for k in config if k.startswith('root')]),*map(Path,config['source_paths'].values()),Path(config['uav123_root'])])
    with writer_lock(root):
        if (root/'stage232_decision.json').exists():verify(root);return
        if not (root/'manifest.json').exists() and any(p.name!='collect.lock' for p in root.iterdir()):raise ValueError('Use independent CPU diagnostic output')
        code=dict(sources['231_uav123'][1]['code_sha256'])
        for n in ('tools/stage232_gain_common.py','tools/stage232_gain_diagnostic.py','tools/run_stage232_gain_diagnostic.sh'):code[n]=file_hash(REPO/n)
        plan=old.sealed(dict(schema=SCHEMA,sources={k:ss[0]['fingerprint'] for k,ss in sources.items()},config=config,code_sha256=code,
            protocol_sha256=file_hash(PROTOCOL),cpu_runtime=dict(python=sys.version,numpy=str(np.__version__)),
            design=dict(primary='held_full_prediction_bias',calibration_quantiles=[.25,.5,.75],z_tail=3,closed_form_tolerance=1e-12,new_training=0)))
        publish_identical(root/'manifest.json',plan)
        dev,_=prior.deploy.runtime.load_entries(dict(source_paths=config['source_paths']),pdev)
        entries={'dev':{e['sequence']:(dev[e['sequence']][0],dev[e['sequence']][1]) for e in pdev['entries']},'uav123':{}}
        for e in sources['231_uav123'][1]['entries']:
            files,gt,_=prior.prior.transfer.load_entry(Path(config['uav123_root']),e);entries['uav123'][e['sequence']]=(files,gt)
        experiment(root,plan,config,sources,entries)


if __name__=='__main__':main()
