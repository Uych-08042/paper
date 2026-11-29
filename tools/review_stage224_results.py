"""Recompute exported Stage-224 evidence without GPU tensors or model execution."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO/'tools'), str(REPO/'tracking')]
import stage224_crop_common as common
from stage4_common import fingerprint


def digest(data):
    return hashlib.sha256(data).hexdigest()


def scalar(value):
    if value == '':
        return None
    if value in ('True', 'False'):
        return value == 'True'
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def compare(actual, expected, keys):
    left = {tuple(r[k] for k in keys):r for r in actual}
    right = {tuple(r[k] for k in keys):r for r in expected}
    assert len(left) == len(actual) and len(right) == len(expected), 'Duplicate result keys'
    assert left.keys() == right.keys(), 'Result keys differ'
    maximum = 0.
    for key,a in left.items():
        b = right[key]
        assert a.keys() == b.keys(), (key,a.keys(),b.keys())
        for k,v in a.items():
            if isinstance(v,(int,float)) and not isinstance(v,bool):
                error = abs(v-b[k]); maximum = max(maximum,error)
                assert error <= 1e-12, (key,k,v,b[k])
            else:
                assert v == b[k], (key,k,v,b[k])
    return maximum


def review(path):
    raw = path.read_bytes()
    bits = re.split(rb'\r?\n===== ([^\r\n]+) =====\r?\n',raw)
    parts = {bits[i].decode():bits[i+1] for i in range(1,len(bits),2)}
    assert len(parts) == 16 and not bits[0].strip()
    decision,plan = [json.loads(parts[n]) for n in ('stage224_decision.json','manifest.json')]
    for value in (decision,plan):
        assert value['fingerprint'] == fingerprint({k:v for k,v in value.items() if k!='fingerprint'})
    assert decision['plan_fingerprint'] == plan['fingerprint']
    assert decision['status'] == 'REVIEW_CROP_STABILITY_VISIBLE_ANCHOR'
    tables = {}
    for name,sha in decision['table_sha256'].items():
        assert digest(parts[name]) == sha,name
        tables[name.removeprefix('stage224_').removesuffix('.csv')] = [
            {k:scalar(v) for k,v in r.items()} for r in csv.DictReader(io.StringIO(parts[name].decode()))]
    assert set(tables) == set(common.TABLES)
    code = defaultdict(list)
    for name,sha in plan['code_sha256'].items():
        data = (REPO/name).read_bytes()
        category = 'exact' if digest(data)==sha else ('lf_only' if digest(data.replace(b'\r\n',b'\n'))==sha else 'different')
        code[category].append(name)
    assert not code['different'],code['different']
    protocols = {}
    for field,name in (('protocol_sha256','STAGE224_CROP_STABILITY_TRUNCATION.md'),
                       ('repair_protocol_sha256','STAGE224_ZERO_IDENTITY_FIX.md'),
                       ('probe_protocol_sha256','STAGE224_SUPPORT_PROBE_FIX.md')):
        protocols[name] = digest((REPO/'docs/experiments/06_sgla_uav_tracking'/name).read_bytes()) == plan[field]
    assert all(protocols.values())
    source = REPO/'docs/experiments/06_sgla_uav_tracking/results/stage208_results_20261126T095430Z_1911332.txt'
    sourcebits = re.split(rb'\r?\n===== ([^\r\n]+) =====\r?\n',source.read_bytes())
    sourceparts = {sourcebits[i].decode():sourcebits[i+1] for i in range(1,len(sourcebits),2)}
    assert digest(source.read_bytes()) == '1b5e2589d0e554792a07ab29d5f160087aa95d3c1c0c7aaa9a8c1430196c10bd'
    p208 = json.loads(sourceparts['manifest.json'])
    assert all(plan[k]==p208[k] for k in ('entries','folds'))
    assert digest((REPO/'docs/experiments/06_sgla_uav_tracking/results/stage223_results_20261128T171446Z_524144.txt').read_bytes()) == plan['source223_packet_sha256']
    assert plan['runtime_binding']['bound_runtime'] == plan['runtime']
    assert all(r['field']=='runtime.gpu_uuid' for r in plan['runtime_binding']['declared_differences'])
    specs = {e['group']:e for e in plan['entries']}
    folds = {f['fold']:f for f in plan['folds']}
    assert len(specs)==38 and decision['training_runs']==20 and decision['training_updates']==5120
    assert decision['full_trajectories']==418 and decision['confirmation_groups_opened']==0
    sampling = {(r['group'],r['frame'],r['view']):r for r in tables['sampling']}
    assert len(sampling)==len(tables['sampling'])==7296
    for g,spec in specs.items():
        assert {f for gg,f,v in sampling if gg==g} == set(spec['sample_frames'])
        assert all((g,f,v) in sampling for f in spec['sample_frames'] for v in common.VIEWS)
    grouped = defaultdict(list); cell_keys = set(); native_ious = {}
    for r in tables['cells']:
        key = tuple(r[k] for k in ('fold','seed','arm','group','frame','view'))
        assert key not in cell_keys; cell_keys.add(key)
        expected_split = 'fit' if r['group'] in folds[r['fold']]['fit'] else 'held'
        assert r['split']==expected_split and r['seed'] in common.SEEDS and r['arm'] in common.ARMS
        sample = sampling[r['group'],r['frame'],r['view']]
        assert r['stratum']==sample['stratum'] and r['native_iou']==sample['native_iou']
        assert 0<=r['output_iou']<=1 and 0<=r['native_iou']<=1 and 0<=r['selected_cell']<256
        grouped[tuple(r[k] for k in ('fold','seed','arm','group','split','view'))].append(r)
        native_ious[r['group'],r['frame'],r['view']] = r['native_iou']
    assert len(cell_keys)==145920
    metrics = []
    for key,rr in sorted(grouped.items()):
        assert len(rr)==48
        for stratum in ('all','full','partial','absent'):
            sub = rr if stratum=='all' else [r for r in rr if r['stratum']==stratum]
            metrics.append(dict(zip(('fold','seed','arm','group','split','view'),key),stratum=stratum,
                samples=len(sub),supported=bool(sub),
                output_iou=float(np.mean([r['output_iou'] for r in sub])) if sub else None,
                good_fraction=float(np.mean([r['output_iou']>=.5 for r in sub])) if sub else None,
                severe_fraction=float(np.mean([r['output_iou']<.2 for r in sub])) if sub else None,
                native_good_to_severe=float(np.mean([r['native_iou']>=.5 and r['output_iou']<.2 for r in sub])) if sub else None))
    errors = {'group_metrics':compare(metrics,tables['group_metrics'],('fold','seed','arm','group','split','view','stratum'))}
    read_s,read_p = common.summarize(metrics,strata=('all','full','partial','absent'),
        metrics=('output_iou','good_fraction','severe_fraction','native_good_to_severe'))
    errors['readout_summary'] = compare(read_s,tables['readout_summary'],('split','view','stratum','arm'))
    errors['readout_paired'] = compare(read_p,tables['readout_paired'],('split','view','stratum','contrast','metric'))
    rows = tables['seed_video']; trajectory_keys = {(r['group'],r['arm'],r['seed']) for r in rows}
    assert len(trajectory_keys)==len(rows)==418
    for r in rows:
        assert r['sequence']==specs[r['group']]['sequence'] and r['group'] in folds[r['fold']]['held']
        assert r['seed'] in ((0,) if r['arm']=='native' else common.SEEDS)
    source_rows = [{k:scalar(v) for k,v in r.items()} for r in csv.DictReader(
        io.StringIO(sourceparts['stage208_seed_video_summary.csv'].decode())) if r['arm']=='native']
    native_rows = [r for r in rows if r['arm']=='native']
    native_fields = [k for k in native_rows[0] if k!='median_pipeline_ms']
    errors['native_trajectory_summary_vs208'] = compare(
        [{k:r[k] for k in native_fields} for r in native_rows],
        [{k:r[k] for k in native_fields} for r in source_rows],('group','arm','seed'))
    policies,pairs = common.summarize(rows,metrics=('auc','low_iou_fraction','longest_failure_fraction',
        'missed_native_recoveries','native_good_frame_loss'))
    errors['policy_summary'] = compare(policies,tables['policy_summary'],('split','view','stratum','arm'))
    errors['paired'] = compare(pairs,tables['paired'],('split','view','stratum','contrast','metric'))
    compare([r for r in pairs if r['primary']],decision['primary'],('contrast','metric'))
    scopes = {(r['fold'],r['seed'],r['arm']):r for r in tables['scope']}
    history = defaultdict(list)
    for r in tables['training']:
        history[r['fold'],r['seed'],r['arm']].append(r)
    assert len(scopes)==len(history)==20 and len(tables['training'])==5120
    for key,scope in scopes.items():
        rr = history[key]
        assert [r['step'] for r in rr]==list(range(1,257))
        assert scope['updates']==256 and scope['examples']==1024 and scope['frozen_native_unchanged']
        for r in rr:
            assert r['group'] in folds[r['fold']]['fit'] and 0<=r['sample']<48
            assert r['head_examples']==4 and r['prefix_examples']==0
            assert abs(r['loss']-(r['task']+(r['consistency'] if r['arm'] in ('stability','joint') else 0)))<2e-6
        assert scope['sensitivity_gradient_probe_max']==max(r['sensitivity_gradient_probe'] for r in rr)
        assert scope['consistency_probe_calls']==sum(r['probe_executed'] for r in rr)
        assert scope['drawn_eligible_steps']==sum(r['pair_count'] for r in rr)
        assert scope['sensitivity_gradient_probe_max']>0 if key[2] in ('stability','joint') else scope['sensitivity_gradient_probe_max']==0
        for r in rr:
            frame = specs[r['group']]['sample_frames'][r['sample']]
            assert r['pair_count'] == int(sampling[r['group'],frame,'native']['pair_valid'])
    for f in folds:
        for seed in common.SEEDS:
            ss = [scopes[f,seed,a] for a in common.ARMS]
            for field in ('initial_sha256','draws_sha256','updates','examples','trainable_parameters'):
                assert len({r[field] for r in ss})==1
            assert len({r['state_sha256'] for r in ss})==5
            assert len({tuple((r['group'],r['sample']) for r in history[f,seed,a]) for a in common.ARMS})==1
    assert len(tables['parallel_smoke'])==22 and all(r['exact'] and r['frames']==4 for r in tables['parallel_smoke'])
    assert len(tables['source_replay'])==38 and all(r['samples']==48 for r in tables['source_replay'])
    assert all(r['raw_box_max_error']<=.001 and r['zero_head_box_max_error']<=.001 and r['raw_factor_max_error']==0 and r['layer_differences']==0 for r in tables['source_replay'])
    seed_summary = {a:{str(s):float(np.mean([r['auc'] for r in rows if r['arm']==a and (a=='native' or r['seed']==s)]))
        for s in common.SEEDS} for a in ('native',*common.ARMS)}
    auc = {(a,g):float(np.mean([r['auc'] for r in rows if r['arm']==a and r['group']==g])) for a in ('native',*common.ARMS) for g in specs}
    contributions = sorted([dict(group=g,joint_minus_baseline=auc['joint',g]-auc['baseline',g],joint_minus_native=auc['joint',g]-auc['native',g]) for g in specs],key=lambda r:r['joint_minus_baseline'])
    protection = {a:dict(introduced_failure_sources=sorted({r['group'] for r in rows if r['arm']==a and r['introduced_failure']}),
        missed_native_recoveries_seed_records=sum(r['missed_native_recoveries'] for r in rows if r['arm']==a),
        missed_recovery_sources=sorted({r['group'] for r in rows if r['arm']==a and r['missed_native_recoveries']>0})) for a in common.ARMS}
    fit_pools = {}
    for a in common.ARMS:
        fit_pools[a] = {phase:{m:float(np.mean([r[m] for r in tables['fit_pool'] if r['arm']==a and r['phase']==phase]))
            for m in ('task','consistency','regression','focal','zero_heatmaps')} for phase in ('before','after')}
    strata = {v:dict(Counter(r['stratum'] for r in tables['sampling'] if r['view']==v)) for v in common.VIEWS}
    native_fixed = {v:float(np.mean([r['native_iou'] for r in tables['sampling'] if r['view']==v])) for v in common.VIEWS}
    clipping = {a:sum(r['gradient_norm']>1 for r in tables['training'] if r['arm']==a) for a in common.ARMS}
    severe_losses = [r for r in tables['cells'] if r['split']=='held' and r['view']=='native' and r['arm']=='joint' and r['native_iou']>=.5 and r['output_iou']<.2]
    probe_stats = {a:dict(minimum=min(scopes[f,s,a]['sensitivity_gradient_probe_max'] for f in folds for s in common.SEEDS),
        maximum=max(scopes[f,s,a]['sensitivity_gradient_probe_max'] for f in folds for s in common.SEEDS)) for a in ('stability','joint')}
    return dict(schema='stage224_review_v1',date='2026-11-29',bundle_sha256=digest(raw),bundle_bytes=len(raw),
        plan_fingerprint=plan['fingerprint'],decision_fingerprint=decision['fingerprint'],
        row_counts={n:len(rr) for n,rr in tables.items()},table_hashes_verified=14,json_fingerprints_verified=True,
        code=dict(code),protocol_hashes_verified=protocols,source208_roster_folds_verified=True,source223_hash_verified=True,
        derived_max_abs_errors=errors,seed_auc=seed_summary,auc_contributions=contributions,protection=protection,
        fit_pools=fit_pools,sampling_strata=strata,eligible_base_pairs=sum(r['pair_valid'] for r in tables['sampling'] if r['view']=='native'),
        native_fixed_iou=native_fixed,gradient_clip_steps=clipping,
        probe_gradient_maxima=probe_stats,referenced_artifacts_not_locally_available=len(decision['artifact_sha256']),
        readout_summary=read_s,held_all_readout_iou_paired=[r for r in read_p if r['split']=='held' and r['stratum']=='all' and r['metric']=='output_iou'],
        held_native_joint_good_to_severe=severe_losses,execution=tables['execution'][0],
        primary=decision['primary'][0],policy_summary=policies,auc_paired=[r for r in pairs if r['metric']=='auc'],
        limitations=['Raw PT/NPZ/receipt files are hash references only; no independent tensor/GPU replay or trajectory-frame recomputation.',
                     'Bootstrap intervals are nominal development-source intervals; many supporting contrasts and reused development sources are not independent confirmation.',
                     'Fixed crops are GT-conditioned offline probes; their IoU is not online trajectory AUC.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle',type=Path); parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args(); report = review(args.bundle)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('row_counts','derived_max_abs_errors','seed_auc','fit_pools','sampling_strata','gradient_clip_steps','held_native_joint_good_to_severe')},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
