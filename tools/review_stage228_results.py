"""Review exported deployment measurements and recompute source-level statistics."""
import argparse
import csv
import io
import json
from pathlib import Path
import re
import sys
import numpy as np
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO/'tools'), str(REPO/'tracking')]
import stage228_deployment_cost as run
from review_stage224_results import scalar, compare, digest


def review(path):
    raw = Path(path).read_bytes()
    bits = re.split(rb'\r?\n===== ([^\r\n]+) =====\r?\n', raw)
    parts = {bits[i].decode(): bits[i+1] for i in range(1, len(bits), 2)}
    assert len(parts) == 11 and not bits[0].strip()
    d, p = [json.loads(parts[n]) for n in ('stage228_decision.json', 'manifest.json')]
    for value in (d, p):
        assert run.old.sealed({k: v for k, v in value.items() if k != 'fingerprint'}) == value
    assert d['schema'] == p['schema'] == run.SCHEMA
    assert d['status'] == 'REVIEW_FROZEN_DEPLOYMENT_COST' and d['plan_fingerprint'] == p['fingerprint']
    assert (d['source_groups'], d['full_trajectories'], d['timing_segments'], d['new_training_updates'], d['confirmation_groups_opened']) == (38, 190, 950, 0, 0)
    tables = {}
    for name, sha in d['table_sha256'].items():
        assert digest(parts[name]) == sha, name
        tables[name.removeprefix('stage228_').removesuffix('.csv')] = [{k: scalar(v) for k, v in r.items()} for r in csv.DictReader(io.StringIO(parts[name].decode()))]
    assert set(tables) == set(run.TABLES)
    code = dict(exact=[], lf_only=[], different=[])
    for name, sha in p['code_sha256'].items():
        b = (REPO/name).read_bytes()
        cat = 'exact' if digest(b) == sha else ('lf_only' if digest(b.replace(b'\r\n', b'\n')) == sha else 'different')
        code[cat].append(name)
    assert not code['different'], code['different']
    assert run.file_hash(run.PROTOCOL) == p['protocol_sha256'] and p['design'] == run.DESIGN
    sd, sp, st = run.frozen.source226(run.frozen.DEFAULT226)
    assert p['source226'] == sd['fingerprint'] and p['source226_bundle_sha256'] == run.frozen.SHA226
    assert p['entries'] == sp['entries'] and p['folds'] == sp['folds']
    binding = p['runtime_binding']
    assert run.source.previous.hardware.bind_runtime(binding['source_runtime'], p['runtime'], binding['bound_runtime']) == binding
    assert binding['source_runtime'] == sp['runtime']
    specs = {e['group']: e for e in p['entries']}
    scopes = tables['model_scope']
    assert len(scopes) == 8 and len({(r['model_fold'], r['seed'], r['position']) for r in scopes}) == 8
    for r in scopes:
        sr = next(v for v in st['scope'] if (int(v['fold']), int(v['seed']), v['position']) == (r['model_fold'], r['seed'], r['position']))
        assert r['state_sha256'] == sr['state_sha256'] and r['new_training_updates'] == 0
        assert r['training_fit_groups'] == sr['fit_groups'] and r['training_held_groups'] == sr['held_groups']
        rel = f'{r["position"]}/training/f{r["model_fold"]}__s{r["seed"]}__matched_spatial.pt'
        assert r['source_file_sha256'] == sd['artifact_sha256'][rel]
    expected, orders = set(), {}
    for g, e in specs.items():
        f = next(f['fold'] for f in p['folds'] if g in f['held'])
        work = [('native', 0)] + [(pos, s) for pos in ('pre', 'post') for s in run.source.SEEDS]
        for pos, s in work: expected.add((g, f, pos, s))
        for rep in range(5):
            for order, (pos, s) in enumerate(work[rep:]+work[:rep]): orders[g, pos, s, rep] = order
    correct = tables['correctness']
    assert len(correct) == 190 and {(r['group'], r['fold'], r['position'], r['seed']) for r in correct} == expected
    for r in correct:
        e = specs[r['group']]; rel = f'evaluation/{r["sequence"]}__s{r["seed"]}__{r["position"]}.npz'
        assert r['sequence'] == e['sequence'] and r['frames'] == e['tracked_frames'] and r['exact']
        assert r['source_trajectory_sha256'] == sd['artifact_sha256'][rel]
        assert re.fullmatch('[0-9a-f]{64}', r['deployment_boxes_sha256'])
    probes = tables['call_probe']
    assert len(probes) == 10
    expected_probes = {(next(e['sequence'] for e in p['entries'] if e['group'] in f['held']), pos, s) for f in p['folds'] for pos, s in [('native', 0)]+[(a, s) for a in ('pre', 'post') for s in run.source.SEEDS]}
    assert {(r['sequence'], r['position'], r['seed']) for r in probes} == expected_probes
    for r in probes:
        assert r['block_calls'] == (8 if r['position'] == 'pre' else 7) and r['head_calls'] == (1 if r['position'] == 'native' else 2)
        assert r['selector_calls'] == 1 and r['timing_excluded'] and r['layer'] in range(7, 13)
    rows = tables['latency']
    assert len(rows) == 950 and {(r['group'], r['fold'], r['position'], r['seed'], r['repeat']) for r in rows} == {(*e, rep) for e in expected for rep in range(5)}
    for r in rows:
        e = specs[r['group']]; n = min(200, e['tracked_frames']); warm = min(20, n-1)
        assert r['sequence'] == e['sequence'] and r['warmup_frames'] == warm and r['measured_frames'] == n-warm
        assert r['order'] == orders[r['group'], r['position'], r['seed'], r['repeat']]
        assert r['isolated'] and r['output_exact'] and not r['includes_audit_hooks'] and not r['integrity_check_timed']
        assert r['io_cache_policy'] == 'warm_OS_cache_not_cold_disk'
        assert all(np.isfinite(r[k]) and r[k] > 0 for k in run.TIMES)
        for metric in ('median', 'p95', 'mean'): assert r['io_pipeline_'+metric+'_ms'] >= r['pipeline_'+metric+'_ms']
        assert 0 < r['baseline_allocated_bytes'] <= r['peak_allocated_bytes'] <= r['peak_reserved_bytes']
    cells, summary, paired = run.summarize(rows, list(specs))
    errors = {name: compare(computed, tables[name], keys) for name, computed, keys in (
        ('source_latency', cells, ('group', 'position')), ('summary', summary, ('position',)), ('paired', paired, ('contrast', 'metric')))}
    primary = next(r for r in paired if r['primary']); compare([primary], [d['primary']], ('contrast', 'metric'))
    assert d['all_outputs_exact'] and d['post_faster_than_pre_nominal_ci'] == (primary['ci_high'] < 1)
    for r in tables['resources']:
        rr = [v for v in rows if v['position'] == r['position']]
        extra = 0 if r['position'] == 'native' else 147456
        assert r['native_parameters'] == 8324179 and r['adapter_parameters'] == extra and r['deployed_parameters'] == 8324179+extra
        assert r['resident_adapters'] == (0 if extra == 0 else 1) and r['batch_size'] == 1 and r['precision'] == 'float32' and r['gpu_memory_measured']
        for k in ('allocated', 'reserved'): assert r[f'peak_{k}_bytes_max'] == max(v[f'peak_{k}_bytes'] for v in rr)
    execution = tables['execution']; assert len(execution) == 1
    ex = execution[0]
    assert (ex['source_groups'], ex['full_trajectories'], ex['timing_segments'], ex['new_training_updates'], ex['confirmation_groups_opened'], ex['workers']) == (38, 190, 950, 0, 0, 1)
    assert ex['isolated'] and ex['offline'] and ex['timing_sessions'] == len({r['session_id'] for r in rows}) == 1 and ex['resumed_segments'] == 0
    per_seed = {str(s): float(np.mean([np.mean([r['pipeline_median_ms'] for r in rows if r['group']==g and r['position']=='post' and r['seed']==s])/np.mean([r['pipeline_median_ms'] for r in rows if r['group']==g and r['position']=='pre' and r['seed']==s]) for g in specs])) for s in run.source.SEEDS}
    return dict(date='2026-11-30', schema='stage228_review_v1', bundle_sha256=digest(raw), bundle_bytes=len(raw), plan=p['fingerprint'], decision=d['fingerprint'],
        row_counts={k: len(v) for k,v in tables.items()}, table_hashes_verified=9, code=code, protocol_and_design_verified=True,
        frozen_source_scope_verified=True, exact_oof_grid_verified=True, rotation_and_warmup_verified=True,
        derived_max_abs_errors=errors, primary=primary, summary=summary, paired=paired, resources=tables['resources'], execution=execution,
        per_seed_post_pre_pipeline_ratio=per_seed, measured_frames=sum(r['measured_frames'] for r in rows), referenced_internal_files=len(d['artifact_sha256']),
        limitations=['Only TXT supplied; actual PT/NPZ/frame arrays and receipts not independently replayed. Per-segment median/P95 and memory counters are server reports; source aggregation and binding were recomputed.',
            'Timing is L20/batch1/float32 on fixed development prefixes with warm OS cache; isolation and execution chronology not independently observed.',
            'P95 is mean of segment P95s; allocated/reserved are PyTorch allocator metrics, not whole-process/device memory. No new AUC or claim of native acceleration/compression.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); report = review(args.bundle)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('bundle_sha256', 'row_counts', 'derived_max_abs_errors', 'primary', 'per_seed_post_pre_pipeline_ratio', 'measured_frames', 'referenced_internal_files')}, indent=2))


if __name__ == '__main__': main()
