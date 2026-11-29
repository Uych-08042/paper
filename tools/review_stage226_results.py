"""Recompute Stage-226 exported statistics, source controls and event retention."""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
import re
import sys
import numpy as np
REPO=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(REPO/'tools'),str(REPO/'tracking')]
import stage226_adapter_placement as run
from review_stage224_results import scalar,compare,digest


def review(path):
    raw=path.read_bytes();bits=re.split(rb'\r?\n===== ([^\r\n]+) =====\r?\n',raw)
    parts={bits[i].decode():bits[i+1] for i in range(1,len(bits),2)}
    assert len(parts)==17 and not bits[0].strip()
    d,p=[json.loads(parts[n]) for n in ('stage226_decision.json','manifest.json')]
    for v in (d,p):assert run.old.sealed({k:w for k,w in v.items() if k!='fingerprint'})==v
    assert d['schema']==p['schema']==run.SCHEMA and d['status']=='REVIEW_ADAPTER_PLACEMENT' and d['plan_fingerprint']==p['fingerprint']
    assert (d['source_groups'],d['training_runs'],d['training_updates'],d['full_trajectories'],d['confirmation_groups_opened'])==(38,8,2048,190,0)
    tables={}
    for n,h in d['table_sha256'].items():
        assert digest(parts[n])==h,n
        tables[n.removeprefix('stage226_').removesuffix('.csv')]=[{k:scalar(v) for k,v in r.items()} for r in csv.DictReader(io.StringIO(parts[n].decode()))]
    assert set(tables)==set(run.TABLES)
    code=dict(exact=[],lf_only=[],different=[])
    for n,h in p['code_sha256'].items():
        b=(REPO/n).read_bytes();category='exact' if digest(b)==h else ('lf_only' if digest(b.replace(b'\r\n',b'\n'))==h else 'different');code[category].append(n)
    assert not code['different'],code['different']
    assert run.file_hash(run.PROTOCOL)==p['protocol_sha256']
    binding=p['runtime_binding'];assert run.previous.hardware.bind_runtime(binding['source_runtime'],p['runtime'],binding['bound_runtime'])==binding
    d225,p225=run.source225(run.DEFAULT225)
    assert p['source225']==d225['fingerprint'] and p['source225_bundle_sha256']==run.SHA225
    assert all(p[k]==p225[k] for k in ('entries','folds')) and binding['source_runtime']==p225['runtime']
    _,p208,t208=run.previous.c.source208.source208(run.previous.DEFAULT208)
    d207,p207,t207=run.previous.c.source207.source207(run.previous.DEFAULT207)
    assert p['source194']==p207['source_stage194'] and p207['same_source_runtime']
    folds={f['fold']:f for f in p['folds']};specs={e['group']:e for e in p['entries']}
    scopes={(r['fold'],r['seed'],r['position']):r for r in tables['scope']};assert len(scopes)==len(tables['scope'])==8
    supports={(r['fold'],r['seed'],r['group']):r for r in tables['source_support']};assert len(supports)==76
    for (f,s,g),r in supports.items():
        assert g in folds[f]['fit']
        frames=[int(v['frame']) for v in t207['sampling'] if int(v['fold'])==f and int(v['seed'])==s and v['group']==g and v['paired']=='True']
        assert r['states']==len(frames) and r['frame_sha256']==run.fingerprint(frames)
    for f in folds:
        for s in run.SEEDS:
            a,b=[scopes[f,s,pos] for pos in run.POSITIONS]
            for field in ('initial_sha256','draws_sha256','trainable_parameters','updates','examples'):assert a[field]==b[field]
            sr=next(r for r in t208['scope_summary'] if int(r['fold'])==f and int(r['seed'])==s and r['training_condition']=='native_pair' and r['arm']=='matched_spatial')
            assert a['state_sha256']==sr['state_sha256'] and a['state_sha256']!=b['state_sha256']
            for field in ('initial_sha256','draws_sha256'):assert a[field]==sr[field]
            for pos in run.POSITIONS:
                scope=scopes[f,s,pos];hh=[r for r in tables['training'] if r['fold']==f and r['seed']==s and r['position']==pos]
                assert [r['step'] for r in hh]==list(range(1,257)) and scope['examples']==1024 and scope['trainable_parameters']==147456
                assert scope['frozen_native_unchanged']
                assert all(scope['maximum_'+name+'_gradient']>0 for name in ('query','key','value','output'))
                assert sum(r['candidate_examples'] for r in hh)==1024
    rows=tables['seed_video'];assert len({(r['group'],r['arm'],r['seed']) for r in rows})==len(rows)==190
    for r in rows:
        assert r['sequence']==specs[r['group']]['sequence'] and r['group'] in folds[r['fold']]['held']
        assert r['seed'] in ([0] if r['arm']=='native' else run.SEEDS)
    summaries,pairs=run.summarize(rows)
    errors=dict(policy_summary=compare(summaries,tables['policy_summary'],('arm',)),paired=compare(pairs,tables['paired'],('contrast','metric')))
    compare([r for r in pairs if r['primary']],d['primary'],('contrast','metric'))
    primary=next(r for r in pairs if r['primary']);retention=next(r for r in pairs if r['contrast']=='post_minus_pre' and r['metric']=='auc')
    assert p['design']['noninferiority_margin_auc']==.1
    assert d['post_gain_nominal_ci_positive']==(primary['ci_low']>0)
    assert d['post_vs_pre_noninferior']==(retention['ci_low']>-.1)
    # Source video summaries are embedded in the immutable 225 packet.
    bb=re.split(rb'\r?\n===== ([^\r\n]+) =====\r?\n',run.DEFAULT225.read_bytes());pp={bb[i].decode():bb[i+1] for i in range(1,len(bb),2)}
    src=[{k:scalar(v) for k,v in r.items()} for r in csv.DictReader(io.StringIO(pp['stage225_seed_video_summary.csv'].decode()))]
    for r in rows:
        if r['arm']=='post':continue
        sr=next(v for v in src if v['group']==r['group'] and v['seed']==r['seed'] and v['arm']==('native' if r['arm']=='native' else 'native_pair__nn'))
        for m in run.protocol.METRICS:
            if m!='median_pipeline_ms':assert r[m]==sr[m]
    assert len(tables['identity'])==2 and all(r['zero_pre_exact'] and r['zero_post_exact'] for r in tables['identity'])
    assert len(tables['smoke'])==10 and all(r['exact'] for r in tables['smoke'])
    assert len(tables['source_replay'])==126 and all(r['exact'] for r in tables['source_replay'])
    pools=tables['fit_pool'];assert len(pools)==16
    for f in folds:
        for s in run.SEEDS:
            rr=[r for r in pools if r['fold']==f and r['seed']==s]
            for r in rr:assert r['states']==sum(v['states'] for (ff,ss,g),v in supports.items() if ff==f and ss==s)
            a,b=[next(r for r in rr if r['position']==pos and r['phase']=='before') for pos in run.POSITIONS]
            assert a['source_equal_task']==b['source_equal_task']
    calls=tables['calls'];assert len(calls)==190
    for r in calls:
        n=r['frames'];pos=r['position'];assert r['block_calls']==n*(8 if pos=='pre' else 7)
        assert r['head_calls']==n*(1 if pos=='native' else 2) and r['crop_calls']==r['selector_calls']==n
    events=tables['recovery_events'];assert len({tuple(r[k] for k in ('sequence','position','seed','reference','reference_seed','recovery_frame')) for r in events})==len(events)
    for r in rows:
        ee=[v for v in events if v['sequence']==r['sequence'] and v['position']==r['arm'] and v['seed']==r['seed']]
        denom=2 if r['arm']=='native' else 1
        assert sum(not v['retained'] for v in ee if v['reference']=='native')/denom==r['missed_native_recoveries']
        assert sum(not v['retained'] for v in ee if v['reference']=='pre')/denom==r['missed_pre_recoveries']
    def lost(pos,ref):return {(r['sequence'],r['reference_seed'],r['recovery_frame']) for r in events if r['position']==pos and r['reference']==ref and not r['retained']}
    changes=dict(recovered_native_records=[list(v) for v in sorted(lost('pre','native')-lost('post','native'))],
        newly_lost_native_records=[list(v) for v in sorted(lost('post','native')-lost('pre','native'))],lost_pre_records=[list(v) for v in sorted(lost('post','pre'))])
    latency=tables['latency'];assert len(latency)==30
    for r in latency:assert r['isolated'] and r['includes_audit_hooks'] and not r['includes_image_read'] and r['warmup_frames']==8 and r['measured_frames']==32
    ls=[]
    for pos in run.ARMS:
        seqs=sorted({r['sequence'] for r in latency});means=[float(np.mean([r['median_ms'] for r in latency if r['position']==pos and r['sequence']==seq])) for seq in seqs]
        ls.append(dict(position=pos,sequences=len(seqs),source_equal_median_ms=float(np.mean(means)),isolated=True,includes_audit_hooks=True))
    errors['latency_summary']=compare(ls,tables['latency_summary'],('position',))
    lm={r['position']:r['source_equal_median_ms'] for r in ls}
    seed_auc={a:{str(s):float(np.mean([r['auc'] for r in rows if r['arm']==a and (a=='native' or r['seed']==s)])) for s in run.SEEDS} for a in run.ARMS}
    return dict(date='2026-11-30',schema='stage226_review_v1',bundle_sha256=digest(raw),bundle_bytes=len(raw),plan=p['fingerprint'],decision=d['fingerprint'],
        table_hashes_verified=15,json_fingerprints_verified=True,protocol_hash_verified=True,code=code,sources_and_training_scope_verified=True,
        row_counts={n:len(v) for n,v in tables.items()},derived_max_abs_errors=errors,historical_video_summaries_exact=114,primary=primary,
        auc_paired=[r for r in pairs if r['metric']=='auc'],policy_summary=summaries,seed_auc=seed_auc,recovery_changes=changes,
        lost_events=[r for r in events if not r['retained']],latency_summary=ls,latency_pre_to_post_reduction_pct=100*(lm['pre']-lm['post'])/lm['pre'],
        latency_post_vs_native_overhead_pct=100*(lm['post']/lm['native']-1),
        fit_pool_means={pos:{phase:float(np.mean([r['source_equal_task'] for r in pools if r['position']==pos and r['phase']==phase])) for phase in ('before','after')} for pos in run.POSITIONS},
        clipped_steps={pos:sum(r['gradient_norm']>1 for r in tables['training'] if r['position']==pos) for pos in run.POSITIONS},
        referenced_internal_files=len(d['artifact_sha256']),execution=tables['execution'],
        limitations=['PT/NPZ/receipt and real trajectory arrays unavailable locally; hook, pixel and GPU replay are server reports.',
            'Nominal intervals on 38 repeatedly used development sources; no independent confirmation or whole-family correction.',
            'Timing is two fixed sources, short prefixes, three repeats with audit hooks; not deployment FPS or general speedup.'])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('bundle',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();r=review(args.bundle);args.output.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:r[k] for k in ('bundle_sha256','row_counts','derived_max_abs_errors','seed_auc','recovery_changes','latency_pre_to_post_reduction_pct','latency_post_vs_native_overhead_pct','fit_pool_means','clipped_steps','referenced_internal_files')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
