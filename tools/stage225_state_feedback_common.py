"""Frozen training-state x online-feedback factorial and bound historical data."""
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import numpy as np
import stage208_factor_common as source207
import stage209_reference_common as source208
import stage212_state_common as state

old = source207.old
protocol = source207.source.common.protocol
SCHEMA = 'stage225_training_state_online_feedback_v1'
ORIGINS = ('native_pair','own_pair')
MODES = ('mm','nn')
SEEDS = (2132,2133)
CELLS = tuple(o+'__'+m for o in ORIGINS for m in MODES)
ARMS = ('native',*CELLS)
METRICS = (*protocol.METRICS,'missed_matched_recoveries','matched_good_frame_loss')
PAIR_METRICS = ('auc','low_iou_fraction','longest_failure_fraction','missed_native_recoveries',
                'native_good_frame_loss','missed_matched_recoveries','matched_good_frame_loss')
TABLES = ('model_scope','smoke','control_replay','source_replay','policy_summary','paired',
          'factor_summary','seed_video_summary','seed_summary','routing','calls','execution')
BUNDLE212 = '45bf89388460228c66785214615e10d3a1f14b3c805c8b5199d8061f090c21f0'
SOURCE212 = '6913f1ed1755f3b6eb9a7718e8cd217d4cb03d707d9a527981cf0e6d74205f02'


def source212(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=BUNDLE212:
        raise ValueError('Need exact reviewed Stage-212 result bundle')
    matches = list(re.finditer(rb'(?:^|\r?\n)===== ([\w.]+) =====\r?\n',raw))
    parts = {m[1].decode():raw[m.end():matches[i+1].start() if i+1<len(matches) else len(raw)] for i,m in enumerate(matches)}
    d,p = json.loads(parts['stage212_decision.json']),json.loads(parts['manifest.json'])
    for v in (d,p):
        if old.sealed({k:w for k,w in v.items() if k!='fingerprint'})!=v:
            raise ValueError('Changed Stage-212 fingerprint')
    if (len(parts)!=len(matches) or set(parts)!={'manifest.json','stage212_decision.json',*d['table_sha256']}
        or d['fingerprint']!=SOURCE212 or d['plan_fingerprint']!=p['fingerprint']
        or d['full_evaluation_trajectories']!=418 or d['new_training_updates']!=0 or d['confirmation_groups_opened']!=0):
        raise ValueError('Wrong Stage-212 source scope')
    tables = {}
    for name,sha in d['table_sha256'].items():
        b = parts[name]
        valid = next((v for v in (b,b[:-1],b[:-2]) if hashlib.sha256(v).hexdigest()==sha),None)
        if valid is None:
            raise ValueError('Changed source table '+name)
        tables[name.removeprefix('stage212_').removesuffix('.csv')] = list(csv.DictReader(io.StringIO(valid.decode())))
    if set(tables)!=set(state.TABLES):
        raise ValueError('Wrong Stage-212 table inventory')
    return d,p,tables


def read_sources(config):
    sources = {207:source207.source207(config['bundle207']),208:source208.source208(config['bundle208']),
               212:source212(config['bundle212'])}
    p = sources[208][1]
    for k in (207,212):
        if any(sources[k][1][n]!=p[n] for n in ('entries','folds','runtime')):
            raise ValueError('Changed historical roster/folds/runtime')
    for k in (208,212):
        root = Path(config['source'+str(k)])
        if old.read_sealed(root/'manifest.json')!=sources[k][1] or old.read_sealed(root/f'stage{k}_decision.json')!=sources[k][0]:
            raise ValueError('Physical historical run differs: '+str(k))
    return sources


def summarize(rows):
    groups = sorted({r['group'] for r in rows}); index = {}; summary = []; paired = []; factors = []; seeds = []
    for a in ARMS:
        for g in groups:
            rr = [r for r in rows if r['arm']==a and r['group']==g]
            if sorted(r['seed'] for r in rr)!=([0] if a=='native' else list(SEEDS)):
                raise ValueError('Incomplete source/seed cell')
            index[a,g] = {m:float(np.mean([r[m] for r in rr])) for m in METRICS}
            index[a,g]['introduced'] = any(r['introduced_failure'] for r in rr)
            index[a,g]['introduced_matched'] = any(r['introduced_matched_failure'] for r in rr)
        summary.append(dict(arm=a,videos=len(groups),introduced_failure_videos=sum(index[a,g]['introduced'] for g in groups),
            introduced_matched_failure_videos=sum(index[a,g]['introduced_matched'] for g in groups),
            **{m:float(np.mean([index[a,g][m] for g in groups])) for m in METRICS}))
        for seed in ([0] if a=='native' else SEEDS):
            rr = [r for r in rows if r['arm']==a and r['seed']==seed]
            seeds.append(dict(arm=a,seed=seed,videos=len(rr),**{m:float(np.mean([r[m] for r in rr])) for m in METRICS}))
    comparisons = [('own_pair__nn','native_pair__nn'),('own_pair__mm','native_pair__mm'),
                   ('native_pair__nn','native_pair__mm'),('own_pair__nn','own_pair__mm')]+[(a,'native') for a in CELLS]
    for a,b in comparisons:
        for m in PAIR_METRICS:
            paired.append(dict(contrast=a+'_minus_'+b,metric=m,primary=(a,b,m)==('own_pair__nn','native_pair__nn','auc'),
                favorable_direction='positive' if m=='auc' else 'negative',**protocol.contrast([index[a,g][m]-index[b,g][m] for g in groups])))
    weights = dict(training_source_order_average={'own_pair__mm':.5,'own_pair__nn':.5,'native_pair__mm':-.5,'native_pair__nn':-.5},
        feedback_order_average={'own_pair__mm':.5,'native_pair__mm':.5,'own_pair__nn':-.5,'native_pair__nn':-.5},
        own_training_gain_mm_minus_nn={'own_pair__mm':1,'native_pair__mm':-1,'own_pair__nn':-1,'native_pair__nn':1})
    for name,w in weights.items():
        for m in PAIR_METRICS:
            factors.append(dict(contrast=name,metric=m,primary=False,**protocol.contrast([sum(v*index[a,g][m] for a,v in w.items()) for g in groups])))
    return summary,paired,factors,seeds
