"""Stage-224 geometry, four-arm factorial and matched edge-control summaries."""
import numpy as np
import stage194_module_common as protocol
from stage18_environment import executed_crop_roi
from stage224_crop_model import ARMS, VIEWS

SCHEMA = 'stage224_crop_stability_visible_anchor_v1'
SEEDS = (2132, 2133)
UPDATES = 256
TABLES = ('sampling', 'source_replay', 'scope', 'training', 'fit_pool', 'cells',
          'group_metrics', 'readout_summary', 'readout_paired', 'parallel_smoke',
          'seed_video', 'policy_summary', 'paired', 'execution')


def window_geometry(parent, factor, search_size, hw):
    side = int(round(search_size/factor))
    if side < 1 or abs(side*factor-search_size) > 1e-5:
        raise ValueError('Bad executed crop side')
    origin = np.asarray(parent[:2])+np.asarray(parent[2:])/2-side/2
    start = np.array([round(x) for x in origin])
    lower = np.maximum(start, 0)
    # Match the existing sample_target exclusive upper edge (W/H - 1).
    upper = np.minimum(start+side, np.asarray(hw)[::-1]-1)
    return float(side), origin, np.r_[(lower-origin)/side, (upper-origin)/side]


def requested_parents(parent, truth, frame, group, search_factor):
    """Offline controlled probes; GT-conditioned crops are NOT online actions."""
    from stage4_common import fingerprint
    direction = (int(fingerprint(group)[:8], 16)+int(frame)) % 4
    axis, sign = direction//2, (-1 if direction % 2 else 1)
    length = max(8., float(np.ceil(2*max(truth[2:]))))
    center = truth[:2]+truth[2:]/2
    wh = np.full(2, length/search_factor)
    full = np.r_[center-wh/2, wh]
    shifted = full.copy()
    shifted[axis] += sign*.15*np.sqrt(truth[2]*truth[3])
    cut_center = center.copy()
    # Put the crop edge through the GT center (nominal half-box intersection).
    cut_center[axis] += sign*length/2
    cut = np.r_[cut_center-wh/2, wh]
    return np.stack((parent, full, shifted, cut))


def coverage(truth, parent, factor, search_size, hw):
    """Classify physical containment before float32 loss-label normalization."""
    truth = np.asarray(truth,np.float64)
    side,origin,_ = window_geometry(parent,factor,search_size,hw)
    start = np.rint(origin)
    lo = np.maximum(start,0)
    hi = np.minimum(start+side,np.asarray(hw)[::-1]-1)
    gtlo,gthi = truth[:2],truth[:2]+truth[2:]
    if np.all(gtlo>=lo) and np.all(gthi<=hi):
        return 1.,'full'
    intersection = np.maximum(np.minimum(gthi,hi)-np.maximum(gtlo,lo),0)
    fraction = float(np.clip(intersection.prod()/truth[2:].prod(),0,1))
    return fraction, 'partial' if (intersection>0).all() else 'absent'


def pair_distance(origin_a, origin_b):
    return float(np.linalg.norm(np.rint(origin_a)-np.rint(origin_b)))


def repair_support(data, search_size):
    """Reuse immutable raw tensors; recompute only derived support fields."""
    result = {k:np.asarray(v).copy() for k,v in data.items()}
    n = len(data['frame_id'])
    result['coverage_fraction'] = np.zeros((n,4),np.float64)
    result['stratum'] = np.empty((n,4),dtype='<U7')
    result['pair_valid'] = np.zeros(n,bool)
    result['pair_distance'] = np.ones(n,np.float64)
    for i in range(n):
        for j in range(4):
            fraction,label = coverage(data['truth'][i],data['parent'][i,j],data['factor'][i,j],search_size,data['image_hw'][i,j])
            result['coverage_fraction'][i,j] = fraction
            result['stratum'][i,j] = label
        distance = pair_distance(data['origin'][i,1],data['origin'][i,2])
        result['pair_distance'][i] = max(distance,1.)
        result['pair_valid'][i] = result['stratum'][i,1] == result['stratum'][i,2] == 'full' and distance>=1
    return result


def group_readout(rows):
    result = []
    keys = sorted({(r['fold'], r['seed'], r['arm'], r['group'], r['split'], r['view']) for r in rows})
    for fold, seed, arm, group, split, view in keys:
        rr = [r for r in rows if (r['fold'], r['seed'], r['arm'], r['group'], r['split'], r['view']) ==
              (fold, seed, arm, group, split, view)]
        for stratum in ('all', 'full', 'partial', 'absent'):
            sub = rr if stratum == 'all' else [r for r in rr if r['stratum'] == stratum]
            result.append(dict(fold=fold, seed=seed, arm=arm, group=group, split=split, view=view,
                stratum=stratum, samples=len(sub), supported=bool(sub),
                output_iou=float(np.mean([r['output_iou'] for r in sub])) if sub else None,
                good_fraction=float(np.mean([r['output_iou']>=.5 for r in sub])) if sub else None,
                severe_fraction=float(np.mean([r['output_iou']<.2 for r in sub])) if sub else None,
                native_good_to_severe=float(np.mean([r['native_iou']>=.5 and r['output_iou']<.2 for r in sub])) if sub else None))
    return result


CONTRASTS = (('stability', 'baseline'), ('joint', 'truncation'),
             ('truncation', 'baseline'), ('joint', 'stability'), ('joint', 'baseline'),
             ('truncation', 'edge_anchor'), ('joint', 'edge_anchor'))


def summarize(rows, strata=('all',), metrics=('auc',)):
    """Source is the unit. Unsupported strata never become zero-valued sources."""
    summaries, paired = [], []
    views = sorted({r.get('view', 'trajectory') for r in rows})
    for split in sorted({r.get('split', 'held') for r in rows}):
        for view in views:
            for stratum in strata:
                sub = [r for r in rows if r.get('split', 'held') == split and r.get('view', 'trajectory') == view
                       and r.get('stratum', 'all') == stratum and r.get('supported', True)]
                idx = {}
                for arm in sorted({r['arm'] for r in sub}):
                    for group in sorted({r['group'] for r in sub if r['arm'] == arm}):
                        rr = [r for r in sub if r['arm'] == arm and r['group'] == group]
                        expected = [0] if arm == 'native' else list(SEEDS)
                        if sorted(r['seed'] for r in rr) != expected:
                            raise ValueError('Incomplete paired seed support')
                        idx[arm, group] = {m: float(np.mean([r[m] for r in rr])) for m in metrics}
                    gs = [g for a,g in idx if a == arm]
                    summaries.append(dict(split=split, view=view, stratum=stratum, arm=arm, groups=len(gs),
                        **{m: float(np.mean([idx[arm,g][m] for g in gs])) for m in metrics}))
                for a,b in (*CONTRASTS, *((a, 'native') for a in ARMS)):
                    gs = sorted(g for aa,g in idx if aa == a and (b,g) in idx)
                    if len(gs) < 2:
                        continue
                    for m in metrics:
                        paired.append(dict(split=split, view=view, stratum=stratum, contrast=a+'_minus_'+b,
                            metric=m, primary=(split, view, stratum, a, b, m) ==
                            ('held', 'trajectory', 'all', 'joint', 'baseline', 'auc'),
                            **protocol.contrast([idx[a,g][m]-idx[b,g][m] for g in gs])))
                # Difference-in-differences tests complementarity, not a required synergy claim.
                gs = sorted(g for a,g in idx if a == 'baseline' and all((aa,g) in idx for aa in ARMS))
                if len(gs) >= 2:
                    for m in metrics:
                        paired.append(dict(split=split, view=view, stratum=stratum,
                            contrast='interaction_joint_minus_stability_minus_truncation_plus_baseline', metric=m, primary=False,
                            **protocol.contrast([idx['joint',g][m]-idx['stability',g][m]-idx['truncation',g][m]+idx['baseline',g][m] for g in gs])))
    return summaries, paired
