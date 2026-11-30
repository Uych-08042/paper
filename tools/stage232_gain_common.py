"""CPU-only fixed-cache decomposition; no new policy or predictor is fitted."""
import numpy as np
import stage231_selection_common as probe
from validation_metrics import tracking_iou
PHASES=('fit','held','uav123')
TARGETS=('half','full')
ERROR_KEYS=('actual_gain','predicted_gain','bias','mse','pred_positive','actual_positive','true_positive','false_positive','missed_positive')
ORACLE_KEYS=('frame_fraction','gain_over_full_auc','gain_over_native_auc','gain_over_full_iou')
FEATURE_KEYS=('mean_z','mean_abs_z','tail_abs_z_gt3')
CALIB_KEYS=('frame_fraction','actual_contribution','predicted_contribution','bias_contribution')


def quantiles(values,weights):
    order=np.argsort(values,kind='stable');v=values[order];w=weights[order]
    return np.asarray([v[min(len(v)-1,np.searchsorted(np.cumsum(w),q,side='left'))] for q in (.25,.5,.75)])


def fit_edges(model,pool,groups):
    if set(pool)!=set(groups):raise ValueError('Calibration edges must use exactly fit groups')
    predictions=[];weights=[]
    for g in groups:
        x,iou=pool[g]['x'],pool[g]['iou'];valid=(iou>=0).all(1)
        _,pred=probe.predict(model,x[valid]);predictions.append(pred)
        weights.append(np.full(len(pred),1/(len(groups)*len(pred))))
    pred=np.concatenate(predictions);w=np.concatenate(weights)
    return np.stack([quantiles(pred[:,i],w) for i in range(2)])


def score(iou):return 100*(np.asarray(iou)[...,None]>np.linspace(0,1,21)).mean(-1)


def analyze(x,boxes,gt,model,edges,identity):
    iou=np.column_stack([tracking_iou(boxes[:,a],gt[1:]) for a in range(3)])
    valid=(iou>=0).all(1)
    if not valid.any():raise ValueError('No valid diagnostic labels')
    action,pred=probe.predict(model,x);oracle=np.argmax(iou,axis=1);reward=score(iou);n=len(iou)
    best=int(model['best_action'])
    case=dict(identity,frames=n,valid_frames=int(valid.sum()),native_auc=float(reward[:,0].mean()),half_auc=float(reward[:,1].mean()),full_auc=float(reward[:,2].mean()),
        probe_auc=float(reward[np.arange(n),action].mean()),oracle_auc=float(reward[np.arange(n),oracle].mean()),fit_best_auc=float(reward[:,best].mean()),
        probe_trigger=float((action>0).mean()),oracle_trigger=float((oracle>0).mean()))
    errors=[];calibration=[]
    for j,target in enumerate(TARGETS):
        actual=iou[valid,j+1]-iou[valid,0];p=pred[valid,j];positive=p>0;benefit=actual>0
        errors.append(dict(identity,target=target,actual_gain=float(actual.mean()),predicted_gain=float(p.mean()),bias=float((p-actual).mean()),mse=float(((p-actual)**2).mean()),
            pred_positive=float(positive.mean()),actual_positive=float(benefit.mean()),true_positive=float((positive&benefit).mean()),
            false_positive=float((positive&~benefit).mean()),missed_positive=float((~positive&benefit).mean())))
        bins=np.searchsorted(edges[j],p,side='right')
        for b in range(4):
            mask=bins==b
            calibration.append(dict(identity,target=target,bin=b,frame_fraction=float(mask.mean()),actual_contribution=float((actual*mask).mean()),
                predicted_contribution=float((p*mask).mean()),bias_contribution=float(((p-actual)*mask).mean())))
    partitions=[('native_quality','invalid',~valid),('native_quality','low_lt_02',valid&(iou[:,0]<.2)),
        ('native_quality','mid_02_to_05',valid&(iou[:,0]>=.2)&(iou[:,0]<.5)),('native_quality','good_ge_05',valid&(iou[:,0]>=.5))]
    partitions += [('oracle_action',name,oracle==a) for a,name in enumerate(('native','half','full'))]
    q=reward[np.arange(n),oracle];v=iou[np.arange(n),oracle];decomp=[]
    for partition,stratum,mask in partitions:
        decomp.append(dict(identity,partition=partition,stratum=stratum,frame_fraction=float(mask.mean()),
            gain_over_full_auc=float(((q-reward[:,2])*mask).mean()),gain_over_native_auc=float(((q-reward[:,0])*mask).mean()),
            gain_over_full_iou=float(((v-iou[:,2])*mask).mean())))
    for partition in ('native_quality','oracle_action'):
        rr=[r for r in decomp if r['partition']==partition]
        if abs(sum(r['gain_over_full_auc'] for r in rr)-(case['oracle_auc']-case['full_auc']))>1e-10:raise ValueError('Nonadditive oracle decomposition')
        if abs(sum(r['frame_fraction'] for r in rr)-1)>1e-12:raise ValueError('Invalid diagnostic partition')
    z=(x-model['mean'])/model['scale'];feature=[]
    for j,name in enumerate(probe.FEATURES):
        feature.append(dict(identity,feature=name,mean_z=float(z[:,j].mean()),mean_abs_z=float(np.abs(z[:,j]).mean()),tail_abs_z_gt3=float((np.abs(z[:,j])>3).mean())))
    return dict(case=case,gain=errors,oracle=decomp,feature=feature,calibration=calibration)


def aggregate(rows,dimensions,metrics):
    """Equal sequence within path/model, then models within path, then paths."""
    cells={}
    for r in rows:
        key=tuple(r[k] for k in ('phase',*dimensions,'group','model_fold','seed'))
        cells.setdefault(key,[]).append(r)
    models=[]
    for key,rr in sorted(cells.items()):
        body=dict(zip(('phase',*dimensions,'group','model_fold','seed'),key))
        models.append(dict(body,**{k:float(np.mean([r[k] for r in rr])) for k in metrics}))
    cells={}
    for r in models:
        key=tuple(r[k] for k in ('phase',*dimensions,'group'));cells.setdefault(key,[]).append(r)
    groups=[]
    for key,rr in sorted(cells.items()):
        groups.append(dict(zip(('phase',*dimensions,'group'),key),**{k:float(np.mean([r[k] for r in rr])) for k in metrics}))
    cells={}
    for r in groups:
        key=tuple(r[k] for k in ('phase',*dimensions));cells.setdefault(key,[]).append(r)
    summary=[]
    for key,rr in sorted(cells.items()):
        summary.append(dict(zip(('phase',*dimensions),key),source_groups=len(rr),**{k:float(np.mean([r[k] for r in rr])) for k in metrics}))
    return groups,summary
