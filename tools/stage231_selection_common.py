"""Source-isolated linear net-benefit probes; GT is an offline target only."""
import hashlib
import numpy as np
import stage230_adapter_strength as prior
source=prior.source;old=prior.old;transfer=prior.transfer
FEATURES=('raw_peak','hann_peak','spatial_peak_margin','normalized_entropy')
POLICIES=('native','half','full','fit_best','low_conf','probe','shuffled','oracle')
METRICS=(*transfer.METRICS,'trigger_fraction')
RIDGE=1e-3


def features(score,window):
    raw=np.asarray(score,float).squeeze();win=np.asarray(window,float).squeeze()
    if raw.ndim!=2 or raw.shape!=win.shape or not np.isfinite(raw).all():raise ValueError('Invalid native score map')
    response=np.maximum(raw*win,0);peak=float(response.max());y,x=np.unravel_index(response.argmax(),response.shape)
    mask=np.ones(response.shape,bool);mask[max(0,y-1):y+2,max(0,x-1):x+2]=False
    second=float(response[mask].max()) if mask.any() else 0.
    p=response.ravel();p=p/max(float(p.sum()),1e-12)
    entropy=float(-(p*np.log(np.maximum(p,1e-12))).sum()/np.log(max(2,len(p))))
    return np.asarray([raw.max(),peak,(peak-second)/max(peak,1e-12),entropy],float)


def fit(pool,fit_groups,held_groups):
    if set(pool)!=set(fit_groups) or set(fit_groups)&set(held_groups):raise ValueError('Probe training source leakage or incomplete fit pool')
    xs=[];ys=[];weights=[];best=[]
    for g in fit_groups:
        x,iou=pool[g]['x'],pool[g]['iou'];valid=(iou>=0).all(1)
        if not valid.any():raise ValueError('Empty valid probe training source')
        best.append((iou[:,:,None]>np.linspace(0,1,21)).mean((0,2)))
        x=x[valid];iou=iou[valid]
        xs.append(x);ys.append(iou[:,1:]-iou[:,:1]);weights.append(np.full(len(x),1/(len(fit_groups)*len(x))))
    x=np.concatenate(xs);y=np.concatenate(ys);w=np.concatenate(weights)
    mean=(w[:,None]*x).sum(0);scale=np.sqrt((w[:,None]*(x-mean)**2).sum(0)).clip(1e-6)
    z=np.c_[(x-mean)/scale,np.ones(len(x))]
    penalty=np.diag([RIDGE]*len(FEATURES)+[0.])
    coef=np.linalg.solve(z.T@(w[:,None]*z)+penalty,z.T@(w[:,None]*y))
    order=np.argsort(x[:,0],kind='stable');q=float(x[order[np.searchsorted(np.cumsum(w[order]),.3,side='left')],0])
    return dict(mean=mean,scale=scale,coef=coef,low_threshold=np.asarray(q),best_action=np.asarray(int(np.argmax(np.mean(best,axis=0)))),
        fit_groups=np.asarray(fit_groups),held_groups=np.asarray(held_groups),fit_frames=np.asarray(len(x)),ridge=np.asarray(RIDGE))


def predict(model,x):
    x=np.asarray(x,float)
    if x.ndim!=2 or x.shape[1]!=len(FEATURES) or not np.isfinite(x).all():raise ValueError('Invalid probe features')
    gains=np.c_[(x-model['mean'])/model['scale'],np.ones(len(x))]@model['coef']
    return np.argmax(np.c_[np.zeros(len(x)),gains],axis=1),gains


def decisions(model,x,iou,sequence,seed):
    # Only oracle sees iou. All executable rules above it use native features.
    action,gain=predict(model,x)
    rng=np.random.default_rng(int(hashlib.sha256(f'{sequence}|{seed}|231'.encode()).hexdigest()[:16],16))
    return dict(half=np.ones(len(x),int),full=np.full(len(x),2,int),fit_best=np.full(len(x),int(model['best_action']),int),
        low_conf=np.where(x[:,0]<float(model['low_threshold']),2,0),probe=action,
        shuffled=action[rng.permutation(len(action))],oracle=np.argmax(iou,axis=1)),gain


def describe(boxes,raw,gt,actions):
    r=transfer.metrics(dict(boxes=boxes),dict(boxes=raw),gt)
    r['trigger_fraction']=float((np.asarray(actions)>0).mean())
    return r


def summarize(rows,plan):
    specs=plan['entries'];groups=sorted({e['group'] for e in specs});expected=set()
    for e in specs:
        expected.add((e['sequence'],'native',-1,0))
        ff=[next(f['fold'] for f in plan['folds'] if e['group'] in f['held'])] if plan['cohort']=='dev' else [0,1]
        expected.update((e['sequence'],a,f,s) for a in POLICIES if a!='native' for f in ff for s in source.SEEDS)
    if len(rows)!=len(expected) or {(r['sequence'],r['arm'],r['model_fold'],r['seed']) for r in rows}!=expected:raise ValueError('Incomplete policy grid')
    sm=[];gm=[];su=[];seq=[]
    for a,f,s in sorted({(r['arm'],r['model_fold'],r['seed']) for r in rows}):
        rr=[r for r in rows if (r['arm'],r['model_fold'],r['seed'])==(a,f,s)]
        for g in sorted({r['group'] for r in rr}):
            vv=[r for r in rr if r['group']==g]
            sm.append(dict(arm=a,model_fold=f,seed=s,group=g,**{k:float(np.mean([v[k] for v in vv])) for k in METRICS}))
    for a in POLICIES:
        for g in groups:
            vv=[r for r in sm if r['arm']==a and r['group']==g]
            gm.append(dict(arm=a,group=g,**{k:float(np.mean([r[k] for r in vv])) for k in METRICS}))
        vv=[r for r in gm if r['arm']==a]
        su.append(dict(arm=a,source_groups=len(groups),**{k:float(np.mean([r[k] for r in vv])) for k in METRICS}))
        vv=[r for r in rows if r['arm']==a]
        seq.append(dict(arm=a,sequences=len(specs),**{k:float(np.mean([r[k] for r in vv])) for k in METRICS}))
    idx={(r['arm'],r['group']):r for r in gm};pairs=[]
    for a,b in [('probe',b) for b in ('fit_best','native','half','full','low_conf','shuffled')]+[('oracle','fit_best')]:
        for k in METRICS:
            pairs.append(dict(contrast=a+'_minus_'+b,metric=k,primary=(a,b,k)==('probe','fit_best','auc'),exploratory=plan['cohort']=='uav123',
                **source.protocol.contrast([idx[a,g][k]-idx[b,g][k] for g in groups])))
    return sm,gm,su,pairs,seq
