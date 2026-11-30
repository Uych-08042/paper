"""Pure NumPy diagnostics, strict physical caches, 644-case CPU workflow."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'tools'),str(Path(__file__).resolve().parents[1]/'tracking')]
import stage232_gain_diagnostic as run


def data_for(phase,sequence='clip'):
    gt=np.tile([0.,0.,10.,10.],(6,1))
    offsets={'fit':([4,2,1,3,0],[2,1,0,2,0],[1,0,0,1,0]),
             'held':([0,1,6,2,0],[1,0,3,1,0],[2,0,2,0,1]),
             'uav123':([0,1,6,2,0],[1,0,4,1,0],[3,2,3,0,1])}[phase]
    values=[]
    for off in offsets:
        v=gt[1:].copy();v[:,0]=off;values.append(v)
    boxes=np.stack(values,axis=1);x=np.array([[.2,.1,.3,.8],[.5,.3,.4,.5],[.3,.2,.6,.7],[.8,.5,.7,.3],[.9,.7,.8,.2]])
    if phase=='uav123':x=x*.9+.02
    iou=np.column_stack([run.tracking_iou(v,gt[1:]) for v in values])
    raw=dict(frame_id=np.arange(1,6),boxes=values[0],parent=np.vstack((gt[0],values[0][:-1])),reference_boxes=values[0],next_parent=values[0],layer=np.full(5,9),x=x)
    hashes={sequence+'/native':'n',sequence+'/half':'h',sequence+'/full':'f',sequence+'/iou':run.fingerprint(iou.tolist())}
    return dict(x=x,boxes=boxes,iou=iou,gt=gt,raw=raw,hashes=hashes)


class Tests(unittest.TestCase):
    def test_partitions_empty_bins_and_fit_only_edges(self):
        data=data_for('held');pool={g:dict(x=data['x'],iou=data['iou']) for g in ('a','b')}
        model=run.prior.c.fit(pool,['a','b'],['c'])
        edges=run.c.fit_edges(model,pool,['a','b'])
        identity=dict(phase='held',sequence='clip',group='a',model_fold=0,seed=2132)
        out=run.c.analyze(data['x'],data['boxes'],data['gt'],model,edges,identity)
        for partition in ('native_quality','oracle_action'):
            rr=[r for r in out['oracle'] if r['partition']==partition]
            self.assertAlmostEqual(sum(r['frame_fraction'] for r in rr),1.)
            self.assertAlmostEqual(sum(r['gain_over_full_auc'] for r in rr),out['case']['oracle_auc']-out['case']['full_auc'])
        invalid=data['gt'].copy();invalid[2]=np.nan
        out=run.c.analyze(data['x'],data['boxes'],invalid,model,edges,identity)
        self.assertEqual(out['case']['valid_frames'],4)
        self.assertEqual(next(r for r in out['oracle'] if r['stratum']=='invalid')['gain_over_full_auc'],0.)
        with self.assertRaisesRegex(ValueError,'fit groups'):run.c.fit_edges(model,pool,['a'])
        # Empty calibration bins remain zero mass, never made-up observations.
        out=run.c.analyze(data['x'],data['boxes'],data['gt'],model,np.full((2,3),100.),identity)
        self.assertTrue(all(r['frame_fraction']==0 for r in out['calibration'] if r['bin']!=0))

    def test_actual_sources_and_physical_numpy_cache_tamper(self):
        for cohort in ('dev','uav123'):
            d,p,t=run.bundle(run.BUNDLES[cohort],'stage231',run.SHAS[cohort]);self.assertEqual(p['cohort'],cohort)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);r231=root/'231';r230=root/'230';r231.mkdir();r230.mkdir()
            e=dict(sequence='clip',group='g');data=data_for('held');p=run.old.sealed(dict(features=list(run.prior.c.FEATURES)))
            arts231={};arts230={}
            rel='native_features/clip.npz';run.old.cache(r231/rel,run.prior.native_meta(p,e),lambda:data['raw']);run.old.record(r231,r231/rel,arts231)
            for a,j,alpha in [('half',1,.5),('full',2,1.)]:
                rel=f'evaluation/clip__f0__s2132__{a}.npz'
                meta=dict(plan_fingerprint=p['fingerprint'],sequence='clip',arm=a,model_fold=0,seed=2132,alpha=alpha,base_model_sha256='base')
                v={k:v for k,v in data['raw'].items() if k!='x'};v['boxes']=data['boxes'][:,j]
                run.old.cache(r230/rel,meta,lambda v=v:v);run.old.record(r230,r230/rel,arts230)
            sources={'231_dev':(dict(artifact_sha256=arts231),p,{}),'230_dev':(dict(artifact_sha256=arts230),p,dict(model_scope=[dict(model_fold='0',seed='2132',state_sha256='base')]))}
            config=dict(root231_dev=str(r231),root230_dev=str(r230));verified={k:{} for k in sources}
            result=run.case_data(config,sources,'held',e,0,2132,dict(dev={'clip':([0,1,2,3,4,5],data['gt'])}),verified)
            np.testing.assert_array_equal(result['boxes'],data['boxes'])
            (r230/'evaluation/clip__f0__s2132__half.npz').write_bytes(b'changed')
            with self.assertRaises(ValueError):run.case_data(config,sources,'held',e,0,2132,dict(dev={'clip':([0,1,2,3,4,5],data['gt'])}),verified)

    def test_full_cpu_workflow_reconstruction_replay_resume_and_tamper(self):
        dev=[dict(sequence=f'clip{i:03d}',group=f'g{i}',tracked_frames=5) for i in range(38)]
        uav=[dict(sequence=f'target{i:03d}',group=f'p{i%91}',frames=list(range(6))) for i in range(123)]
        folds=run.source.protocol.split_groups([e['group'] for e in dev]);sources={};models={};metadata={};sha={}
        for cohort,specs in [('dev',dev),('uav123',uav)]:
            p=run.old.sealed(dict(entries=specs,folds=folds,source230='fixture'))
            sources['231_'+cohort]=(dict(fingerprint='dev_decision' if cohort=='dev' else 'target_decision'),p,dict(seed_video=[]))
            sources['230_'+cohort]=({},p,{})
        for fold in folds:
            f=fold['fold']
            for s in run.prior.source.SEEDS:
                pool={};receipts={}
                for g in fold['fit']:
                    e=next(e for e in dev if e['group']==g);data=data_for('fit',e['sequence']);pool[g]=dict(x=data['x'],iou=data['iou']);receipts.update(data['hashes'])
                model=run.prior.c.fit(pool,fold['fit'],fold['held']);models[f,s]=model
                metadata[f,s]=dict(pool_sha256=run.fingerprint(receipts));sha[f,s]='fixture_probe'
        def get_data(config,sources,phase,e,f,s,entries,verified):return data_for(phase,e['sequence'])
        def read_probe(config,sources,f,s,cohort,verified):return models[f,s],metadata[f,s],sha[f,s]
        def action_arrays(root,ss,rel,meta,verified):
            phase='held' if ss[0]['fingerprint']=='dev_decision' else 'uav123';data=data_for(phase,meta['sequence']);model=models[meta['fold'],meta['seed']]
            actions,gain=run.prior.c.decisions(model,data['x'],data['iou'],meta['sequence'],meta['seed']);return dict(actions,predicted_iou_gains=gain)
        for cohort,specs in [('dev',dev),('uav123',uav)]:
            phase='held' if cohort=='dev' else 'uav123';rows=sources['231_'+cohort][2]['seed_video']
            for e in specs:
                data=data_for(phase,e['sequence']);n=len(data['x']);raw=data['boxes'][:,0]
                rows.append(dict(sequence=e['sequence'],arm='native',model_fold=-1,seed=0,auc=run.prior.c.describe(raw,raw,data['gt'],np.zeros(n))['auc']))
                ff=[next(f['fold'] for f in folds if e['group'] in f['held'])] if cohort=='dev' else [0,1]
                for f in ff:
                    for s in run.prior.source.SEEDS:
                        actions,_=run.prior.c.decisions(models[f,s],data['x'],data['iou'],e['sequence'],s)
                        for a,choice in actions.items():
                            selected=data['boxes'][np.arange(n),choice]
                            rows.append(dict(sequence=e['sequence'],arm=a,model_fold=f,seed=s,auc=run.prior.c.describe(selected,raw,data['gt'],choice)['auc']))
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp);plan=run.old.sealed(dict(schema=run.SCHEMA,code_sha256={},protocol_sha256=run.file_hash(run.PROTOCOL)))
            run.publish_identical(root/'manifest.json',plan)
            config=dict(root231_dev='fixture',root231_uav123='fixture')
            with patch.object(run,'case_data',side_effect=get_data),patch.object(run,'read_probe',side_effect=read_probe),patch.object(run,'bound',side_effect=action_arrays):
                run.experiment(root,plan,config,sources,{})
                d=run.old.read_sealed(root/'stage232_decision.json');self.assertEqual(d['cases'],644);self.assertEqual(len(d['table_sha256']),15)
                import csv
                with (root/'stage232_gain_errors.csv').open(encoding='utf-8') as h:self.assertEqual(len(list(csv.DictReader(h))),1288)
                # Completed diagnostic case is reused, with source replay still checked.
                e=dev[0];fold=next(f for f in folds if e['group'] in f['held']);f=fold['fold'];s=2132;data=data_for('held',e['sequence'])
                pool={g:dict(x=data_for('fit')['x'],iou=data_for('fit')['iou']) for g in fold['fit']};edges=run.c.fit_edges(models[f,s],pool,fold['fit'])
                with patch.object(run.c,'analyze',side_effect=AssertionError('Must reuse completed case')):
                    _,replay=run.analyze_case(root,plan,'held',e,f,s,data,models[f,s],edges,sha[f,s],config,sources,{k:{} for k in sources},{})
                    self.assertTrue(replay['cache_reused'])
            def wrong_probe(config,sources,f,s,cohort,verified):
                m={k:np.asarray(v).copy() for k,v in models[f,s].items()}
                if cohort=='uav123':m['coef'][0,0]+=1.
                return m,metadata[f,s],sha[f,s]
            failed=root/'mismatched_target';failed.mkdir();run.publish_identical(failed/'manifest.json',plan)
            with patch.object(run,'case_data',side_effect=get_data),patch.object(run,'read_probe',side_effect=wrong_probe):
                with self.assertRaises(AssertionError):run.experiment(failed,plan,config,sources,{})
            self.assertFalse((failed/'stage232_decision.json').exists())
            (root/'stage232_gain_error_summary.csv').write_text('changed')
            with self.assertRaisesRegex(ValueError,'Changed diagnostic artifact'):run.verify(root)


if __name__=='__main__':unittest.main()
