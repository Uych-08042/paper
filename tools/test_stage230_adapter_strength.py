"""Real CENTER strength endpoints, two cohort grids, source bridges and resume."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'tools'),str(Path(__file__).resolve().parents[1]/'tracking')]
import stage230_adapter_strength as run
import test_stage228_deployment_cost as fixture


class Progress:
    reused=0
    def advance(self,*a,**kw):pass


class Tests(unittest.TestCase):
    def test_feature_equation_endpoints_all_routes_and_weights(self):
        images=np.random.default_rng(230).normal(size=(3,200,200,3)).astype(np.float32)
        reader=lambda d,i:images[i];files=[0,1,2];initial=[60.,60.,20.,20.]
        for layer in range(7,13):
            native=fixture.make_native();rt=native.rt;torch=rt.torch
            with torch.no_grad():
                rt.backbone.MLP.weight.zero_();rt.backbone.MLP.bias.zero_();rt.backbone.MLP.bias[layer-7]=10.
            m=fixture.adapter(native);before=run.old.model_digest(m)
            run.deploy.remove_observers(native)
            x=torch.randn(1,20,8)
            with torch.no_grad():
                full=m.adapt(x);half=run.strength(torch,m,.5).adapt(x)
                torch.testing.assert_close(half,(x+full)/2,rtol=1e-6,atol=1e-6)
                self.assertTrue(torch.equal(half[:,:4],x[:,:4]))
                self.assertFalse(torch.equal(half,x))
                self.assertTrue(torch.equal(run.strength(torch,m,0.).adapt(x),x))
                self.assertTrue(torch.equal(run.strength(torch,m,1.).adapt(x),full))
            raw=run.deploy.trace(native,None,'native',files,initial,reader,None,Progress())
            legacy=run.transfer.audited_reference(native,m,'post',files,initial,reader,None)
            for a in (0.,.5,1.):
                w=run.strength(torch,m,a)
                v=run.deploy.trace(native,w,'post',files,initial,reader,None,Progress())
                if a==0:run.deploy.bridge(v,raw)
                if a==1:run.deploy.bridge(v,legacy)
                for k in ('parent','layer','reference_boxes','next_parent'):np.testing.assert_array_equal(v[k],raw[k])
            self.assertEqual(before,run.old.model_digest(m));run.deploy.assert_no_hooks(rt)
            with self.assertRaises(ValueError):run.strength(torch,m,.25)

    def test_source229_hash_gate_and_aggregation(self):
        d,p=run.source229(run.DEFAULT229);self.assertEqual(d['full_trajectories'],1107)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'bad.txt';path.write_bytes(run.DEFAULT229.read_bytes()+b'x')
            with self.assertRaisesRegex(ValueError,'exact reviewed'):run.source229(path)
        specs=[dict(sequence='a',group='same'),dict(sequence='b',group='same'),dict(sequence='c',group='other')]
        plan=dict(entries=specs,cohort='uav123');dummy={(f,s,'post'):None for f in (0,1) for s in run.source.SEEDS};rows=[]
        for e in specs:
            for a,f,s,m in run.jobs(plan,e,dummy):
                value=100. if a=='half' and e['group']=='other' else 0.
                rows.append(dict(**e,arm=a,model_fold=f,seed=s,**{k:value for k in run.METRICS}))
        sm,gm,su,pa,se,ms=run.summarize(rows,plan)
        self.assertEqual(next(r for r in su if r['arm']=='half')['auc'],50.)
        self.assertAlmostEqual(next(r for r in se if r['arm']=='half')['auc'],100/3)
        self.assertTrue(all(r['exploratory'] for r in pa))
        with self.assertRaisesRegex(ValueError,'Incomplete'):run.summarize(rows[:-1],plan)

    def test_complete_both_cohorts_source_replay_resume_tamper(self):
        images=np.random.default_rng(231).normal(size=(3,200,200,3)).astype(np.float32)
        reader=lambda d,i:images[i];gt=np.tile([60.,60.,20.,20.],(3,1))
        for cohort in ('dev','uav123'):
            native=fixture.make_native();rt=native.rt
            models={(f,s,'post'):fixture.adapter(native,s) for f in (0,1) for s in run.source.SEEDS}
            scope=[dict(model_fold=f,seed=s,position='post',new_training_updates=0) for f,s,p in models]
            run.deploy.remove_observers(native)
            refs={('native',-1,0):run.deploy.trace(native,None,'native',[0,1,2],gt[0],reader,None,Progress())}
            for (f,s,p),m in models.items():refs['full',f,s]=run.transfer.audited_reference(native,m,'post',[0,1,2],gt[0],reader,None)
            count=38 if cohort=='dev' else 123
            specs=[dict(sequence=f'clip{i:03d}',group=f'g{i if cohort=="dev" else i%91}') for i in range(count)]
            folds=run.source.protocol.split_groups([e['group'] for e in specs]) if cohort=='dev' else []
            entries={e['sequence']:([0,1,2],gt,None,reader,'fixture') for e in specs}
            def historical(config,sources,e,a,f,s,m,verified):
                verified[e['sequence']+a+str(f)+str(s)]='fixture_sha'
                return refs[a,f,s]
            with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
                root=Path(tmp);plan=run.old.sealed(dict(schema=run.SCHEMA,cohort=cohort,entries=specs,folds=folds,code_sha256={},protocol_sha256=run.file_hash(run.PROTOCOL)))
                run.publish_identical(root/'manifest.json',plan)
                with patch.object(run,'historical',side_effect=historical):run.experiment(root,plan,native,models,scope,entries,None,dict(cohort=cohort),({},{}))
                d=run.old.read_sealed(root/'stage230_decision.json')
                self.assertEqual(d['full_trajectories'],190 if cohort=='dev' else 1107)
                self.assertEqual(d['exploratory'],cohort=='uav123');self.assertEqual(len(d['table_sha256']),11)
                e=specs[0];a,f,s,m=run.jobs(plan,e,models)[-1];metadata=run.meta(plan,e,a,f,s,m)
                with patch.object(run.deploy,'deploy_step',side_effect=AssertionError('Must reuse')):
                    _,reused=run.old.cache(run.path_for(root,e,a,f,s),metadata,lambda:run.deploy.trace(native,run.strength(rt.torch,m,.5),'post',[0,1,2],gt[0],reader,None,Progress()))
                    self.assertTrue(reused)
                native.assert_frozen();run.deploy.assert_no_hooks(rt)
                (root/'stage230_summary.csv').write_text('changed')
                with self.assertRaisesRegex(ValueError,'Changed strength artifact'):run.verify(root)


if __name__=='__main__':unittest.main()
