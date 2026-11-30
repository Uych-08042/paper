"""Source isolation, oracle legality, real native response capture, both cohorts."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'tools'),str(Path(__file__).resolve().parents[1]/'tracking')]
import stage231_selectability as run
import test_stage228_deployment_cost as fixture


class Progress:
    reused=0
    def advance(self,*a,**kw):pass


class Tests(unittest.TestCase):
    def test_actual_strength_bundle_binding_and_tamper(self):
        with patch.object(run.prior,'check_code'):
            for cohort in ('dev','uav123'):
                d,p=run.source230(run.BUNDLES[cohort],cohort)
                self.assertEqual(d['cohort'],cohort);self.assertEqual(p['cohort'],cohort)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'changed.txt';path.write_bytes(run.BUNDLES['dev'].read_bytes()+b'x')
            with self.assertRaisesRegex(ValueError,'exact reviewed'):run.source230(path,'dev')

    def test_fit_source_isolation_weights_and_gt_free_actions(self):
        rng=np.random.default_rng(231);pool={}
        for g,n in [('a',8),('b',4)]:
            x=rng.uniform(.1,.9,(n,4));base=np.full(n,.5)
            pool[g]=dict(x=x,iou=np.c_[base,base+(x[:,0]-.5)*.3,base+(x[:,1]-.5)*.4])
        model=run.c.fit(pool,['a','b'],['held'])
        duplicated={g:dict(x=np.repeat(v['x'],3 if g=='a' else 1,axis=0),iou=np.repeat(v['iou'],3 if g=='a' else 1,axis=0)) for g,v in pool.items()}
        again=run.c.fit(duplicated,['a','b'],['held'])
        for k in ('mean','scale','coef'):np.testing.assert_allclose(model[k],again[k],rtol=1e-9,atol=1e-9)
        with self.assertRaisesRegex(ValueError,'leakage'):run.c.fit(pool,['a','b'],['a'])
        with self.assertRaisesRegex(ValueError,'incomplete'):run.c.fit(pool,['a'],['held'])
        x=rng.uniform(.1,.9,(12,4));iou=rng.random((12,3))
        actions,gain=run.c.decisions(model,x,iou,'held',2132)
        changed,_=run.c.decisions(model,x,iou[:,::-1],'held',2132)
        for k in actions:
            if k!='oracle':np.testing.assert_array_equal(actions[k],changed[k])
        np.testing.assert_array_equal(np.bincount(actions['probe'],minlength=3),np.bincount(actions['shuffled'],minlength=3))
        self.assertTrue(np.all(iou[np.arange(len(x)),actions['oracle']]>=iou.max(1)))
        # Exact ties choose native; no GT enters inference.
        ties,_=run.c.decisions(model,x,np.ones((12,3)),'held',2132);self.assertTrue((ties['oracle']==0).all())
        score=np.arange(16,dtype=float).reshape(4,4)/16
        features=run.c.features(score,np.ones((4,4)));self.assertTrue(np.isfinite(features).all())

    def test_real_capture_exact_public_outputs_and_exception_cleanup(self):
        native=fixture.make_native();run.deploy.remove_observers(native)
        images=np.random.default_rng(232).normal(size=(3,200,200,3)).astype(np.float32)
        reader=lambda d,i:images[i];initial=[60.,60.,20.,20.]
        reference=run.deploy.trace(native,None,'native',[0,1,2],initial,reader,None,Progress())
        result=run.capture(native,[0,1,2],initial,reader,None,Progress())
        run.deploy.bridge(result,reference);self.assertEqual(result['x'].shape,(2,4))
        with patch.object(run.deploy,'deploy_step',side_effect=RuntimeError('interrupted')):
            with self.assertRaises(RuntimeError):run.capture(native,[0,1,2],initial,reader,None,Progress())
        run.deploy.assert_no_hooks(native.rt);native.assert_frozen()

    def test_both_full_cohorts_reuse_development_probe_and_tamper(self):
        images=np.random.default_rng(233).normal(size=(3,200,200,3)).astype(np.float32)
        reader=lambda d,i:images[i];gt=np.tile([60.,60.,20.,20.],(3,1))
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            base=Path(tmp)
            for cohort in ('dev','uav123'):
                root=base/cohort;root.mkdir();native=fixture.make_native();rt=native.rt;run.deploy.remove_observers(native)
                models={(f,s,'post'):fixture.adapter(native,s) for f in (0,1) for s in run.source.SEEDS}
                raw=run.deploy.trace(native,None,'native',[0,1,2],gt[0],reader,None,Progress());bank={('native',-1,0):raw}
                for (f,s,p),m in models.items():
                    for a,alpha in [('half',.5),('full',1.)]:bank[a,f,s]=run.deploy.trace(native,run.prior.strength(rt.torch,m,alpha),'post',[0,1,2],gt[0],reader,None,Progress())
                n=38 if cohort=='dev' else 123
                specs=[dict(sequence=f'clip{i:03d}',group=f'g{i if cohort=="dev" else i%91}') for i in range(n)]
                folds=run.source.protocol.split_groups([e['group'] for e in specs]) if cohort=='dev' else run.old.read_sealed(base/'dev/manifest.json')['folds']
                probe_source=None if cohort=='dev' else run.old.read_sealed(base/'dev/stage231_decision.json')['fingerprint']
                plan=run.old.sealed(dict(schema=run.SCHEMA,cohort=cohort,entries=specs,folds=folds,source226='fixture',source230='fixture',
                    code_sha256={},protocol_sha256=run.file_hash(run.PROTOCOL),probe_source=probe_source))
                run.publish_identical(root/'manifest.json',plan)
                entries={e['sequence']:([0,1,2],gt,None,reader,'fixture') for e in specs}
                config=dict(probe_root=str(base/'dev'))
                def get_trace(config,sources,e,a,f,s,m,verified):
                    verified[e['sequence']+a+str(f)+str(s)]='fixture_sha';return bank[a,f,s]
                with patch.object(run,'get_trace',side_effect=get_trace):
                    run.experiment(root,plan,native,models,entries,None,config,({},{}))
                d=run.old.read_sealed(root/'stage231_decision.json');self.assertEqual(d['cohort'],cohort);self.assertEqual(len(d['table_sha256']),9)
                import csv
                with (root/'stage231_seed_video.csv').open(encoding='utf-8') as h:rows=list(csv.DictReader(h))
                self.assertEqual(len(rows),570 if cohort=='dev' else 3567)
                with (root/'stage231_probe_scope.csv').open(encoding='utf-8') as h:scope=list(csv.DictReader(h))
                self.assertEqual(len(scope),4);self.assertTrue(all(r['held_or_uav_labels_used_for_fit']=='False' for r in scope))
                e=specs[0]
                with patch.object(run.deploy,'deploy_step',side_effect=AssertionError('Must reuse')):
                    _,reused=run.old.cache(run.native_path(root,e),run.native_meta(plan,e),lambda:run.capture(native,[0,1,2],gt[0],reader,None,Progress()))
                    self.assertTrue(reused)
                native.assert_frozen();run.deploy.assert_no_hooks(rt)
                if cohort=='uav123':
                    for f in (0,1):
                        for s in run.source.SEEDS:
                            with np.load(run.fit_path(base/'dev',f,s),allow_pickle=False) as original,np.load(run.fit_path(root,f,s),allow_pickle=False) as copied:
                                for k in ('mean','scale','coef','low_threshold','best_action'):np.testing.assert_array_equal(original[k],copied[k])
                    (root/'stage231_summary.csv').write_text('changed')
                    with self.assertRaisesRegex(ValueError,'Changed selectability artifact'):run.verify(root)


if __name__=='__main__':unittest.main()
