"""Real CENTER gradients, legacy-exact retraining, two complete CPU cohort grids."""
import contextlib
import csv
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/'tools'),str(Path(__file__).resolve().parents[1]/'tracking')]
import stage233_loss_protection as run
import test_stage228_deployment_cost as fixture


class Progress:
    reused = 0
    def advance(self,*a,**kw):
        pass


class Tests(unittest.TestCase):
    def test_one_sided_equation_real_head_and_frozen_gradient(self):
        native = fixture.make_native()
        rt,torch = native.rt,native.rt.torch
        adapted = torch.tensor([1.,3.,2.],requires_grad=True)
        reference = torch.tensor([2.,2.,2.],requires_grad=True)
        penalty = run.one_sided(torch,adapted,reference)
        self.assertAlmostEqual(float(penalty),1/3)
        penalty.backward()
        torch.testing.assert_close(adapted.grad,torch.tensor([0.,1/3,0.]))
        self.assertIsNone(reference.grad)
        model = run.spatial.build(torch,8,4,4,2132,'matched_spatial').eval()
        x = torch.randn(4,20,8)
        y = torch.tensor([[.4,.4,.2,.2]]).repeat(4,1)
        ordinary,layers,calls = run.source.post_objective(rt,model,x,None,y)
        total,ll,cc,info = run.protected_objective(rt,model,x,None,y)
        torch.testing.assert_close(info['task'],ordinary,rtol=0,atol=0)
        torch.testing.assert_close(ll,layers,rtol=0,atol=0)
        self.assertEqual(cc,calls)
        self.assertEqual(float(info['protection']),0.)
        torch.testing.assert_close(total,ordinary,rtol=0,atol=0)
        # Deliberately perturbed adapter: verify actual protection gradients,
        # not merely the total task gradient or a mirror of the loss equation.
        with torch.no_grad():
            model.output.weight.copy_(torch.eye(8)*.8)
        active = False
        for xy in (.1,.3,.5,.7):
            model.zero_grad(set_to_none=True)
            y = torch.tensor([[xy,xy,.2,.2]]).repeat(4,1)
            loss,_,_,info = run.protected_objective(rt,model,x,None,y)
            if float(info['protection'])>0:
                info['protection'].backward()
                self.assertGreater(float(model.output.weight.grad.abs().max()),0.)
                active = True
                break
        self.assertTrue(active)
        self.assertTrue(all(p.grad is None for p in rt.net.parameters()))
        native.assert_frozen()

    def test_real_sources_path_aggregation_and_recovery_metrics(self):
        d,p,t = run.prior.frozen.source226(run.prior.frozen.DEFAULT226)
        self.assertEqual(d['training_updates'],2048)
        d207,p207,t207 = run.source.previous.c.source207.source207(run.source.previous.DEFAULT207)
        self.assertTrue(p207['same_source_runtime'])
        self.assertEqual(p207['entries'],p['entries'])
        self.assertEqual(p207['folds'],p['folds'])
        specs = [dict(sequence='a',group='same'),dict(sequence='b',group='same'),dict(sequence='c',group='other')]
        plan = dict(entries=specs,cohort='uav123')
        dummy = {(f,s,a):None for f in (0,1) for s in run.source.SEEDS for a in run.TRAINED}
        rows = []
        for e in specs:
            for a,f,s,m in run.jobs(plan,e,dummy):
                v = 100. if a=='protected' and e['group']=='other' else 0.
                rows.append(dict(**e,arm=a,model_fold=f,seed=s,**{k:v for k in run.METRICS}))
        sm,gm,su,pa,se,ms = run.summarize(rows,plan)
        self.assertEqual(next(r for r in su if r['arm']=='protected')['auc'],50.)
        self.assertAlmostEqual(next(r for r in se if r['arm']=='protected')['auc'],100/3)
        self.assertTrue(all(r['exploratory'] for r in pa))
        self.assertEqual(sum(r['primary'] for r in pa),1)
        with self.assertRaisesRegex(ValueError,'Incomplete'):
            run.summarize(rows[:-1],plan)
        gt = np.tile([0.,0.,10.,10.],(10,1))
        good,bad = gt[1:].copy(),gt[1:].copy()
        bad[:,:2] = 100.
        raw = dict(boxes=np.vstack((bad[:3],good[3:])))
        result = run.trace_metrics(dict(boxes=bad),raw,gt)
        self.assertEqual(result['missed_native_recoveries'],1)
        ri = run.prior.transfer.metrics(raw,raw,gt)['auc']
        self.assertAlmostEqual(result['native_good_auc_contribution']+result['native_other_auc_contribution'],result['auc']-ri)

    def test_complete_retraining_both_cohorts_resume_scope_and_tamper(self):
        native = fixture.make_native()
        rt,torch = native.rt,native.rt.torch
        run.deploy.remove_observers(native)
        groups = [f'uav{i:07d}' for i in range(38)]
        folds = run.source.protocol.split_groups(groups)
        rng = np.random.default_rng(233)
        raw = {}
        for g in groups:
            x = torch.as_tensor(rng.normal(size=(2,20,8)).astype(np.float32))
            with torch.no_grad():
                for b in rt.backbone.blocks[:6]:
                    x = b(x)
            raw[g] = dict(tokens=x.numpy(),frame_id=np.array([1,2]),target=np.tile([.4,.4,.2,.2],(2,1)))
        banks = {(f['fold'],s):{g:raw[g] for g in f['fit']} for f in folds for s in run.source.SEEDS}
        images = rng.normal(size=(3,200,200,3)).astype(np.float32)
        reader = lambda dataset,i:images[i]
        gt = np.tile([60.,60.,20.,20.],(3,1))
        with tempfile.TemporaryDirectory() as td,contextlib.redirect_stdout(io.StringIO()),patch.object(torch.cuda,'_lazy_init',side_effect=AssertionError('No CUDA')):
            base = Path(td)
            devroot = base/'dev'
            devroot.mkdir()
            specs = [dict(sequence=g+'_00000_s',group=g) for g in groups]
            plan = run.old.sealed(dict(schema=run.SCHEMA,cohort='dev',entries=specs,folds=folds,
                code_sha256={},protocol_sha256=run.file_hash(run.PROTOCOL),design=run.DESIGN))
            run.publish_identical(devroot/'manifest.json',plan)
            expected,legacy = {},{}
            # Train independent unchanged Stage226 post controls with the old
            # optimizer implementation, not with Stage233's training routine.
            for fold in folds:
                for s in run.source.SEEDS:
                    bank = banks[fold['fold'],s]
                    refs = {g:np.zeros((4,8),np.float32) for g in bank}
                    with patch.object(run.spatial,'objective',run.source.post_objective):
                        m,sc,_ = run.train_code.fit(base/'legacy',plan,native,bank,refs,fold,s,'matched_spatial',Progress(),{})
                    expected[fold['fold'],s] = sc
                    legacy[fold['fold'],s] = m
            references = {('native',-1,0):run.prior.transfer.audited_reference(native,None,'native',[0,1,2],gt[0],reader,None)}
            for (f,s),m in legacy.items():
                references['baseline',f,s] = run.prior.transfer.audited_reference(native,m,'post',[0,1,2],gt[0],reader,None)
            def historical(config,sources,e,a,f,s,m,verified):
                verified[e['sequence']+a+str(f)+str(s)] = 'fixture_sha'
                return references[a,f,s]
            entries = {e['sequence']:([0,1,2],gt,None,reader,'fixture') for e in specs}
            with patch.object(run,'historical',side_effect=historical):
                run.experiment(devroot,plan,native,banks,expected,{},[],entries,None,dict(cohort='dev'),({},{}))
            d,p = run.verify(devroot)
            self.assertEqual((d['training_runs'],d['new_training_updates'],d['full_trajectories']),(8,2048,190))
            self.assertEqual(len(d['table_sha256']),16)
            models,scope,verified = run.load_models(devroot,p,native,d)
            self.assertEqual(len(models),8)
            for f in folds:
                for s in run.source.SEEDS:
                    self.assertEqual(run.old.model_digest(models[f['fold'],s,'baseline']),expected[f['fold'],s]['state_sha256'])
            fold,s = folds[0],run.source.SEEDS[0]
            bank = banks[fold['fold'],s]
            pr = Progress()
            with patch.object(run,'protected_objective',side_effect=AssertionError('Must reuse model')):
                run.fit(devroot,p,native,bank,fold,s,'protected',expected[fold['fold'],s],pr,{})
            self.assertEqual(pr.reused,256)
            with self.assertRaisesRegex(ValueError,'Fit-bank scope'):
                run.fit(devroot,p,native,dict(bank,held=raw[groups[0]]),fold,s,'protected',expected[fold['fold'],s],Progress(),{})
            wrong = dict(expected[fold['fold'],s],state_sha256='wrong')
            with self.assertRaisesRegex(ValueError,'exactly reproduce'):
                run.fit(devroot,p,native,bank,fold,s,'baseline',wrong,Progress(),{})
            # Resume a completed real NPZ without executing the tracker.
            path = devroot/'evaluation'/f'{specs[0]["sequence"]}__f-1__s0__native.npz'
            meta = run.old.read_sealed(path.with_suffix('.receipt.json'))['metadata']
            with patch.object(run.deploy,'deploy_step',side_effect=AssertionError('Must reuse trace')):
                _,reused = run.old.cache(path,meta,lambda:run.deploy.trace(native,None,'native',[0,1,2],gt[0],reader,None,Progress()))
                self.assertTrue(reused)
            target = base/'uav123'
            target.mkdir()
            specs = [dict(sequence=f'clip{i:03d}',group=f'path{i%91}') for i in range(123)]
            target_plan = run.old.sealed(dict(schema=run.SCHEMA,cohort='uav123',entries=specs,folds=folds,
                code_sha256={},protocol_sha256=run.file_hash(run.PROTOCOL),design=run.DESIGN))
            run.publish_identical(target/'manifest.json',target_plan)
            entries = {e['sequence']:([0,1,2],gt,None,reader,'fixture') for e in specs}
            frozen = {k:run.old.model_digest(m) for k,m in models.items()}
            with patch.object(run,'historical',side_effect=historical),patch.object(run,'fit',side_effect=AssertionError('Target must not train')):
                run.experiment(target,target_plan,native,{}, {},models,scope,entries,None,dict(cohort='uav123'),({},{}))
            dt,pt = run.verify(target)
            self.assertEqual((dt['training_runs'],dt['new_training_updates'],dt['full_trajectories']),(0,0,1107))
            self.assertTrue(dt['exploratory'])
            self.assertEqual(frozen,{k:run.old.model_digest(m) for k,m in models.items()})
            for name in ('training','fit_pool','source_support'):
                self.assertEqual(len((target/f'stage233_{name}.csv').read_text().splitlines()),1)
            with (target/'stage233_source_replay.csv').open(newline='') as h:
                self.assertEqual(len(list(csv.DictReader(h))),615)
            native.assert_frozen()
            run.deploy.assert_no_hooks(rt)
            # Both table integrity and dev model-file binding are enforced.
            (target/'stage233_summary.csv').write_text('tampered')
            with self.assertRaisesRegex(ValueError,'Changed Stage233 artifact'):
                run.verify(target)
            badmodel = run.model_path(devroot,0,run.source.SEEDS[0],'protected')
            badmodel.write_bytes(badmodel.read_bytes()+b'x')
            with self.assertRaisesRegex(ValueError,'not bound'):
                run.load_models(devroot,p,native,d)


if __name__=='__main__':
    unittest.main()
