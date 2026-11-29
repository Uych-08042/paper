"""Matched training, real small CENTER, independent CPU workers and source isolation."""
import contextlib
import copy
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'tools'),str(Path(__file__).resolve().parents[1]/'tracking')]
import stage226_adapter_placement as run
import test_stage210_recovery_audit as f


class Progress:
    reused=0
    def advance(self,*a,**kw):pass


def cpu_worker(config,sequences,phase,worker,channel):
    try:
        root=Path(config['root']);plan=run.old.read_sealed(root/'manifest.json');native=f.make_native()
        models=run.load_models(root,plan,native);entries=f.fixture_entries(root,plan['entries'],config['truths']);progress=run.runtime.WorkerProgress(channel,worker)
        for seq in sequences:run.evaluate(root,plan,native,models,next(e for e in plan['entries'] if e['sequence']==seq),entries[seq],None,progress,phase)
        progress.flush();channel.put(('complete',worker,0,0))
    except BaseException:
        import traceback
        channel.put(('error',worker,traceback.format_exc(),0));raise


class Tests(unittest.TestCase):
    def test_source_and_pair_masks(self):
        d,p=run.source225(run.DEFAULT225);self.assertEqual(d['full_evaluation_trajectories'],342)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'bad.txt';path.write_bytes(run.DEFAULT225.read_bytes()+b'x')
            with self.assertRaises(ValueError):run.source225(path)
        raw={'g':dict(frame_id=np.array([1,2]),tokens=np.zeros((2,20,8)),target=np.zeros((2,4))),'held':dict(frame_id=np.array([1]))}
        fold=dict(fold=0,fit=['g'],held=['held']);sampling=[dict(fold=0,seed=2132,group='g',frame=i,paired=str(i==2)) for i in (1,2)]
        bank,_=run.pair_bank(raw,fold,2132,sampling);self.assertEqual(list(bank),['g']);np.testing.assert_array_equal(bank['g']['frame_id'],[2])
        sampling[1]['paired']='False'
        with self.assertRaisesRegex(ValueError,'Empty'):run.pair_bank(raw,fold,2132,sampling)

    def test_zero_identity_gradient_and_actual_counts(self):
        native=f.make_native();rt=native.rt;torch=rt.torch;m=run.spatial.build(torch,8,4,4,2132,'matched_spatial').eval()
        files=['0','1','2'];images=np.random.default_rng(226).normal(size=(3,20,8)).astype(np.float32);reader=lambda d,n:images[int(n)];initial=[20.,20.,20.,20.]
        raw=run.trace(native,None,'native',files,initial,reader,None,Progress())
        for pos in run.POSITIONS:
            v=run.trace(native,m,pos,files,initial,reader,None,Progress());run.audit(v,initial,2,pos)
            np.testing.assert_array_equal(v['boxes'],raw['boxes']);np.testing.assert_array_equal(v['parent'],raw['parent'])
            self.assertEqual(int(v['block_calls'][0].sum()),8 if pos=='pre' else 7)
        x=torch.randn(4,20,8);target=torch.tensor([[.4,.4,.2,.2]]).repeat(4,1)
        before=run.old.model_digest(rt.net)
        loss,_,_=run.post_objective(rt,m,x,None,target);loss.backward()
        self.assertGreater(float(m.output.weight.grad.abs().max()),0.)
        self.assertTrue(all(p.grad is None for p in rt.net.parameters()));self.assertEqual(before,run.old.model_digest(rt.net))
        # Expected formula really adapts the frozen block output, before recover/norm.
        with torch.no_grad():m.output.weight.copy_(torch.eye(8)*.1)
        with patch.object(native,'step',side_effect=RuntimeError('interrupted')):
            with self.assertRaises(RuntimeError):run.trace(native,m,'post',files,initial,reader,None,Progress())
        self.assertTrue(all(len(b._forward_hooks)==0 for b in rt.backbone.blocks));self.assertEqual(len(rt.net.box_head._forward_hooks),0)
        bad={k:v.copy() for k,v in v.items()};bad['block_calls'][0,8]+=1
        with self.assertRaises(AssertionError):run.audit(bad,initial,2,'post')

    def test_complete_training_cpu_spawn_resume_and_tamper(self):
        native=f.make_native();rt=native.rt;torch=rt.torch;groups=[f'uav{i:07d}' for i in range(38)];folds=run.protocol.split_groups(groups)
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(temp);(root/'fixture').mkdir();specs=[];truths={};raw={};rng=np.random.default_rng(226)
            for g in groups:
                seq=g+'_00000_s';specs.append(dict(group=g,sequence=seq));images=rng.normal(size=(3,20,8)).astype(np.float32)
                np.save(root/'fixture'/(seq+'.npy'),images);truths[seq]=np.tile([20.,20.,20.,20.],(3,1)).tolist()
                x=torch.as_tensor(images[1:])
                with torch.no_grad():
                    for b in rt.backbone.blocks[:6]:x=b(x)
                raw[g]=dict(tokens=x.numpy(),frame_id=np.array([1,2]),target=np.tile([.4,.4,.2,.2],(2,1)))
            entries=f.fixture_entries(root,specs,truths)
            plan=run.old.sealed(dict(schema=run.SCHEMA,entries=specs,folds=folds,workers=2,code_sha256={},protocol_sha256=run.file_hash(run.PROTOCOL),design=dict(noninferiority_margin_auc=.1)))
            run.publish_identical(root/'manifest.json',plan);config=dict(root=str(root),truths=truths)
            banks={(fold['fold'],s):{g:raw[g] for g in fold['fit']} for fold in folds for s in run.SEEDS}
            expected=dict(models={},scope={});history={}
            # Independent legacy training must match the new pre arm exactly.
            for fold in folds:
                for s in run.SEEDS:
                    bank=banks[fold['fold'],s];refs={g:np.zeros((4,8),np.float32) for g in bank}
                    m,scope,_=run.train_code.fit(root/'legacy',plan,native,bank,refs,fold,s,'matched_spatial',Progress(),{})
                    expected['models'][fold['fold'],s,'pre']=m;expected['scope'][fold['fold'],s]=scope
            for spec in specs:
                files,gt,_,reader,_=entries[spec['sequence']];fold=next(f['fold'] for f in folds if spec['group'] in f['held'])
                history[spec['sequence']]={('native',0):run.trace(native,None,'native',files,gt[0],reader,None,Progress())}
                for s in run.SEEDS:history[spec['sequence']]['pre',s]=run.trace(native,expected['models'][fold,s,'pre'],'pre',files,gt[0],reader,None,Progress())
            actual=run.runtime.run_workers
            def workers(config,seqs,phase,n,progress,target=None):return actual(config,seqs,phase,n,progress,target=cpu_worker)
            def historical(config,source,spec,models,verified):return history[spec['sequence']]
            with patch.object(run.runtime,'run_workers',side_effect=workers),patch.object(run,'historical',side_effect=historical):
                run.experiment(root,plan,native,banks,expected,entries,None,config,({},{}))
            d=run.old.read_sealed(root/'stage226_decision.json');self.assertEqual((d['training_runs'],d['training_updates'],d['full_trajectories']),(8,2048,190))
            self.assertEqual(len(d['table_sha256']),15);self.assertEqual(len(d['primary']),1)
            models=run.load_models(root,plan,native)
            with patch.object(native,'step',side_effect=AssertionError('Must reuse trace')):
                run.evaluate(root,plan,native,models,specs[0],entries[specs[0]['sequence']],None,Progress(),'full')
            fold=folds[0];s=2132;bank=banks[0,s];pro=Progress()
            with patch.object(run.spatial,'objective',side_effect=AssertionError('Must reuse training')):
                run.fit(root,plan,native,bank,fold,s,'post',expected['scope'][0,s],pro,{})
            self.assertEqual(pro.reused,256)
            # Held labels/features cannot enter an actual fit update; fit only takes fit-bank keys.
            self.assertTrue(all(g in fold['fit'] for g in bank));native.assert_frozen()
            (root/'stage226_policy_summary.csv').write_text('tampered')
            with self.assertRaises(ValueError):run.verify(root)


if __name__=='__main__':unittest.main()
