"""Real CPU CENTER gradient paths, matched training, fixed-state readout and seals."""
import contextlib
import io
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch
import unittest
import numpy as np
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'tools'),str(Path(__file__).resolve().parents[1]/'tracking')]
import stage223_quality_experiment as run
import test_stage206_spatial_adaptation as fixture


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch=torch;torch.set_num_threads(1)
        fixture.TorchTests.setUpClass()

    def test_reviewed_evidence_and_hardware_identity(self):
        d,p=run.reviewed222();self.assertEqual(len(d['primary']),4);self.assertEqual(len(p['entries']),38)
        _,p208,_=run.reference.source208(run.REPO/'docs/experiments/06_sgla_uav_tracking/results/stage208_results_20261126T095430Z_1911332.txt')
        import copy
        actual=copy.deepcopy(p208['runtime']);actual['gpu_uuid']='test-new-card'
        result=run.runtime_binding(p208['runtime'],actual);self.assertEqual(len(result['declared_differences']),1)
        with self.assertRaises(ValueError):run.runtime_binding(p208['runtime'],actual,p208['runtime'])
        actual['tracker']['device']='NVIDIA L40'
        with self.assertRaises(ValueError):run.runtime_binding(p208['runtime'],actual)

    def test_quality_gradient_path_zero_identity_and_detached_targets(self):
        torch=self.torch;native=fixture.TorchTests().native();rt=native.rt
        tokens=torch.randn(2,20,8);scores=torch.rand(2,1,4,4)*.8+.1
        for arm in run.ARMS:
            m=run.model_code.build(torch,8,4,4,2132,arm)
            self.assertTrue(torch.equal(m.adapter.adapt(tokens),tokens))
            self.assertTrue(torch.equal(m.score(tokens[:,4:].transpose(1,2).reshape(2,8,4,4),scores),scores))
            with torch.no_grad():m.quality.weight.fill_(.1)
            features=m.adapter.adapt(tokens)[:,4:].transpose(1,2).reshape(2,8,4,4)
            quality=(m.score(features,scores)-.3).square().mean()
            grad=run.model_code.quality_adapter_gradient(torch,quality,m)
            self.assertGreater(grad,0) if arm=='joint' else self.assertEqual(grad,0)
        # Changing GT cannot change inference: it is not an input to score or candidate.
        native.assert_frozen()

    def test_full_cpu_training_readout_resume_and_tamper(self):
        torch=self.torch;native=fixture.TorchTests().native();rt=native.rt;rng=np.random.default_rng(223)
        groups=list('abcd');folds=[dict(fold=0,fit=groups[:2],held=groups[2:]),dict(fold=1,fit=groups[2:],held=groups[:2])]
        bank={}
        for g in groups:
            tokens=rng.normal(size=(2,20,8)).astype(np.float32);parent=np.tile([40.,40.,30.,30.],(2,1));gt=np.tile([40.,40.,20.,20.],(2,1))
            boxes=[];layers=[]
            with torch.no_grad():
                for tok,p in zip(tokens,parent):
                    x=torch.tensor(tok[None]);layer=int(run.model_code.spatial.chosen(rt,x)[0]);out=rt.candidate(x,layer)
                    grid=run.base.previous.common.old.dense_image_boxes(out['size_map'][0].numpy(),out['offset_map'][0].numpy(),p,4.,256,[200,200])
                    cell=int(out['score_map'].flatten().argmax());boxes.append(grid[cell]);layers.append(layer)
            bank[g]=dict(tokens=tokens,frame_id=np.array([1,2]),target=np.stack([run.old.executed_crop_roi(t,p,4.,256) for t,p in zip(gt,parent)]),
                         parent=parent,factor=np.full(2,4.),image_hw=np.full((2,2),200),truth=gt,native_box=np.array(boxes),native_layer=np.array(layers))
        conditions={(f['fold'],s):{'own_pair':{g:bank[g] for g in f['fit']}} for f in folds for s in (2132,2133)}
        t208=dict(scope_summary=[dict(fold=str(f['fold']),seed=str(s),training_condition='own_pair',arm='matched_spatial',state_sha256='fixture-control') for f in folds for s in (2132,2133)])
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(temp);plan=run.old.sealed(dict(schema=run.SCHEMA,folds=folds,runtime={'tracker':{'device':'cpu'}},code_sha256={},protocol_sha256=run.file_hash(run.PROTOCOL)))
            run.publish_identical(root/'manifest.json',plan)
            with patch.object(torch.cuda,'_lazy_init',side_effect=AssertionError('No CUDA')):run.experiment(root,plan,native,bank,conditions,t208)
            d=run.old.read_sealed(root/'stage223_decision.json');self.assertEqual(d['new_training_updates'],3072);self.assertEqual(len(d['primary']),1)
            self.assertEqual(len(d['table_sha256']),8)
            progress=run.OverallProgress('reuse',256)
            _,scope,history=run.train(root,plan,native,conditions[0,2132]['own_pair'],folds[0],2132,'detached',progress,{})
            self.assertEqual(progress.reused,256);self.assertEqual(scope['quality_adapter_gradient_max'],0)
            with self.assertRaises(ValueError):run.train(root,plan,native,bank,folds[0],2132,'joint',progress,{})
            native.assert_frozen()
            (root/'stage223_cells.csv').write_text('changed')
            with self.assertRaises(ValueError):run.verify(root)


if __name__=='__main__':unittest.main()
