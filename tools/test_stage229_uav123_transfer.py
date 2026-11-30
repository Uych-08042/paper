"""Frozen UAV123 roster, source aggregation, real CENTER rollout and resume."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'tools'),str(Path(__file__).resolve().parents[1]/'tracking')]
import stage229_uav123_transfer as run
import test_stage228_deployment_cost as fixture


class Progress:
    reused=0
    def advance(self,*a,**kw):pass


class Tests(unittest.TestCase):
    def test_real_roster_and_inputs(self):
        rr=run.roster();self.assertEqual(len(rr),123);self.assertEqual(len({r['path'] for r in rr}),91)
        self.assertEqual(sum(r['endFrame']-r['startFrame']+1 for r in rr),112578)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'frames').mkdir()
            for i in range(1,4):(root/'frames'/f'{i:02d}.jpg').write_bytes(str(i).encode())
            ann=root/'truth.txt';ann.write_text('0,0,10,10\nnan,nan,nan,nan\n1,1,10,10\n')
            spec=dict(name='clip',path='frames',anno_path='truth.txt',startFrame=1,endFrame=3,nz=2,ext='jpg')
            e=run.prepare(root,[spec],Progress())[0];self.assertEqual(e['invalid_gt_frames'],1)
            files,gt,reader=run.load_entry(root,e)
            (root/'frames/02.jpg').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'Changed UAV123 image'):reader(root,files[1])
            ann.write_text('changed')
            with self.assertRaisesRegex(ValueError,'Changed UAV123 labels'):run.load_entry(root,e)

    def test_invalid_gt_auc_and_group_unit(self):
        good=np.array([[0.,0.,10.,10.],[0.,0.,10.,10.]])
        gt=np.vstack(([0.,0.,10.,10.],good));gt[2]=np.nan
        m=run.metrics(dict(boxes=good),dict(boxes=good),gt)
        self.assertAlmostEqual(m['auc'],100*10/21)
        self.assertEqual(m['mean_valid_iou'],1.)
        entries=[dict(sequence='a',group='shared'),dict(sequence='b',group='shared'),dict(sequence='c',group='other')]
        rows=[]
        for e in entries:
            for pos,f,s,m in run.frozen.jobs({(f,s,p):None for f in (0,1) for s in run.source.SEEDS for p in ('pre','post')}):
                value=100. if e['group']=='other' and pos=='post' else 0.
                rows.append(dict(**e,arm=pos,model_fold=f,seed=s,**{k:value for k in run.METRICS}))
        sm,gr,su,pa,se,mo=run.summarize(rows,entries)
        self.assertEqual(next(r for r in su if r['arm']=='post')['auc'],50.)
        self.assertAlmostEqual(next(r for r in se if r['arm']=='post')['auc'],100/3)
        with self.assertRaisesRegex(ValueError,'Incomplete'):run.summarize(rows[:-1],entries)

    def test_full_123_sequence_1107_rollout_smoke_resume_and_tamper(self):
        native=fixture.make_native();rt=native.rt;torch=rt.torch
        models={(f,s,p):fixture.adapter(native,s) for f in (0,1) for s in run.source.SEEDS for p in ('pre','post')}
        run.deploy.remove_observers(native)
        images=np.random.default_rng(229).normal(size=(3,200,200,3)).astype(np.float32)
        reader=lambda d,i:images[i];gt=np.tile([60.,60.,20.,20.],(3,1))
        entries=[dict(sequence=f'clip{i:03d}',group=f'path{i%91}',frames=[0,1,2],invalid_gt_frames=0,annotation_sha256='fixture') for i in range(123)]
        scope=[dict(model_fold=f,seed=s,position=p,new_training_updates=0) for f,s,p in models]
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp);plan=run.old.sealed(dict(schema=run.SCHEMA,entries=entries,code_sha256={},protocol_sha256=run.file_hash(run.PROTOCOL)))
            run.publish_identical(root/'manifest.json',plan)
            progress=run.OverallProgress('CPU229',9*2*123+9*2*2+1)
            before=run.old.model_digest(rt.net)
            with patch.object(run,'load_entry',return_value=([0,1,2],gt,reader)):
                run.experiment(root,plan,native,models,scope,None,progress)
            decision=run.old.read_sealed(root/'stage229_decision.json')
            self.assertEqual(decision['full_trajectories'],1107)
            self.assertEqual(len(decision['table_sha256']),11)
            self.assertEqual(run.old.model_digest(rt.net),before)
            run.deploy.assert_no_hooks(rt)
            e=entries[0];path=run.frozen.path_for(root,'evaluation',e['sequence'],'native',-1,0)
            meta=run.frozen.meta_for(plan,e['sequence'],'native',-1,0,None,'full')
            with patch.object(run.deploy,'deploy_step',side_effect=AssertionError('Must reuse')):
                value,reused=run.old.cache(path,meta,lambda:run.deploy.trace(native,None,'native',[0,1,2],gt[0],reader,None,Progress()))
                self.assertTrue(reused)
            (root/'stage229_summary.csv').write_text('changed')
            with self.assertRaisesRegex(ValueError,'Changed artifact'):run.verify(root)


if __name__=='__main__':unittest.main()
