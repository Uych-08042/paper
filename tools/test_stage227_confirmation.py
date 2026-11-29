"""Offline frozen confirmation: real small CENTER, source binding and CPU spawn."""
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
import stage227_confirmation as run
import test_stage210_recovery_audit as fixture


class Progress:
    reused=0
    def advance(self,*a,**kw):pass


def models_for(native):
    result={};rt=native.rt
    for f in (0,1):
        for s in run.SEEDS:
            for pos in run.source.POSITIONS:
                m=run.source.spatial.build(rt.torch,8,4,4,s,'matched_spatial').eval()
                with rt.torch.no_grad():m.output.weight.copy_(rt.torch.eye(8)*(.05+.01*f if pos=='pre' else .10+.01*f))
                result[f,s,pos]=m.requires_grad_(False)
    return result


def cpu_worker(config,sequences,phase,worker,channel):
    try:
        root=Path(config['root']);plan=run.old.read_sealed(root/'manifest.json');native=fixture.make_native();models=models_for(native)
        entries=fixture.fixture_entries(root,plan['entries'],config['truths']);progress=run.runtime.WorkerProgress(channel,worker)
        for seq in sequences:run.evaluate(root,plan,native,models,next(e for e in plan['entries'] if e['sequence']==seq),entries[seq],None,progress,phase)
        progress.flush();channel.put(('complete',worker,0,0))
    except BaseException:
        import traceback
        channel.put(('error',worker,traceback.format_exc(),0));raise


class Tests(unittest.TestCase):
    def test_reviewed_source_roster_and_exposure_records(self):
        d,p,t=run.source226(run.DEFAULT226);r=run.read_roster(run.ROSTER,p['entries'])
        self.assertEqual(len(r['sequences']),28);self.assertEqual(len(t),15)
        self.assertFalse({e['group'] for e in p['entries']}&{e['source_group_proxy'] for e in r['sequences']})
        with self.assertRaises(ValueError):run.read_roster(run.ROSTER,p['entries']+[dict(group=r['sequences'][0]['source_group_proxy'])])
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'ledger/exposure.json';root=Path(temp)/'run'
            a=run.record_exposure(path,'fixed-design',root);before=path.read_bytes()
            self.assertEqual(run.record_exposure(path,'fixed-design',root),a);self.assertEqual(path.read_bytes(),before)
            with self.assertRaisesRegex(ValueError,'already enabled'):run.record_exposure(path,'changed-design',root)
            bad=Path(temp)/'bad.txt';bad.write_bytes(run.DEFAULT226.read_bytes()+b'x')
            with self.assertRaises(ValueError):run.source226(bad)

    def test_confirmation_input_freeze_and_pixel_tamper(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'annotations').mkdir();seq='uav9000000_00000_s';folder=root/'sequences'/seq;folder.mkdir(parents=True)
            for i in (1,2):(folder/f'{i:07d}.jpg').write_bytes(b'fixture pixels '+str(i).encode())
            (root/'annotations'/(seq+'.txt')).write_text('1,2,3,4\n2,3,3,4\n')
            inv=[dict(sequence=seq,source_group_proxy='uav9000000',frames=2,first_image=1,last_image=2)]
            roster=dict(sequences=inv,inventory_fingerprint=run.fingerprint(inv),excluded_groups_by_source={'development':[]})
            with patch.object(run.roster_code,'inventory',return_value=inv),patch.object(run.roster_code,'roster',return_value=inv):
                specs=run.prepare_entries(root,roster,Progress())
            entries,ds=run.load_entries(dict(dataset=str(root)),dict(entries=specs))
            files,truth,_,reader,_=entries[seq]
            with patch.object(run,'read_rgb',return_value=np.zeros((8,8,3),np.uint8)):
                self.assertEqual(reader(ds,files[0]).shape,(8,8,3))
                (folder/'0000001.jpg').write_bytes(b'changed pixels')
                with self.assertRaisesRegex(ValueError,'Changed source pixels'):reader(ds,files[0])
            (root/'annotations'/(seq+'.txt')).write_text('9,2,3,4\n2,3,3,4\n')
            with self.assertRaisesRegex(ValueError,'Changed confirmation labels'):run.load_entries(dict(dataset=str(root)),dict(entries=specs))

    def test_frozen_eight_model_binding_and_tamper(self):
        native=fixture.make_native();models=models_for(native);torch=native.rt.torch
        folds=[dict(fold=0,fit=['dev_a'],held=['dev_b']),dict(fold=1,fit=['dev_b'],held=['dev_a'])]
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);p=run.old.sealed(dict(folds=folds));artifacts={};scope=[]
            for (f,s,pos),m in models.items():
                fold=folds[f];rel=f'{pos}/training/f{f}__s{s}__matched_spatial.pt'
                meta=dict(plan_fingerprint=p['fingerprint'],fold=f,seed=s,arm='matched_spatial',updates=256,fit=fold['fit'],held=fold['held'])
                sr=dict(fold=f,seed=s,arm='matched_spatial',fit_groups='|'.join(fold['fit']),held_groups='|'.join(fold['held']),state_sha256=run.old.model_digest(m))
                run.old.save_model(torch,root/rel,dict(state=m.state_dict(),scope=sr),meta);run.old.record(root,root/rel,artifacts)
                scope.append(dict(position=pos,**{k:str(v) for k,v in sr.items()}))
            d=run.old.sealed(dict(artifact_sha256=artifacts));run.publish_identical(root/'manifest.json',p);run.publish_identical(root/'stage226_decision.json',d)
            loaded,ss,verified=run.load_bound_models(dict(source226=str(root)),native,(d,p,dict(scope=scope)))
            self.assertEqual((len(loaded),len(ss),len(verified)),(8,8,16))
            self.assertTrue(all(not q.requires_grad for m in loaded.values() for q in m.parameters()))
            first=root/'pre/training/f0__s2132__matched_spatial.pt';first.write_bytes(first.read_bytes()+b'x')
            with self.assertRaises(ValueError):run.load_bound_models(dict(source226=str(root)),native,(d,p,dict(scope=scope)))

    def test_full_offline_cpu_spawn_confirmation_and_resume(self):
        import torch
        native=fixture.make_native();models=models_for(native)
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
            root=Path(temp);(root/'fixture').mkdir();specs=[];truths={};rng=np.random.default_rng(227)
            for i in range(28):
                g=f'uav{9000000+i:07d}';seq=g+'_00000_s'
                specs.append(dict(group=g,sequence=seq,frames=[{}, {}, {}],annotation_sha256='fixture'))
                np.save(root/'fixture'/(seq+'.npy'),rng.normal(size=(3,20,8)).astype(np.float32));truths[seq]=np.tile([20.,20.,20.,20.],(3,1)).tolist()
            entries=fixture.fixture_entries(root,specs,truths);runtime=dict(tracker=dict(device='NVIDIA L20'),gpu_uuid='fixture')
            plan=run.old.sealed(dict(schema=run.SCHEMA,entries=specs,workers=2,code_sha256={},protocol_sha256=run.file_hash(run.PROTOCOL),
                runtime=runtime,runtime_binding=run.source.previous.hardware.bind_runtime(runtime,runtime),design=dict(noninferiority_margin_auc=.1)))
            run.publish_identical(root/'manifest.json',plan);config=dict(root=str(root),truths=truths)
            scope=[dict(position=pos,model_fold=f,seed=s,state_sha256=run.old.model_digest(m),new_training_updates=0) for (f,s,pos),m in models.items()]
            sf=sum(min(4,len(entries[e['sequence']][0])-1) for e in specs[:2]);frames=sum(len(v[0])-1 for v in entries.values())
            progress=run.OverallProgress('CPU-confirmation',2+18*sf+9*frames+1)
            actual=run.runtime.run_workers
            def workers(config,sequences,phase,n,progress,target=None):return actual(config,sequences,phase,n,progress,target=cpu_worker)
            with patch.object(run.runtime,'run_workers',side_effect=workers),patch.object(torch.optim.AdamW,'__init__',side_effect=AssertionError('No training')):
                run.experiment(root,plan,native,models,scope,entries,None,config,progress)
            d=run.old.read_sealed(root/'stage227_decision.json')
            self.assertEqual((d['source_groups'],d['model_count'],d['full_trajectories'],d['new_training_updates']),(28,8,252,0));self.assertEqual(len(d['table_sha256']),13)
            self.assertEqual(progress.done,progress.total)
            with patch.object(native,'step',side_effect=AssertionError('Must reuse complete prediction')):
                run.evaluate(root,plan,native,models,specs[0],entries[specs[0]['sequence']],None,Progress(),'full')
            (root/'stage227_policy_summary.csv').write_text('tampered')
            with self.assertRaises(ValueError):run.verify(root)

    def test_four_models_average_within_source_and_missing_model_rejected(self):
        rows=[]
        for g,base in (('short',10.),('long',30.)):
            for pos in run.ARMS:
                keys=[(-1,0)] if pos=='native' else [(f,s) for f in (0,1) for s in run.SEEDS]
                for f,s in keys:
                    r=dict(group=g,arm=pos,model_fold=f,seed=s,introduced_failure=False,introduced_pre_failure=False,**{m:0. for m in run.METRICS})
                    r['auc']=base+(0 if pos=='native' else (1 if pos=='pre' else 2))+(0 if pos=='native' else f+.1*(s==2133))
                    rows.append(r)
        groups,summary,paired,models=run.summarize(rows)
        self.assertEqual(len(groups),6);self.assertEqual(len(models),9)
        primary=next(r for r in paired if r['primary']);self.assertAlmostEqual(primary['mean_delta'],2.55);self.assertEqual(primary['videos'],2)
        with self.assertRaisesRegex(ValueError,'Incomplete four-model'):run.summarize(rows[:-1])


if __name__=='__main__':unittest.main()
