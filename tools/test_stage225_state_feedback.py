"""Actual small CENTER / frozen adapter CPU integration, no server-gain claims."""
import contextlib
import copy
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parents[1]/'tools'),str(Path(__file__).resolve().parents[1]/'tracking')]
import stage225_state_feedback as run
import test_stage210_recovery_audit as fixture


class Progress:
    reused = 0
    def advance(self,*a,**kw):pass


def models_for(native,folds):
    models = {}
    for fold in folds:
        for seed in run.c.SEEDS:
            for origin,amount in (('native_pair',.05),('own_pair',.1)):
                m = run.c.source207.spatial.build(native.rt.torch,8,4,4,seed,'matched_spatial').eval()
                with native.rt.torch.no_grad():m.output.weight.copy_(native.rt.torch.eye(8)*amount)
                models[fold['fold'],seed,origin] = m.requires_grad_(False)
    return models


def cpu_worker(config,sequences,phase,worker,channel):
    try:
        root = Path(config['root']);plan = run.old.read_sealed(root/'manifest.json');native = fixture.make_native()
        models = models_for(native,plan['folds']);entries = fixture.fixture_entries(root,plan['entries'],config['truths'])
        progress = run.runtime.WorkerProgress(channel,worker)
        for seq in sequences:
            spec = next(e for e in plan['entries'] if e['sequence']==seq)
            run.evaluate_video(root,plan,native,models,spec,entries[seq],None,progress,phase)
        progress.flush();channel.put(('complete',worker,0,0))
    except BaseException:
        import traceback
        channel.put(('error',worker,traceback.format_exc(),0));raise


class Tests(unittest.TestCase):
    def test_reviewed_sources_and_tamper(self):
        d207,p207,t207 = run.c.source207.source207(run.DEFAULT207)
        d208,p208,t208 = run.c.source208.source208(run.DEFAULT208)
        d212,p212,t212 = run.c.source212(run.DEFAULT212)
        self.assertEqual(d212['fingerprint'],run.c.SOURCE212)
        self.assertEqual(p207['folds'],p208['folds']);self.assertEqual(p208['entries'],p212['entries'])
        self.assertEqual(len(t207['scope_summary']),12)
        for f in p208['folds']:
            for s in run.c.SEEDS:
                for o in run.c.ORIGINS:
                    a = next(r for r in t208['scope_summary'] if int(r['fold'])==f['fold'] and int(r['seed'])==s and r['training_condition']==o and r['arm']=='matched_spatial')
                    b = next(r for r in t207['scope_summary'] if int(r['fold'])==f['fold'] and int(r['seed'])==s and r['training_condition']==o)
                    self.assertEqual(a['state_sha256'],b['state_sha256'])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'bad.txt';path.write_bytes(run.DEFAULT212.read_bytes()+b'x')
            with self.assertRaises(ValueError):run.c.source212(path)

    def test_bound_model_loading_scope_and_tamper(self):
        native = fixture.make_native();folds = run.c.protocol.split_groups([f'uav{i:07d}' for i in range(38)])
        torch = native.rt.torch;models = models_for(native,folds)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp);p = run.old.sealed(dict(folds=folds));rows = [];rows207 = [];artifacts = {}
            for f in folds:
                for s in run.c.SEEDS:
                    for o in run.c.ORIGINS:
                        m = models[f['fold'],s,o];scope = dict(fold=f['fold'],seed=s,arm='matched_spatial',state_sha256=run.old.model_digest(m),trainable_parameters=sum(v.numel() for v in m.parameters()),
                            initial_sha256='same',draws_sha256='draws')
                        rel = f"conditions/{o}/training/f{f['fold']}__s{s}__matched_spatial.pt"
                        meta = dict(plan_fingerprint=run.runtime.training_plan(p,o)['fingerprint'],fold=f['fold'],seed=s,arm='matched_spatial',updates=256,
                            fit=f['fit'],held=f['held'],initial_sha256='same',draws_sha256='draws')
                        run.old.save_model(torch,root/rel,dict(state=m.state_dict(),scope=scope),meta);run.old.record(root,root/rel,artifacts)
                        row = dict(training_condition=o,**scope)
                        rows.append(row);rows207.append(dict(row))
            sources = {208:(dict(artifact_sha256=artifacts),p,dict(scope_summary=rows)),207:({}, {},dict(scope_summary=rows207))}
            loaded,scope = run.load_models(dict(source208=str(root)),native,sources,{})
            self.assertEqual(len(loaded),8);self.assertEqual(len(scope),8)
            self.assertTrue(all(not v.requires_grad for m in loaded.values() for v in m.parameters()))
            bad = copy.deepcopy(sources);bad[207][2]['scope_summary'][0]['state_sha256']='wrong'
            with self.assertRaisesRegex(ValueError,'Stage-207'):run.load_models(dict(source208=str(root)),native,bad,{})
            first = root/next(n for n in artifacts if n.endswith('.pt'));first.write_bytes(first.read_bytes()+b'x')
            with self.assertRaisesRegex(ValueError,'changed provider artifact'):run.load_models(dict(source208=str(root)),native,sources,{})

    def test_dual_state_chain_single_bridge_gt_isolation_and_cleanup(self):
        native = fixture.make_native();models = models_for(native,[dict(fold=0)])
        images = np.random.default_rng(225).normal(size=(4,20,8)).astype(np.float32)
        files = [str(i) for i in range(4)];reader = lambda dataset,name:images[int(name)];initial = [2.,2.,1.,1.]
        baseline = run.runtime.previous.trace(native,None,None,files,initial,reader,None,Progress());values = {('native',0):baseline};refs = {('native',0):baseline}
        for s in run.c.SEEDS:
            for o in run.c.ORIGINS:
                m = models[0,s,o]
                refs[o+'__mm',s] = run.runtime.previous.trace(native,m,None,files,initial,reader,None,Progress())
                for mode in run.c.MODES:
                    v = run.dual.dual_trace(native,m,mode,files,initial,reader,None,Progress());run.c.state.audit(v,initial,3,mode);values[o+'__'+mode,s] = v
                if o=='own_pair':refs[o+'__nn',s] = values[o+'__nn',s]
        self.assertEqual(len(run.bridge_sources(values,refs,'seq','test')),7)
        self.assertEqual(len(run.check_controls(values,'seq','test')),4)
        self.assertTrue(all(len(b._forward_hooks)==0 for b in native.rt.backbone.blocks));self.assertEqual(len(native.rt.net.box_head._forward_hooks),0)
        bad = copy.deepcopy(values);bad['native_pair__nn',2132]['parent'][1,0]+=.1
        with self.assertRaises(AssertionError):run.check_controls(bad,'seq','test')
        # No GT argument exists on the trace path except the first-frame box.
        again = run.dual.dual_trace(native,models[0,2132,'native_pair'],'nn',files,initial,reader,None,Progress())
        run.hardware.bridge(again,values['native_pair__nn',2132])
        # An exception must release all dual-readout hooks.
        with patch.object(native,'step',side_effect=RuntimeError('interrupted')):
            with self.assertRaises(RuntimeError):run.dual.dual_trace(native,models[0,2132,'native_pair'],'nn',files,initial,reader,None,Progress())
        self.assertTrue(all(len(b._forward_hooks)==0 for b in native.rt.backbone.blocks))

    def test_full_cpu_spawn_pipeline_resume_statistics_and_tamper(self):
        import torch
        native = fixture.make_native();groups = [f'uav{i:07d}' for i in range(38)];folds = run.c.protocol.split_groups(groups);models = models_for(native,folds)
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp);(root/'fixture').mkdir();specs = [];truths = {};rng = np.random.default_rng(225)
            for g in groups:
                seq = g+'_00000_s';specs.append(dict(group=g,sequence=seq))
                np.save(root/'fixture'/(seq+'.npy'),rng.normal(size=(3,20,8)).astype(np.float32));truths[seq] = np.tile([2.,2.,1.,1.],(3,1)).tolist()
            entries = fixture.fixture_entries(root,specs,truths)
            runtime = dict(tracker=dict(device='NVIDIA L20'),gpu_uuid='fixture')
            plan = run.old.sealed(dict(schema=run.c.SCHEMA,entries=specs,folds=folds,workers=2,code_sha256={},protocol_sha256=run.file_hash(run.PROTOCOL),runtime=runtime,
                runtime_binding=run.hardware.bind_runtime(runtime,runtime)))
            run.publish_identical(root/'manifest.json',plan);config = dict(root=str(root),truths=truths)
            expected = {}
            for spec in specs:
                seq = spec['sequence'];files,gt,_,reader,_ = entries[seq];f = next(f['fold'] for f in folds if spec['group'] in f['held'])
                vv = {('native',0):run.runtime.previous.trace(native,None,None,files,gt[0],reader,None,Progress())}
                for s in run.c.SEEDS:
                    for o in run.c.ORIGINS:
                        m = models[f,s,o];vv[o+'__mm',s] = run.runtime.previous.trace(native,m,None,files,gt[0],reader,None,Progress())
                    vv['own_pair__nn',s] = run.dual.dual_trace(native,models[f,s,'own_pair'],'nn',files,gt[0],reader,None,Progress())
                expected[seq] = vv
            actual = run.runtime.run_workers
            def workers(config,sequences,phase,n,progress,target=None):return actual(config,sequences,phase,n,progress,target=cpu_worker)
            def historical(config,sources,spec,models,verified):return expected[spec['sequence']]
            scope = [dict(fold=f,seed=s,training_origin=o,state_sha256=run.old.model_digest(m),new_training_updates=0)
                     for (f,s,o),m in models.items()]
            with patch.object(run.runtime,'run_workers',side_effect=workers),patch.object(run,'historical',side_effect=historical),\
                 patch.object(torch.optim.AdamW,'__init__',side_effect=AssertionError('No training permitted')):
                run.experiment(root,plan,native,models,scope,entries,None,config,{})
            d = run.old.read_sealed(root/'stage225_decision.json')
            self.assertEqual(d['full_evaluation_trajectories'],342);self.assertEqual(d['new_training_updates'],0)
            self.assertEqual(len(d['primary']),1);self.assertEqual(len(d['table_sha256']),12)
            with patch.object(native,'step',side_effect=AssertionError('Must reuse')):
                run.evaluate_video(root,plan,native,models,specs[0],entries[specs[0]['sequence']],None,Progress(),'full')
            import csv
            with (root/'stage225_seed_video_summary.csv').open(encoding='utf8',newline='') as h:raw = list(csv.DictReader(h))
            rows = []
            for r in raw:
                rr = dict(r,seed=int(r['seed']),introduced_failure=r['introduced_failure']=='True',introduced_matched_failure=r['introduced_matched_failure']=='True')
                for m in run.c.METRICS:rr[m] = float(r[m])
                rows.append(rr)
            summaries,pairs,factors,seeds = run.c.summarize(rows)
            self.assertEqual((len(summaries),len(pairs),len(factors),len(seeds)),(5,56,21,9))
            with self.assertRaises(ValueError):run.c.summarize(rows[:-1])
            for a,s in ((a,s) for a in run.c.CELLS for s in run.c.SEEDS):
                rr = [r for r in rows if r['arm']==a and r['seed']==s];self.assertEqual(len(rr),38)
            (root/'stage225_policy_summary.csv').write_text('tampered')
            with self.assertRaises(ValueError):run.verify(root)

    def test_historical_metadata_and_sha_bound_endpoints(self):
        native = fixture.make_native();folds = [dict(fold=0,fit=['fit'],held=['g'])];models = models_for(native,folds)
        p = run.old.sealed(dict(folds=folds));sources = {k:(dict(artifact_sha256={}),p,{}) for k in (208,212)}
        spec = dict(group='g',sequence='g_seq');value = dict(boxes=np.ones((1,4)),parent=np.ones((1,4)))
        with tempfile.TemporaryDirectory() as temp:
            config = {f'source{k}':str(Path(temp)/str(k)) for k in (208,212)}
            keys = [('native',0)]+[(o+'__mm',s) for o in run.c.ORIGINS for s in run.c.SEEDS]+[('own_pair__nn',s) for s in run.c.SEEDS]
            for a,s in keys:
                k = 212 if a=='own_pair__nn' else 208
                arm = 'nn' if k==212 else ('native' if a=='native' else a.split('__')[0]+'__matched_spatial')
                m = None if a=='native' else models[0,s,a.split('__')[0]]
                path = Path(config[f'source{k}'])/'evaluation'/f'g_seq__s{s}__{arm}.npz'
                run.old.cache(path,run.dual.meta_for(p,'g_seq',0,s,arm,m,'full'),lambda:value)
                run.old.record(Path(config[f'source{k}']),path,sources[k][0]['artifact_sha256'])
            verified = {};expected = run.historical(config,sources,spec,models,verified)
            self.assertEqual(len(expected),7);self.assertEqual(len(verified),14)
            path = Path(config['source208'])/'evaluation/g_seq__s0__native.npz'
            path.write_bytes(path.read_bytes()+b'x')
            with self.assertRaisesRegex(ValueError,'changed provider artifact'):run.historical(config,sources,spec,models,{})

    def test_primary_and_interaction_are_source_weighted(self):
        rows = []
        offsets = dict(native=0,native_pair__mm=1,native_pair__nn=2,own_pair__mm=4,own_pair__nn=3)
        for g,base in (('a',10.),('b',30.),('c',40.)):
            for arm in run.c.ARMS:
                for seed in ([0] if arm=='native' else run.c.SEEDS):
                    jitter = 0 if arm=='native' else (.2 if seed==2132 else -.2)
                    r = dict(group=g,arm=arm,seed=seed,introduced_failure=False,introduced_matched_failure=False,
                        **{m:0. for m in run.c.METRICS})
                    r['auc'] = base+offsets[arm]+jitter;rows.append(r)
        summaries,pairs,factors,seeds = run.c.summarize(rows)
        primary = next(r for r in pairs if r['primary'])
        self.assertAlmostEqual(primary['mean_delta'],1.)
        interaction = next(r for r in factors if r['contrast']=='own_training_gain_mm_minus_nn' and r['metric']=='auc')
        self.assertAlmostEqual(interaction['mean_delta'],2.)
        self.assertEqual(primary['videos'],3)


if __name__=='__main__':unittest.main()
