"""CPU synthetic images + actual repository CENTER; no CUDA or server claims."""
import contextlib
import copy
import io
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO/'tools'), str(REPO/'tracking')]
import stage224_crop_experiment as run


def sample_target(image, parent, factor, output_sz):
    """Tiny synthetic sampler, integer geometry matched to sample_target.

    Four-by-four output is for the small CPU fixture, not a V1 pixel replay.
    """
    import torch
    side = int(np.ceil(np.sqrt(parent[2]*parent[3])*factor))
    start = [round(parent[k]+parent[k+2]/2-side/2) for k in range(2)]
    patch_image = np.zeros((side,side,3),np.float32)
    lo = np.maximum(start,0); hi = np.minimum(np.asarray(start)+side,np.asarray(image.shape[:2])[::-1]-1)
    if (hi>lo).all():
        patch_image[lo[1]-start[1]:hi[1]-start[1],lo[0]-start[0]:hi[0]-start[0]] = image[lo[1]:hi[1],lo[0]:hi[0]]
    small = torch.nn.functional.adaptive_avg_pool2d(torch.tensor(patch_image).permute(2,0,1)[None],(4,4))
    return small, output_sz/side, None


def native_fixture():
    import torch
    package = ModuleType('lib.models'); package.__path__ = [str(REPO/'lib/models')]
    with patch.dict(sys.modules, {'lib.models':package}):
        from lib.models.layers.head import CenterPredictor
    torch.manual_seed(224)
    backbone = torch.nn.Module()
    backbone.blocks = torch.nn.ModuleList([torch.nn.Linear(8,8) for _ in range(12)])
    backbone.MLP = torch.nn.Linear(20,6); backbone.norm = torch.nn.LayerNorm(8)
    net = torch.nn.Module(); net.backbone = backbone; net.box_head = CenterPredictor(8,channel=16,feat_sz=4)
    net.eval().requires_grad_(False)
    class Tracker:
        params = SimpleNamespace(search_factor=4.,search_size=256)
        output_window = torch.ones(4,4)
        def track(self,image):
            return sample_target(image,self.state,self.params.search_factor,self.params.search_size)
    tracker = Tracker()
    rt = SimpleNamespace(torch=torch,net=net,backbone=backbone,tracker=tracker,identity=dict(embed_dim=8))
    class Native:
        def __init__(self):
            self.rt = rt; self.initial = run.old.model_digest(net); self.handles = []
        def initialize(self,image,box):
            tracker.state = np.asarray(box,float); tracker.frame_id = 0
        def assert_frozen(self):
            if run.old.model_digest(net) != self.initial:
                raise AssertionError('Frozen fixture changed')
        def step(self,image,parent):
            tracker.state = np.asarray(parent,float); tracker.frame_id += 1
            patch_image,factor,_ = tracker.track(image)
            with torch.no_grad():
                grid = torch.linspace(-1,1,16).reshape(1,1,4,4)
                x = torch.cat((patch_image,patch_image.square(),grid,torch.ones_like(grid)),1)
                tokens = torch.cat((torch.zeros(1,4,8),x.flatten(2).transpose(1,2)),1)
                for block in backbone.blocks[:6]:
                    tokens = block(tokens)
                layer = int(backbone.MLP(tokens[:,:,0]).argmax(1)[0])+7
                feature = backbone.norm(backbone.blocks[layer-1](tokens))[:,-16:].transpose(1,2).reshape(1,8,4,4)
                score,box,size,offset = net.box_head(feature)
                boxes = run.common.protocol.dense_image_boxes(size[0].numpy(),offset[0].numpy(),parent,factor,256,image.shape[:2])
                selected = int((score*tracker.output_window).flatten().argmax())
            calls = np.zeros(12,int); calls[:6] = 1; calls[layer-1] = 1
            tracker.state = boxes[selected]
            return dict(box=boxes[selected],layer=layer,block_calls=calls,head_calls=1,selector_calls=1)
    return Native()


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch; torch.set_num_threads(1)

    def test_shared_capacity_zero_identity_and_online_install(self):
        torch = self.torch; native = native_fixture(); rt = native.rt
        x = torch.randn(3,8,4,4)
        handle = rt.net.box_head.register_forward_hook(lambda *args: None)
        models = [run.model_code.build(torch,rt.net.box_head,8) for _ in run.ARMS]
        handle.remove()
        self.assertTrue(all(not m.center._forward_hooks for m in models))
        self.assertEqual(len({run.old.model_digest(m) for m in models}),1)
        with torch.no_grad():
            raw = rt.net.box_head.get_score_map(x)
            for m in models:
                score,size,offset = m.get_score_map(x)
                torch.testing.assert_close(score,raw[0],rtol=0,atol=0)
                torch.testing.assert_close(m.cal_bbox(score,size,offset),rt.net.box_head.cal_bbox(*raw),atol=1e-6,rtol=1e-6)
        image = np.random.default_rng(224).normal(size=(200,200,3)).astype(np.float32)
        parent = np.array([60.,60.,20.,20.])
        native.initialize(image,parent); a = native.step(image,parent)['box']
        with patch.object(rt.net.box_head,'get_score_map',models[0].get_score_map):
            b = native.step(image,parent)['box']
        np.testing.assert_allclose(a,b,atol=1e-3,rtol=0); native.assert_frozen()

    def test_zero_residual_maps_bit_identity_with_live_gradient(self):
        torch = self.torch; native = native_fixture(); rt = native.rt
        x = torch.randn(3,8,4,4)
        model = run.model_code.build(torch,rt.net.box_head,8)
        with torch.no_grad():
            raw = rt.net.box_head.get_score_map(x)
        actual = model.get_score_map(x)
        for expected,value in zip(raw,actual):
            self.assertTrue(torch.equal(expected,value),
                'Zero residual changed native map by '+str(float((expected-value).abs().max())))
        # An exact zero-output identity must retain the trainable residual path.
        (actual[1].sum()+actual[2].sum()).backward()
        self.assertGreater(float(model.corner.weight.grad.abs().max()),0.)

    def test_singleton_inference_rejects_batch_dependent_peak_changes(self):
        torch = self.torch; native = native_fixture()
        center_type = type(native.rt.net.box_head)
        class NearTie(torch.nn.Module):
            feat_sz = 4
            cal_bbox = center_type.cal_bbox
            def get_score_map(self,x):
                score = x.new_full((len(x),1,4,4),.01)
                score[:,:,1,1] = .5; score[:,:,1,2] = .5
                # Deterministic stand-in for small batch-dependent kernel drift.
                if len(x)>1:
                    score[:,:,1,2] += 1e-7
                return score,x.new_full((len(x),2,4,4),.3),x.new_full((len(x),2,4,4),.2)
        original = NearTie()
        model = run.model_code.build(torch,original,8)
        x = torch.randn(4,8,4,4)
        reference = [original.get_score_map(x[i:i+1])[0].flatten().argmax().item() for i in range(4)]
        batched = model.get_score_map(x)[0].flatten(1).argmax(1).tolist()
        self.assertNotEqual(reference,batched)
        single = run.model_code.inference_maps(model,x)[0].flatten(1).argmax(1).tolist()
        self.assertEqual(reference,single)

    def test_large_crop_native_decoder_identity(self):
        torch = self.torch; native = native_fixture(); rt = native.rt
        model = run.model_code.build(torch,rt.net.box_head,8).requires_grad_(False)
        parent = np.array([1e7,2e7,2.5e6,2.5e6]); factor = 256/1e7
        hw = np.array([100000000,100000000]); x = torch.randn(8,8,4,4)
        legacy_error = 0.
        with torch.no_grad():
            raw = run.model_code.inference_maps(rt.net.box_head,x)
            fixed = run.model_code.inference_maps(model,x)
            yy,xx = torch.meshgrid(torch.arange(4),torch.arange(4),indexing='ij')
            grid = torch.stack((xx,yy)).float()[None]
            center = (grid+raw[2])/4
            lower,upper = center-raw[1]/2,center+raw[1]/2
            old_maps = (raw[0],(upper-lower).clamp_min(1e-6),(lower+upper)/2*4-grid)
            for i in range(len(x)):
                one = lambda maps:tuple(v[i:i+1] for v in maps)
                expected = run.image_box(rt,rt.net.box_head,one(raw),parent,factor,hw)
                actual = run.image_box(rt,model,one(fixed),parent,factor,hw)
                np.testing.assert_array_equal(expected,actual)
                legacy = run.image_box(rt,model,one(old_maps),parent,factor,hw)
                legacy_error = max(legacy_error,float(np.abs(legacy-expected).max()))
        self.assertGreater(legacy_error,.001)

    def test_zero_failure_keeps_tolerance_and_writes_diagnostics(self):
        torch = self.torch; native = native_fixture(); rt = native.rt
        model = run.model_code.build(torch,rt.net.box_head,8).requires_grad_(False)
        x = torch.randn(4,8,4,4); parent = np.array([60.,60.,20.,20.]); hw = [200,200]; factor = 256/80
        with torch.no_grad():
            raw = run.model_code.inference_maps(rt.net.box_head,x)
            boxes = np.stack([run.image_box(rt,rt.net.box_head,tuple(v[i:i+1] for v in raw),parent,factor,hw) for i in range(4)])
        boxes[0,0] += .01
        data = dict(features=x.numpy()[None],frame_id=np.array([1]),parent=np.tile(parent,(1,4,1)),factor=np.full((1,4),factor),
            image_hw=np.tile(hw,(1,4,1)),native_box=boxes[None])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); plan = run.old.sealed(dict(fixture='bad-reference'))
            with self.assertRaisesRegex(ValueError,'max_error='):
                run.zero_control(root,plan,rt,model,data,'uav0001',{})
            report = run.old.read_sealed(root/'zero_readout_diagnostics/uav0001.json')
            self.assertEqual(report['tolerance_px'],.001)
            self.assertGreater(report['views'][0]['zero_box_error'],.001)
        old_plan = dict(code_sha256={},protocol_sha256=run.file_hash(run.PROTOCOL))
        with self.assertRaisesRegex(ValueError,'new identity-v2 output directory'):
            run.check_code(old_plan)

    def test_actual_intersection_and_offscreen_anchor(self):
        torch = self.torch
        target = torch.tensor([[-.3,.25,.4,.3],[.2,.3,.2,.2],[-.8,.2,.2,.3]])
        bounds = torch.tensor([[0.,0.,1.,1.]]).repeat(3,1)
        anchored = run.model_code.anchors(torch,target,bounds,True)
        torch.testing.assert_close(anchored[:,2:],target[:,2:],rtol=0,atol=0)
        edge = run.model_code.anchors(torch,target,bounds,'edge')
        self.assertGreater(float((anchored[0,:2]-edge[0,:2]).abs().max()),.01)
        from stage18_tracking_loss import _center_heatmap
        visible_map,_ = _center_heatmap(torch,anchored[:1],16,16)
        edge_map,_ = _center_heatmap(torch,edge[:1],16,16)
        self.assertNotEqual(int(visible_map.flatten().argmax()),int(edge_map.flatten().argmax()))
        legacy,_ = _center_heatmap(torch,target,4,4); changed,_ = _center_heatmap(torch,anchored,4,4)
        self.assertEqual(float(legacy[0].max()),0.)
        self.assertGreater(float(changed[0].max()),0.)
        torch.testing.assert_close(anchored[1],target[1]); self.assertEqual(float(changed[2].max()),0.)
        # Labels remain full boxes; the anchor operation must not modify input.
        self.assertAlmostEqual(float(target[0,0]),-.3,places=6)
        side,origin,b = run.common.window_geometry(np.array([60.,60.,20.,20.]),256/80,256,[200,200])
        self.assertEqual(side,80.)
        np.testing.assert_allclose(b,[0.,0.,1.,1.]); np.testing.assert_allclose(origin,[30.,30.])

    def data(self,native):
        rt = native.rt; rng = np.random.default_rng(224)
        groups = ['uav0001','uav0002','uav0003','uav0004']; images = {}; entries = {}; bank = {}; specs = []
        yy,xx = np.indices((200,200))
        for j,g in enumerate(groups):
            seq = g+'_1_s'; files = [f'{seq}_{i}' for i in range(3)]
            for i,file in enumerate(files):
                images[file] = np.stack((np.sin(xx/(3+j)+i),np.cos(yy/(4+j)),np.sin((xx+yy)/(5+j))),-1).astype(np.float32)
                images[file] += rng.normal(0,.03,size=(200,200,3)).astype(np.float32)
            truth = np.tile([60.,60.,20.,20.],(3,1)); parents = np.tile([58.,59.,20.,20.],(2,1))
            native.initialize(images[files[0]],truth[0]); boxes=[]; factors=[]; layers=[]
            for i in range(2):
                _,factor,out = run.capture(native,images[files[i+1]],parents[i],i+1)
                boxes.append(out['box']); factors.append(factor); layers.append(out['layer'])
            bank[g] = dict(frame_id=np.array([1,2]),truth=truth[1:],parent=parents,factor=np.array(factors),
                native_box=np.array(boxes),native_layer=np.array(layers))
            entries[seq] = (files,truth,None,lambda dataset,file:images[file],None)
            specs.append(dict(group=g,sequence=seq,sample_frames=[1,2]))
        folds = [dict(fold=0,fit=groups[:2],held=groups[2:]),dict(fold=1,fit=groups[2:],held=groups[:2])]
        return bank,entries,specs,folds

    def test_gradient_paths_common_support_and_no_gt_inference(self):
        torch = self.torch; native = native_fixture(); bank,entries,specs,folds = self.data(native)
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp); progress = run.OverallProgress('collect',36)
            plan = run.old.sealed(dict(entries=specs))
            cached,_,controls = run.collect(root,plan,native,entries,None,bank,progress,{})
            self.assertEqual(progress.done,36); self.assertTrue(all(r['layer_differences']==0 for r in controls))
            self.assertTrue(all(r['zero_head_box_max_error']<=1e-3 for r in controls))
            batch = run.tensor_batch(native.rt,cached,[('uav0001',0)])
            self.assertTrue(bool(batch['pair_valid'][0]))
            model = run.model_code.build(torch,native.rt.net.box_head,8)
            loss,stats = run.model_code.objective(torch,model,'joint',batch,native.rt.tracker.output_window)
            self.assertTrue(torch.isfinite(loss)); self.assertGreater(stats['pair_count'],0)
            grads = torch.autograd.grad(stats['consistency'],tuple(model.parameters()),retain_graph=True,allow_unused=True)
            self.assertGreater(max(float(v.abs().max()) for v in grads if v is not None),0.)
            loss.backward(); self.assertTrue(all(p.grad is None for p in native.rt.net.parameters()))
            # Same inference features, arbitrary future/current label changes: output identical.
            with torch.no_grad():
                before = model(batch['features'].flatten(0,1))[1].clone()
                batch['target'] *= 10
                after = model(batch['features'].flatten(0,1))[1]
                torch.testing.assert_close(before,after,rtol=0,atol=0)

    def test_complete_cpu_factorial_resume_isolation_and_tamper(self):
        torch = self.torch; native = native_fixture(); bank,entries,specs,folds = self.data(native)
        def workers(config,sequences,phase,count,progress,target=None):
            # Real separate CPU runtimes/heads, deterministic partition scheduling.
            # Production script separately checks actual spawn on the server.
            local = native_fixture(); root = Path(config['root']); plan = run.old.read_sealed(root/'manifest.json')
            models = run.load_models(root,plan,local)
            for part in range(count):
                for seq in sequences[part::count]:
                    spec = next(e for e in specs if e['sequence']==seq)
                    run.evaluate_video(root,plan,local,models,spec,entries[seq],None,progress,phase)
            return 0.
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            plan = run.old.sealed(dict(schema=run.SCHEMA,entries=specs,folds=folds,code_sha256={},
                numeric_revision=run.NUMERIC_REVISION,repair_protocol_sha256=run.file_hash(run.REPAIR_PROTOCOL),
                probe_revision=run.PROBE_REVISION,probe_protocol_sha256=run.file_hash(run.PROBE_PROTOCOL),
                protocol_sha256=run.file_hash(run.PROTOCOL),design=dict(updates=256),runtime={'tracker':{'device':'cpu'}}))
            run.publish_identical(root/'manifest.json',plan)
            config = dict(root=str(root),workers=2)
            with patch.object(run.base,'run_workers',side_effect=workers),patch.object(torch.cuda,'_lazy_init',side_effect=AssertionError('No CUDA')):
                run.experiment(root,plan,native,entries,None,bank,config)
            decision = run.old.read_sealed(root/'stage224_decision.json')
            self.assertEqual(decision['training_runs'],20); self.assertEqual(decision['training_updates'],5120)
            self.assertEqual(decision['full_trajectories'],44); self.assertEqual(len(decision['primary']),1)
            self.assertEqual(len(decision['table_sha256']),14)
            receipt = run.old.read_sealed(root/'features/uav0001_1_s.receipt.json')
            cached={}
            for g in bank:
                path=root/'features'/(g+'_1_s.npz'); meta=run.old.read_sealed(path.with_suffix('.receipt.json'))['metadata']
                cached[g],_ = run.old.cache(path,meta,lambda:None)
            progress = run.OverallProgress('reuse',264)
            model,scope,history,pools = run.train(root,plan,native,cached,folds[0],2132,'baseline',progress,{})
            self.assertEqual(progress.reused,264)
            # A held source cannot affect a fit-only update or before/after pool.
            polluted = copy.deepcopy(cached)
            for g in folds[0]['held']:
                polluted[g]['features'][:] = 1e6
            with tempfile.TemporaryDirectory() as other:
                model2,scope2,_,_ = run.train(Path(other),plan,native,polluted,folds[0],2132,'baseline',run.OverallProgress('fit',264),{})
            self.assertEqual(scope['state_sha256'],scope2['state_sha256'])
            native.assert_frozen()
            audit = root/'probe_diagnostics/f0__s2132__baseline.json'
            audit.write_bytes(audit.read_bytes()+b' ')
            with self.assertRaisesRegex(ValueError,'Changed committed gradient/support audit'):
                run.train(root,plan,native,cached,folds[0],2132,'baseline',run.OverallProgress('reject',264),{})
            (root/'stage224_cells.csv').write_text('tampered')
            with self.assertRaises(ValueError):
                run.verify(root)

    def test_nonbinary_geometry_and_integer_pair_distance(self):
        truth = np.array([60.,60.,2.,6.])
        parent = run.common.requested_parents(truth,truth,1,'uav0001',4.)[1]
        factor = 256/int(np.ceil(np.sqrt(parent[2]*parent[3])*4))
        target = run.old.executed_crop_roi(truth,parent,factor,256)
        _,_,bounds = run.common.window_geometry(parent,factor,256,[200,200])
        old_fraction = run.model_code.visible_target(target,bounds)[2:].prod()/target[2:].prod()
        self.assertLess(old_fraction,1-1e-9)
        self.assertEqual(run.common.coverage(truth,parent,factor,256,[200,200]),(1.,'full'))
        self.assertEqual(run.common.pair_distance([10.49,20.],[10.51,20.]),1.)
        self.assertEqual(run.common.pair_distance([10.1,20.],[10.4,20.]),0.)

    def test_probes_find_effect_when_original_schedule_has_no_support(self):
        native = native_fixture(); raw,entries,specs,folds = self.data(native)
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp); plan = run.old.sealed(dict(entries=specs,design=dict(updates=256)))
            bank,_,_ = run.collect(root,plan,native,entries,None,raw,run.OverallProgress('collect',36),{})
            fold = folds[0]; rng = np.random.default_rng(2132)
            draws = [(fold['fit'][int(rng.integers(len(fold['fit'])))],0) for _ in range(256)]
            draws = [(g,int(rng.integers(len(bank[g]['frame_id'])))) for g,_ in draws]
            excluded = {draws[0],draws[1],draws[-1]}
            available = sorted({(g,i) for g in fold['fit'] for i in range(2)}-excluded)
            self.assertTrue(available)
            for g in fold['fit']:
                bank[g]['pair_valid'][:] = False
            g,i = available[0]; bank[g]['pair_valid'][i] = True
            support = run.consistency_support(bank,fold,draws)
            self.assertEqual(support['scheduled_eligible_steps'],[])
            self.assertGreater(support['drawn_eligible_steps'],0)
            _,scope,history,_ = run.train(root,plan,native,bank,fold,2132,'stability',run.OverallProgress('train',264),{})
            self.assertGreater(scope['sensitivity_gradient_probe_max'],0)
            self.assertTrue(any(r['probe_executed'] and r['step'] not in (1,2,256) for r in history))

    def test_genuinely_zero_gradient_still_stops_and_exports_failure(self):
        torch = self.torch; native = native_fixture()
        bank = {'a':dict(frame_id=np.array([1]),pair_valid=np.array([True]))}
        fold = dict(fold=0,fit=['a'],held=['b'])
        def objective(torch,model,arm,batch,window):
            zero = model.corner.weight.sum()*0
            task = (model.corner.bias-.1).square().mean()
            return task+zero,dict(task=task,consistency=zero,regression=task,focal=zero,pair_count=1,zero_heatmaps=0)
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()),\
             patch.object(run,'tensor_batch',return_value={}),patch.object(run.model_code,'objective',side_effect=objective):
            root = Path(temp); plan = run.old.sealed(dict(design=dict(updates=256)))
            with self.assertRaisesRegex(ValueError,'every eligible update'):
                run.train(root,plan,native,bank,fold,2132,'stability',run.OverallProgress('zero',258),{})
            audit = run.old.read_sealed(root/'probe_diagnostics/f0__s2132__stability.json')
            self.assertEqual(audit['status'],'NO_EFFECTIVE_GRADIENT_ALL_ELIGIBLE')
            self.assertEqual(audit['probe_calls'],256)
            self.assertEqual(audit['gradient_max'],0.)
            self.assertTrue((root/'probe_diagnostics'/audit['history_file']).exists())
            self.assertFalse((root/'training/f0__s2132__stability.receipt.json').exists())

    def test_verified_v2_raw_import_repair_resume_and_tamper(self):
        native = native_fixture(); raw,entries,specs,folds = self.data(native)
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()):
            parent = Path(temp); source = parent/'v2'; target = parent/'v3'
            body = dict(schema=run.SCHEMA,source194='fixture194',source223_packet_sha256='fixture223',
                entries=specs,folds=folds,runtime=dict(device='cpu',uuid='fixture'),design=dict(updates=256),
                numeric_revision=run.NUMERIC_REVISION,protocol_sha256=run.file_hash(run.PROTOCOL),
                repair_protocol_sha256=run.file_hash(run.REPAIR_PROTOCOL),
                code_sha256={n:run.file_hash(REPO/n) for n in run.FILES})
            prior_body = copy.deepcopy(body); prior_body['code_sha256'].update(run.SOURCE_V2_HASHES)
            prior = run.old.sealed(prior_body); run.publish_identical(source/'manifest.json',prior)
            plan = run.old.sealed(dict(body,probe_revision=run.PROBE_REVISION,probe_protocol_sha256=run.file_hash(run.PROBE_PROTOCOL)))
            fixture,_,_ = run.collect(parent/'fixture',plan,native,entries,None,raw,run.OverallProgress('fixture',36),{})
            source_hashes = {'manifest.json':run.file_hash(source/'manifest.json')}
            for spec in specs:
                g,seq = spec['group'],spec['sequence']; broken = copy.deepcopy(fixture[g])
                broken['pair_valid'][:] = False; broken['stratum'][:] = 'partial'
                broken['coverage_fraction'][:] = .99999991; broken['pair_distance'][:] = 999.
                meta = dict(plan_fingerprint=prior['fingerprint'],group=g,source_arrays_sha256=run.fingerprint({
                    k:run.fingerprint(np.asarray(raw[g][k]).tolist()) for k in ('frame_id','parent','factor','truth')}))
                path = source/'features'/(seq+'.npz'); run.old.cache(path,meta,lambda:broken)
                for file in (path,path.with_suffix('.receipt.json')):
                    source_hashes[file.relative_to(source).as_posix()] = run.file_hash(file)
            with patch.object(run,'capture',side_effect=AssertionError('Must not recollect F7')):
                for _ in range(2):
                    progress = run.OverallProgress('import',36); artifacts = {}
                    bank,_,_ = run.collect(target,plan,native,entries,None,raw,progress,artifacts,source)
                    self.assertEqual(progress.done,36); self.assertEqual(progress.reused,32)
                    for g in fixture:
                        for k in fixture[g]:
                            np.testing.assert_array_equal(bank[g][k],fixture[g][k])
                        receipt = run.old.read_sealed(target/'feature_imports'/(g+'_1_s.json'))
                        self.assertEqual(receipt['old_pairs'],0); self.assertEqual(receipt['new_pairs'],2)
                        self.assertTrue(receipt['raw_arrays_unchanged'])
            self.assertFalse((target/'training').exists())
            self.assertTrue(all(run.file_hash(source/name)==sha for name,sha in source_hashes.items()))
            changed = dict(plan,runtime=dict(device='cpu',uuid='other'))
            with self.assertRaisesRegex(ValueError,'changed runtime'):
                run.checked_feature_source(source,parent/'rejected',changed)
            changed = copy.deepcopy(plan); changed['code_sha256']['tools/stage224_crop_model.py']='other'
            with self.assertRaisesRegex(ValueError,'known identity-v2'):
                run.checked_feature_source(source,parent/'rejected',changed)
            path = source/'features/uav0001_1_s.npz'
            path.write_bytes(path.read_bytes()+b'tampered')
            with self.assertRaisesRegex(ValueError,'Changed committed cache'):
                run.collect(parent/'rejected',plan,native,entries,None,raw,run.OverallProgress('reject',36),{},source)

    def test_no_drawn_support_stops_before_training(self):
        native = native_fixture(); bank = {'a':dict(frame_id=np.array([1]),pair_valid=np.array([False]))}
        fold = dict(fold=0,fit=['a'],held=['b'])
        with tempfile.TemporaryDirectory() as temp,contextlib.redirect_stdout(io.StringIO()),\
             patch.object(run,'pool_metrics',side_effect=AssertionError('Must preflight support')):
            root = Path(temp); plan = run.old.sealed(dict(design=dict(updates=256)))
            with self.assertRaisesRegex(ValueError,'No eligible consistency pairs'):
                run.train(root,plan,native,bank,fold,2132,'joint',run.OverallProgress('empty',258),{})
            audit = run.old.read_sealed(root/'probe_diagnostics/f0__s2132__joint.json')
            self.assertEqual(audit['status'],'NO_ELIGIBLE_DRAWN_PAIRS')
            self.assertEqual(audit['fit_eligible_pairs'],0)


if __name__ == '__main__':
    unittest.main()
