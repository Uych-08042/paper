"""Real CENTER and original public backbone/tracker methods on CPU fixtures."""
import ast
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/'tools'),
               str(Path(__file__).resolve().parents[1]/'tracking')]
import stage228_deployment_cost as run


class Progress:
    reused = 0
    def advance(self, *args, **kwargs): pass


def original_method(path, cls, method, namespace):
    # Execute the repository's actual method body without importing unrelated
    # timm/CUDA-only constructors. No replacement algorithm in the fixture.
    tree = ast.parse((run.REPO/path).read_text(encoding='utf-8'))
    node = next(n for c in tree.body if isinstance(c, ast.ClassDef) and c.name == cls
                for n in c.body if isinstance(n, ast.FunctionDef) and n.name == method)
    code = ast.Module(body=[node], type_ignores=[])
    exec(compile(code, str(path), 'exec'), namespace)
    return namespace[method]


def make_native():
    import torch
    import test_stage206_spatial_adaptation as fixture
    from stage4_runtime import Runtime
    from stage46_motion_runtime import NativeObserver
    from lib.utils.box_ops import clip_box
    torch.set_num_threads(1)
    helper = fixture.TorchTests(); helper.torch = torch
    rt = helper.native().rt; bb = rt.backbone; tracker = rt.tracker
    combine = lambda z, x, mode='direct': torch.cat((z, x), 1)
    recover = lambda x, *args, **kwargs: x
    ns = dict(torch=torch, start_layer=5, enabled_layer_num=1,
              combine_tokens=combine, recover_tokens=recover)
    bb.patch_embed = torch.nn.Identity(); bb.pos_drop = torch.nn.Identity()
    bb.pos_embed_z = torch.nn.Parameter(torch.zeros(1, 4, 8), requires_grad=False)
    bb.pos_embed_x = torch.nn.Parameter(torch.zeros(1, 16, 8), requires_grad=False)
    for method in ('forward', 'forward_test'):
        fn = original_method('lib/models/sglatrack/base_backbone.py', 'BaseBackbone', method, ns)
        setattr(bb, method, types.MethodType(fn, bb))
    forward = original_method('lib/models/sglatrack/sglatrack.py', 'sglatrack', 'forward', dict(torch=torch))
    rt.net.forward = types.MethodType(forward, rt.net)
    def sample(image, *args, **kwargs): return image, 4., np.zeros(image.shape[:2], bool)
    ns = dict(torch=torch, sample_target=sample, clip_box=clip_box)
    for method in ('track', 'map_box_back'):
        fn = original_method('lib/test/tracker/sglatrack.py', 'sglatrack', method, ns)
        setattr(tracker, method, types.MethodType(fn, tracker))
    tracker.params.search_factor = 4.
    tracker.network = rt.net; tracker.debug = False; tracker.save_all_boxes = False
    tracker.box_mask_z = None
    tracker.output_window = torch.hann_window(4).outer(torch.hann_window(4))
    tracker.preprocessor = types.SimpleNamespace(process=lambda image, mask:
        types.SimpleNamespace(tensors=torch.as_tensor(image.reshape(-1)[:128].copy()).reshape(1, 16, 8)))
    def initialize(image, box):
        tracker.state = list(box); tracker.frame_id = 0
        tracker.z_dict1 = types.SimpleNamespace(tensors=torch.as_tensor(image.reshape(-1)[:32].copy()).reshape(1, 4, 8))
    rt.initialize = initialize
    rt.s1 = types.SimpleNamespace(sample_target=sample, combine_tokens=combine, recover_tokens=recover)
    rt.prepare = types.MethodType(Runtime.prepare, rt)
    rt.prefix = types.MethodType(Runtime.prefix, rt)
    rt.net.eval().requires_grad_(False)
    native = NativeObserver(rt); native.synchronize = lambda: None
    return native


def adapter(native, seed=2132):
    m = run.source.spatial.build(native.rt.torch, 8, 4, 4, seed, 'matched_spatial').eval().requires_grad_(False)
    with native.rt.torch.no_grad(): m.output.weight.copy_(native.rt.torch.eye(8)*.2)
    return m


class Tests(unittest.TestCase):
    def test_exact_public_path_all_routes_and_call_counts(self):
        rng = np.random.default_rng(228)
        images = rng.normal(size=(5, 200, 200, 3)).astype(np.float32)
        files = list(range(5)); initial = [60., 60., 20., 20.]
        reader = lambda dataset, i: images[i]
        for layer in range(7, 13):
            native = make_native(); rt = native.rt
            with rt.torch.no_grad():
                rt.backbone.MLP.weight.zero_(); rt.backbone.MLP.bias.zero_()
                rt.backbone.MLP.bias[layer-7] = 10.
            m = adapter(native)
            references = {pos: run.source.trace(native, None if pos == 'native' else m, pos,
                          files, initial, reader, None, Progress()) for pos in run.source.ARMS}
            run.remove_observers(native)
            for pos in run.source.ARMS:
                model = None if pos == 'native' else m
                value = run.trace(native, model, pos, files, initial, reader, None, Progress())
                run.bridge(value, references[pos])
                self.assertTrue((value['layer'] == layer).all())
                calls = run.call_probe(native, model, pos, files, initial, reader, None)
                self.assertEqual(calls['block_calls'], 8 if pos == 'pre' else 7)
                self.assertEqual(calls['head_calls'], 1 if pos == 'native' else 2)
                run.assert_no_hooks(rt, model)
            changed = {k: v.copy() for k, v in value.items()}; changed['boxes'][0, 0] += .001
            with self.assertRaises(AssertionError): run.bridge(changed, references['post'])

    def test_hook_rejection_exception_cleanup_and_timing_output_gate(self):
        native = make_native(); rt = native.rt; m = adapter(native)
        with self.assertRaisesRegex(ValueError, 'zero forward hooks'): run.assert_no_hooks(rt)
        run.remove_observers(native)
        images = np.random.default_rng(3).normal(size=(3, 200, 200, 3)).astype(np.float32)
        reader = lambda dataset, i: images[i]
        files = [0, 1, 2]; initial = [60., 60., 20., 20.]
        with patch.object(run, 'deploy_step', side_effect=RuntimeError('interrupted')):
            with self.assertRaises(RuntimeError): run.call_probe(native, m, 'post', files, initial, reader, None)
        run.assert_no_hooks(rt, m)
        expected = run.trace(native, m, 'post', files, initial, reader, None, Progress())
        original = run.deploy_step
        def inspected(*args):
            run.assert_no_hooks(rt, m)
            return original(*args)
        with patch.object(run, 'deploy_step', side_effect=inspected):
            value = run.measure(native, m, 'post', files, initial, reader, None, expected, 'session', Progress())
        self.assertEqual(int(value['warmup_frames']), 1)
        self.assertEqual(int(value['peak_allocated_bytes']), -1)
        self.assertTrue((value['io_pipeline_ms'] >= value['pipeline_ms']).all())
        expected['boxes'][0, 0] += 1.
        with self.assertRaises(AssertionError):
            run.measure(native, m, 'post', files, initial, reader, None, expected, 'session', Progress())

    def test_source_ratio_statistics_grid_and_image_tamper(self):
        rows = []
        groups = ['a', 'b']
        for g, scale in zip(groups, [1., 100.]):
            for pos, cost in [('native', 1.), ('pre', 2.), ('post', 1.5)]:
                for seed in ([0] if pos == 'native' else run.source.SEEDS):
                    for repeat in range(5):
                        rows.append(dict(group=g, position=pos, seed=seed, repeat=repeat,
                                         **{k: cost*scale for k in run.TIMES}))
        cells, summary, paired = run.summarize(rows, groups)
        primary = next(r for r in paired if r['primary'])
        self.assertEqual(primary['mean_ratio'], .75)
        self.assertEqual(primary['ci_high'], .75)
        self.assertEqual(len(cells), 6); self.assertEqual(len(paired), 12)
        with self.assertRaisesRegex(ValueError, 'Incomplete'): run.summarize(rows[:-1], groups)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'frame'; path.write_bytes(b'pixels')
            record = dict(file='frame', sha256=run.file_hash(path))
            run.check_frames(Path(tmp), [record]); path.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'Changed deployment image'): run.check_frames(Path(tmp), [record])

    def test_full_38_source_190_trace_950_segment_resume_and_export(self):
        native = make_native(); rt = native.rt; torch = rt.torch
        groups = [f'uav{i:07d}' for i in range(38)]
        specs = [dict(group=g, sequence=g+'_00000_s') for g in groups]
        folds = run.source.protocol.split_groups(groups)
        models = {(f['fold'], s, pos): adapter(native, s) for f in folds for s in run.source.SEEDS for pos in run.source.POSITIONS}
        images = np.random.default_rng(18).normal(size=(3, 200, 200, 3)).astype(np.float32)
        reader = lambda dataset, i: images[i]
        entries = {e['sequence']: ([0, 1, 2], np.tile([60., 60., 20., 20.], (3, 1)), None, reader, 'fixture') for e in specs}
        references = {}
        for pos, seed in [('native', 0)]+[(p, s) for p in run.source.POSITIONS for s in run.source.SEEDS]:
            references[pos, seed] = run.source.trace(native, None if pos == 'native' else models[0, seed, pos], pos,
                [0, 1, 2], entries[specs[0]['sequence']][1][0], reader, None, Progress())
        # Each adapter is deterministically identical across folds in this fixture.
        initial_digest = run.old.model_digest(rt.net)
        scope = [dict(model_fold=f, seed=s, position=pos, new_training_updates=0,
                      state_sha256=run.old.model_digest(m)) for (f, s, pos), m in models.items()]
        def historical(config, sources, spec, fold, pos, seed, model, verified):
            verified[f'evaluation/{spec["sequence"]}__s{seed}__{pos}.npz'] = 'fixture_sha'
            return references[pos, seed]
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            plan = run.old.sealed(dict(schema=run.SCHEMA, entries=specs, folds=folds, design=run.DESIGN,
                code_sha256={}, protocol_sha256=run.file_hash(run.PROTOCOL)))
            run.publish_identical(root/'manifest.json', plan)
            with patch.object(run, 'historical', side_effect=historical), patch.object(run, 'plain_reader', side_effect=reader), patch.object(run, 'check_frames'):
                run.experiment(root, plan, native, models, scope, entries, None, {}, ({}, {}, {}))
            d = run.old.read_sealed(root/'stage228_decision.json')
            self.assertEqual((d['full_trajectories'], d['timing_segments']), (190, 950))
            self.assertEqual(len(d['table_sha256']), 9)
            self.assertEqual(run.old.model_digest(rt.net), initial_digest)
            self.assertTrue(all(p.grad is None for p in rt.net.parameters()))
            # Completed immutable units are reused without another inference.
            with patch.object(run, 'deploy_step', side_effect=AssertionError('Must reuse')):
                e = specs[0]; fold = next(f['fold'] for f in folds if e['group'] in f['held'])
                meta = run.metadata(plan, e, fold, 'native', 0, None, 'correctness')
                v, reused = run.old.cache(root/'correctness'/f'{e["sequence"]}__s0__native.npz', meta,
                    lambda: run.trace(native, None, 'native', [0, 1, 2], [60., 60., 20., 20.], reader, None, Progress()))
                self.assertTrue(reused)
                timing_meta = run.metadata(plan, e, fold, 'native', 0, None, 'timing', 0)
                _, reused = run.old.cache(root/'timing'/f'{e["sequence"]}__s0__native__r0.npz', timing_meta,
                    lambda: (_ for _ in ()).throw(AssertionError('Must reuse timing')))
                self.assertTrue(reused)
            (root/'stage228_summary.csv').write_text('changed')
            with self.assertRaisesRegex(ValueError, 'Changed Stage-228 artifact'): run.verify(root)


if __name__ == '__main__': unittest.main()
