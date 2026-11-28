"""Same quality head/target; only its feature-gradient path changes."""
from contextlib import ExitStack
import stage206_spatial_model as spatial
from stage194_module_model import dense_quality

ARMS = ('localization', 'detached', 'joint')


class Calls:
    """Forward example counts, independent of backward/probe traversal."""
    def __init__(self, rt, model):
        self.rt, self.model = rt, model
        self.reset()

    def reset(self):
        self.blocks = [0] * 12
        self.head = self.selector = self.quality = 0

    def __enter__(self):
        self.stack = ExitStack()
        for i, block in enumerate(self.rt.backbone.blocks):
            def record(module, args, output, index=i):
                self.blocks[index] += len(args[0])
            self.stack.callback(block.register_forward_hook(record).remove)
        for module, name in ((self.rt.net.box_head, 'head'), (self.rt.backbone.MLP, 'selector'), (self.model.quality, 'quality')):
            def record(module, args, output, field=name):
                setattr(self, field, getattr(self, field) + len(args[0]))
            self.stack.callback(module.register_forward_hook(record).remove)
        return self

    def check(self, layers, copies):
        expected = [copies * int((layers == k).sum()) for k in range(1, 13)]
        if self.blocks != expected or (self.head, self.selector, self.quality) != (copies*len(layers), len(layers), len(layers)):
            raise ValueError('Cached selected-block/head/selector/quality call accounting changed')

    def __exit__(self, *args):
        return self.stack.__exit__(*args)


def build(torch, dimension, lens_z, search_side, seed, arm):
    if arm not in ARMS:
        raise ValueError('Unknown quality-gradient arm')
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.adapter = spatial.build(torch, dimension, lens_z, search_side, seed, 'matched_spatial')
            self.quality = torch.nn.Conv2d(dimension, 1, 1)
            torch.nn.init.zeros_(self.quality.weight); torch.nn.init.zeros_(self.quality.bias)
            self.quality.requires_grad_(arm != 'localization')

        def score(self, features, original):
            # The native score is a fixed reference for this auxiliary loss.
            original = original.detach()
            features = features if arm == 'joint' else features.detach()
            eps = torch.finfo(original.dtype).eps
            logits = torch.logit(original.clamp(eps, 1-eps))
            delta = (logits + self.quality(features)).sigmoid() - logits.sigmoid()
            return (original + delta).clamp(0, 1)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return Model()


def objective(rt, model, arm, batch):
    from stage18_tracking_loss import _center_heatmap, tracking_loss
    torch = rt.torch
    tokens, target = batch['tokens'], batch['target']
    layers = spatial.chosen(rt, tokens)
    encoded = model.adapter.adapt(tokens)
    local_terms, quality_terms = [], []
    for layer in sorted(set(layers.tolist())):
        mask = layers == layer
        features = rt.backbone.blocks[layer-1](encoded[mask])
        features = rt.backbone.norm(rt.s1.recover_tokens(features, rt.lens_z, rt.lens_x, mode=rt.backbone.cat_mode))
        heatmap, _ = _center_heatmap(torch, target[mask], rt.search_side, rt.search_side)
        output = rt.net.forward_head(features, heatmap[:, 0])
        local, _ = tracking_loss(torch, output, target[mask])
        search = features[:, -rt.lens_x:].transpose(1, 2).reshape(-1, features.shape[-1], rt.search_side, rt.search_side)
        score = model.score(search, output['score_map'])
        label = dense_quality(torch, output, batch['parent'][mask], batch['factor'][mask],
                              rt.tracker.params.search_size, batch['image_hw'][mask], batch['truth'][mask])
        if label.requires_grad:
            raise ValueError('Quality target must be detached from box geometry')
        quality = torch.nn.functional.mse_loss(score, label)
        weight = int(mask.sum()) / len(tokens)
        local_terms.append(local * weight); quality_terms.append(quality * weight)
    local, quality = sum(local_terms), sum(quality_terms)
    return local + (quality if arm != 'localization' else 0), local, quality, layers


def quality_adapter_gradient(torch, quality, model):
    if not quality.requires_grad:
        return 0.
    grads = torch.autograd.grad(quality, tuple(model.adapter.parameters()), retain_graph=True, allow_unused=True)
    return max((float(g.abs().max()) for g in grads if g is not None), default=0.)
