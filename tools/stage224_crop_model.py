"""Capacity-matched CENTER heads: crop consistency x visible-intersection anchors.

No GT is accepted by get_score_map/forward. Labels enter objective only.
Four core arms and the edge control train the same CENTER/corner-residual capacity.
"""
import copy
import numpy as np

FACTORIAL_ARMS = ('baseline', 'stability', 'truncation', 'joint')
ARMS = (*FACTORIAL_ARMS, 'edge_anchor')
VIEWS = ('native', 'full', 'shifted_full', 'cut')


def visible_target(target, bounds):
    """Intersection with actual non-padded crop support, in native label coordinates.

    This is the rectangle intersection, NOT a semantic visibility/occlusion mask.
    """
    lo = np.maximum(target[:2], bounds[:2])
    hi = np.minimum(target[:2] + target[2:], bounds[2:])
    return np.r_[lo, np.maximum(hi-lo, 0)]


def build(torch, original_head, dimension):
    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # Runtime observer hooks can own the entire tracker. Do not clone
            # their owners (or preserve instrumentation on the trainable copy).
            hook_names = ('_forward_hooks', '_forward_pre_hooks', '_backward_hooks')
            memo = {id(v):v for m in original_head.modules() for name in hook_names
                    for v in getattr(m, name, {}).values()}
            self.center = copy.deepcopy(original_head, memo).requires_grad_(True).eval()
            for module in self.center.modules():
                for name in hook_names:
                    getattr(module, name, {}).clear()
            self.corner = torch.nn.Conv2d(dimension, 4, 1)
            torch.nn.init.zeros_(self.corner.weight)
            torch.nn.init.zeros_(self.corner.bias)
            self.feat_sz = original_head.feat_sz

        def get_score_map(self, x):
            score, size, offset = self.center.get_score_map(x)
            residual = self.corner(x)
            # The native center itself is unconstrained (offset is not sigmoid).
            # Express the SAME native box plus an unconstrained corner residual.
            yy, xx = torch.meshgrid(torch.arange(self.feat_sz, device=x.device),
                                    torch.arange(self.feat_sz, device=x.device), indexing='ij')
            grid = torch.stack((xx, yy)).to(x.dtype)[None]
            center = (grid + offset) / self.feat_sz
            base_left, base_right = center-size/2, center+size/2
            left, right = base_left+residual[:, :2], base_right+residual[:, 2:]
            lower, upper = torch.minimum(left, right), torch.maximum(left, right)
            # Reconstruct only the CHANGE. A size/offset -> corners -> size/offset
            # round trip is not a floating-point identity, even at zero residual.
            base_span = (base_right-base_left).clamp_min(1e-6)
            corrected_size = (size+((upper-lower).clamp_min(1e-6)-base_span)).clamp_min(1e-6)
            corrected_offset = offset+((lower+upper)-(base_left+base_right))*(.5*self.feat_sz)
            return score, corrected_size, corrected_offset

        def cal_bbox(self, scores, sizes, offsets, return_score=False):
            return self.center.cal_bbox(scores, sizes, offsets, return_score=return_score)

        def forward(self, x, gt_score_map=None):
            score, size, offset = self.get_score_map(x)
            chosen = score if gt_score_map is None else gt_score_map.unsqueeze(1)
            return score, self.cal_bbox(chosen, size, offset), size, offset
    return Head().eval()


def inference_maps(model, features):
    """Use deployment's batch-one convolution path for every cached view.

    Batch-four convolutions can perturb nearly tied peaks despite identical
    weights. Training remains the same matched batch-four objective.
    """
    if len(features) == 0:
        raise ValueError('Empty inference view batch')
    rows = [model.get_score_map(features[i:i+1].contiguous()) for i in range(len(features))]
    return tuple(__import__('torch').cat([r[k] for r in rows],0) for k in range(3))


def anchors(torch, target, bounds, truncation):
    if not truncation:
        return target
    if truncation == 'edge':
        center = (target[:, :2]+target[:, 2:]/2).clamp(1e-6, 1-1e-6)
        return torch.cat((center-target[:, 2:]/2, target[:, 2:]), 1)
    lo = torch.maximum(target[:, :2], bounds[:, :2])
    hi = torch.minimum(target[:, :2]+target[:, 2:], bounds[:, 2:])
    wh = (hi-lo).clamp_min(0)
    center = (lo+hi)/2
    # The old floating map can differ from integer sample_target by <1 pixel.
    # Keep an actual positive intersection anchor on the network grid.
    center = center.clamp(1e-6, 1-1e-6)
    # Empty intersections retain their legacy target => all-zero heatmap.
    valid = (wh > 0).all(1)
    # Change the reference point only; retain the original GT width/height so
    # the Gaussian radius is matched and cannot explain the factorial effect.
    anchored = torch.cat((center-target[:, 2:]/2, target[:, 2:]), 1)
    return torch.where(valid[:, None], anchored, target)


def objective(torch, model, arm, batch, window):
    from stage18_tracking_loss import _center_heatmap
    from lib.utils.box_ops import box_cxcywh_to_xyxy, giou_loss
    from lib.utils.focal_loss import FocalLoss
    if arm not in ARMS:
        raise ValueError('Unknown factorial arm')
    features = batch['features']  # [base, 4 views, D, H, W]
    n, views = features.shape[:2]
    if views != 4:
        raise ValueError('All arms need the same four views')
    flat = features.flatten(0, 1)
    target = batch['target'].flatten(0, 1).detach()
    bounds = batch['bounds'].flatten(0, 1).detach()
    score, size, offset = model.get_score_map(flat)
    anchor_mode = 'edge' if arm == 'edge_anchor' else arm in ('truncation', 'joint')
    heat_target = anchors(torch, target, bounds, anchor_mode)
    heatmap, _ = _center_heatmap(torch, heat_target, model.feat_sz, model.feat_sz)
    truth = torch.cat((target[:, :2], target[:, :2]+target[:, 2:]), 1)
    intersect = (torch.minimum(truth[:, 2:], bounds[:, 2:]) >
                 torch.maximum(truth[:, :2], bounds[:, :2])).all(1)
    # GT lying entirely in padding is absent from the observed pixels too.
    # This common mask is identical in all arms.
    heatmap = torch.where(intersect[:, None, None, None], heatmap, 0.)
    # GT selects a regression site only during training, as in the old actor.
    # Offscreen legacy centers have all-zero maps; report this fallback explicitly.
    predicted = model.cal_bbox(heatmap, size, offset)
    corners = box_cxcywh_to_xyxy(predicted)
    zero = size.sum()*0 + score.sum()*0
    if intersect.any():
        giou, _ = giou_loss(corners[intersect], truth[intersect])
        l1 = torch.nn.functional.l1_loss(corners[intersect], truth[intersect])
        regression = (2*giou+5*l1)*intersect.float().mean()
    else:
        regression = zero
    centers = heat_target[:, :2]+heat_target[:, 2:]/2
    onscreen = ((centers >= 0) & (centers < 1)).all(1) & intersect
    focal = FocalLoss()(score.clamp(1e-6, 1-1e-6), heatmap)*onscreen.sum().clamp_min(1)/len(target)
    task = regression+focal
    # Actual deployment readout: predicted score * native Hann. No GT in selection.
    actual = model.cal_bbox(score*window, size, offset)
    actual_corners = box_cxcywh_to_xyxy(actual).reshape(n, views, 4)
    physical = actual_corners*batch['side'][..., None]+batch['origin'].repeat(1, 1, 2)
    eligible = batch['pair_valid'].bool().detach()
    if eligible.any():
        delta = (physical[:, 1]-physical[:, 2])/batch['pair_distance'][:, None].clamp_min(1)
        consistency = torch.nn.functional.smooth_l1_loss(delta[eligible], torch.zeros_like(delta[eligible]))
    else:
        consistency = zero
    enabled = arm in ('stability', 'joint')
    loss = task+(consistency if enabled else zero)
    return loss, dict(task=task, consistency=consistency, regression=regression, focal=focal,
        pair_count=int(eligible.sum()), zero_heatmaps=int((heatmap.flatten(1).amax(1)==0).sum()),
        regression_count=int(intersect.sum()), actual_boxes=actual, maps=(score, size, offset))
