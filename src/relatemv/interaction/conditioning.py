"""Pack instance grids and sample independently encoded interaction crops."""
from __future__ import annotations
import math
import torch
from torch import Tensor
import torch.nn.functional as F
from .attention import LayerCondition
from .source import CORE_GRID


def _grid(features: Tensor):
    if features.ndim != 3:
        raise ValueError('Expected B,S,C reference features')
    side = math.isqrt(features.shape[1])
    if side < 1 or side * side != features.shape[1]:
        raise ValueError('Expected a square reference grid')
    return side


def _pack(features: Tensor, valid: Tensor):
    """Ascending source indices, no duplication/pooling; -1 marks padding."""
    if valid.shape != features.shape[:2]:
        raise ValueError('Source token mask shape mismatch')
    b, s, c = features.shape
    count = int(valid.sum(-1).max().item())
    indices = torch.arange(s, device=features.device).expand(b, -1)
    indices = indices.masked_fill(~valid, s).sort(dim=1).values[:, :count]
    mask = indices < s
    bank = features.gather(1, indices.clamp_max(s-1)[..., None].expand(-1, -1, c))
    return bank.masked_fill(~mask[..., None], 0), mask, indices.masked_fill(~mask, -1)


def masked_reference_bank(features: Tensor, masks: Tensor):
    """Select visible instance tokens on the original canvas, at native resolution."""
    side = _grid(features)
    if masks.ndim != 4 or masks.shape[:2] != (features.shape[0], 1):
        raise ValueError('Expected B,1,H,W source instance masks')
    coverage = F.interpolate(masks.float(), size=(side, side), mode='area').flatten(1)
    return _pack(features, coverage > .01)


def crop_reference_bank(features: Tensor, cores: Tensor, boxes: Tensor):
    """Sample the annotated core of each crop; report positions in the original image."""
    side = _grid(features)
    if cores.shape != boxes.shape or boxes.shape != (features.shape[0], 4):
        raise ValueError('Expected one core and source box per independently encoded crop')
    centers = (torch.arange(CORE_GRID, device=features.device, dtype=torch.float32)+.5)/CORE_GRID
    y, x = torch.meshgrid(centers, centers, indexing='ij')
    unit = torch.stack((x,y), dim=-1)
    cores, boxes = cores.to(unit), boxes.to(unit)
    grid = cores[:,None,None,:2] + unit*(cores[:,None,None,2:]-cores[:,None,None,:2])
    xy = boxes[:,None,None,:2] + unit*(boxes[:,None,None,2:]-boxes[:,None,None,:2])
    source = features.transpose(1,2).reshape(features.shape[0], -1, side, side)
    sampled = F.grid_sample(source.float(), grid*2-1, mode='bilinear', padding_mode='border',
                            align_corners=False).to(features.dtype)
    positions = torch.cat((xy, boxes[:,None,None,:].expand(-1,CORE_GRID,CORE_GRID,-1)), dim=-1)
    return sampled.flatten(2).transpose(1,2), positions.flatten(1,2)


def make_layer_conditions(global_cache: dict, instance_cache: dict, masks: Tensor,
                          region_banks: dict, num_views: int, *,
                          cfg: bool = False, enabled=None):
    """Instance cache order: [all A sources, all B sources], not target views."""
    if masks.ndim != 5 or masks.shape[1:3] != (2, 1):
        raise ValueError('masks must be B,2,1,H,W')
    b = masks.shape[0]
    source_masks = masks.transpose(0, 1).reshape(2*b, *masks.shape[2:])
    conditions = {}
    for name, global_features in global_cache.items():
        refs = instance_cache[name]
        if refs.shape[0] != 2*b or global_features.shape[0] != b or refs.shape[1:] != global_features.shape[1:]:
            raise ValueError('Expected one matching source feature bank per instance')
        bank, mask, _ = masked_reference_bank(refs, source_masks)
        visual, visual_mask, positions = region_banks[name]
        conditions[name] = LayerCondition(
            instances=bank.reshape(2, b, *bank.shape[1:]).transpose(0, 1),
            instance_mask=mask.reshape(2, b, *mask.shape[1:]).transpose(0, 1),
            visual=visual, visual_mask=visual_mask, visual_positions=positions,
            num_views=num_views, cfg=cfg, enabled=enabled)
    return conditions
