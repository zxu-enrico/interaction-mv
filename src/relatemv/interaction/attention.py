"""Parallel instance and interaction reference attention, without learned A/B IDs."""
from __future__ import annotations
import copy
from dataclasses import dataclass
import math
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from .spiral_rope import rotate_interaction_qk


@dataclass
class LayerCondition:
    """Only source-view visual evidence; padding is excluded from both readers."""
    instances: Tensor             # B,2,S,C, independently encoded visible instances
    instance_mask: Tensor         # B,2,S
    visual: Tensor                # B,R,C, concatenated independently prompted source regions
    visual_mask: Tensor           # B,R
    visual_indices: Tensor        # B,R, original row-major cell per region token
    grid_side: int                # native source and target feature grids at this layer
    num_views: int
    cfg: bool = False
    enabled: Tensor | None = None

    def expanded(self, target_batch: int) -> tuple[dict[str, Tensor], Tensor]:
        batch = self.instances.shape[0]
        if self.instances.ndim != 4 or self.instances.shape[1] != 2:
            raise ValueError('Expected B,2,S,C instance features')
        if self.instance_mask.shape != self.instances.shape[:3]:
            raise ValueError('Instance mask shape mismatch')
        if self.visual.ndim != 3 or self.visual.shape[0] != batch or self.visual_mask.shape != self.visual.shape[:2]:
            raise ValueError('Interaction visual/mask shape mismatch')
        if self.visual.shape[-1] != self.instances.shape[-1]:
            raise ValueError('Reference channel mismatch')
        expected = batch * self.num_views * (2 if self.cfg else 1)
        if self.num_views < 1 or target_batch != expected:
            raise ValueError(f'Condition/view/CFG batch mismatch: {target_batch} != {expected}')
        values = {}
        if self.visual_indices.shape != self.visual_mask.shape or self.visual_indices.dtype != torch.long:
            raise ValueError('Each interaction token needs its original source cell index')
        for name in ('instances', 'instance_mask', 'visual', 'visual_mask', 'visual_indices'):
            value = getattr(self, name).repeat_interleave(self.num_views, dim=0)
            values[name] = torch.cat([torch.zeros_like(value), value], dim=0) if self.cfg else value
        enabled = (torch.ones(batch, device=self.instances.device, dtype=torch.bool)
                   if self.enabled is None else self.enabled.bool())
        if enabled.shape != (batch,):
            raise ValueError('Condition enable flag must have shape B')
        enabled = enabled.repeat_interleave(self.num_views)
        if self.cfg:
            enabled = torch.cat([torch.zeros_like(enabled), enabled])
        return values, enabled


def masked_attention(query: Tensor, key: Tensor, value: Tensor, valid: Tensor) -> Tensor:
    """Standard softmax over reference keys; safely skip empty source banks."""
    if key.shape[-2] == 0:
        return torch.zeros_like(query)
    any_valid = valid.any(-1)
    safe = valid.clone()
    safe[:, 0] |= ~any_valid
    key = key.masked_fill(~valid[:, None, :, None], 0)
    value = value.masked_fill(~valid[:, None, :, None], 0)
    out = F.scaled_dot_product_attention(query, key, value,
        attn_mask=safe[:, None, None, :], dropout_p=0.0)
    return out * any_valid[:, None, None, None].to(out.dtype)


def _match_chunk(query: Tensor, key: Tensor, valid: Tensor) -> Tensor:
    # Each reference token competes across positions of ONE target view.
    with torch.autocast(device_type=query.device.type, enabled=False):
        scores = torch.matmul(key.float(), query.float().transpose(-1, -2)) / math.sqrt(query.shape[-1])
        response = scores.softmax(dim=-1)
        return (response * valid[:, None, :, None]).sum(dim=2).mean(dim=1)


def instance_relevance(query: Tensor, key: Tensor, valid: Tensor, chunk_size: int = 128) -> Tensor:
    """Mean AFTER matching, not a pooled-feature router; shape B,N_target."""
    if chunk_size < 1:
        raise ValueError('match_chunk_size must be positive')
    total = query.new_zeros((query.shape[0], query.shape[-2]), dtype=torch.float32)
    for start in range(0, key.shape[-2], chunk_size):
        k, mask = key[:, :, start:start+chunk_size], valid[:, start:start+chunk_size]
        # Exact reduction with bounded saved activations; no sampling approximation.
        if torch.is_grad_enabled() and (query.requires_grad or key.requires_grad):
            part = checkpoint(_match_chunk, query, k, mask, use_reentrant=False)
        else:
            part = _match_chunk(query, k, mask)
        total = total + part
    return total / valid.sum(-1).clamp_min(1)[:, None]


class ReferenceReader(nn.Module):
    def __init__(self, dim: int, inner_dim: int, heads: int):
        super().__init__()
        if inner_dim % heads:
            raise ValueError('inner_dim must be divisible by heads')
        self.heads, self.head_dim = heads, inner_dim // heads
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=True)

    def heads_of(self, tensor: Tensor) -> Tensor:
        return tensor.reshape(tensor.shape[0], tensor.shape[1], self.heads, self.head_dim).transpose(1, 2)

    def copy_reference(self, processor):
        for ours, source in [('to_q', 'to_q_ref'), ('to_k', 'to_k_ref'),
                             ('to_v', 'to_v_ref'), ('to_out', 'to_out_ref')]:
            module = getattr(processor, source)
            if source == 'to_out_ref': module = module[0]
            setattr(self, ours, copy.deepcopy(module).float().requires_grad_(True))

    def forward(self, query: Tensor, reference: Tensor, valid: Tensor, *, source_indices=None, grid_side=None) -> Tensor:
        reference = reference.masked_fill(~valid[..., None], 0)
        q, k = self.heads_of(self.to_q(query)), self.heads_of(self.to_k(reference))
        if source_indices is not None and reference.shape[1]:
            q, k = rotate_interaction_qk(q, k, source_indices.masked_fill(~valid, 0), grid_side)
        attended = masked_attention(q, k, self.heads_of(self.to_v(reference)), valid)
        output = self.to_out(attended.transpose(1, 2).flatten(2))
        # Copied output bias must not inject evidence into CFG or empty source banks.
        return output * valid.any(-1)[:, None, None].to(output.dtype)


class InteractionLayer(nn.Module):
    """IARA and Interaction Ref read the SAME normalized target query in parallel.

    No ID/role embeddings, pooled router, skip classifier, joint self-attention,
    auxiliary text tokens, or interaction spatial gate.
    """
    def __init__(self, dim: int, inner_dim: int | None = None, heads: int = 8,
                 match_chunk_size: int = 128):
        super().__init__()
        inner_dim = dim if inner_dim is None else inner_dim
        if match_chunk_size < 1:
            raise ValueError('match_chunk_size must be positive')
        self.instance_reader = ReferenceReader(dim, inner_dim, heads)
        self.interaction_reader = ReferenceReader(dim, inner_dim, heads)
        self.match_q = nn.Linear(dim, inner_dim, bias=False)
        self.match_k = nn.Linear(dim, inner_dim, bias=False)
        self.match_chunk_size = match_chunk_size
        self.instance_gate = nn.Parameter(torch.zeros(()))
        self.interaction_gate = nn.Parameter(torch.zeros(()))

    def copy_reference(self, processor):
        self.instance_reader.copy_reference(processor)
        self.interaction_reader.copy_reference(processor)
        self.match_q = copy.deepcopy(processor.to_q_ref).float().requires_grad_(True)
        self.match_k = copy.deepcopy(processor.to_k_ref).float().requires_grad_(True)

    def instance_weights(self, query: Tensor, refs: Tensor, mask: Tensor) -> Tensor:
        q = self.instance_reader.heads_of(self.match_q(query))
        scores = []
        for i in range(2):
            reference = refs[:, i].masked_fill(~mask[:, i, :, None], 0)
            key = self.instance_reader.heads_of(self.match_k(reference))
            scores.append(instance_relevance(q, key, mask[:, i], self.match_chunk_size))
        relevance = torch.stack(scores, dim=-1)
        return (relevance / relevance.sum(-1, keepdim=True).clamp_min(1e-8)).to(query.dtype)

    def forward(self, query: Tensor, base: Tensor, condition: LayerCondition,
                use_instances: bool = True, use_interaction: bool = True) -> Tensor:
        if query.shape != base.shape:
            raise ValueError('Query and residual must have the same target grid')
        c, enabled = condition.expanded(query.shape[0])
        output = base
        if use_instances:
            mask = c['instance_mask'].bool() & enabled[:, None, None]
            weights = self.instance_weights(query, c['instances'], mask)
            mixture = torch.zeros_like(base)
            for i in range(2):
                branch = self.instance_reader(query, c['instances'][:, i], mask[:, i])
                mixture = mixture + weights[:, :, i:i+1] * branch
            output = output + self.instance_gate.tanh() * mixture
        if use_interaction:
            valid = c['visual_mask'].bool() & enabled[:, None]
            # Never query the already instance-updated output: this is a parallel branch.
            interaction = self.interaction_reader(query, c['visual'], valid,
                source_indices=c['visual_indices'], grid_side=condition.grid_side)
            output = output + self.interaction_gate.tanh() * interaction
        return output.to(base.dtype)
