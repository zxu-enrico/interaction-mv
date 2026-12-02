"""Spiral RoPE for a dense target grid and sparse cells of the source grid.

DiT frequency layout: https://github.com/huajianduzhuo-code/Spiral_RoPE/tree/main/rope_dit
"""
from functools import lru_cache
import math

import torch
from torch import Tensor


DIRECTIONS = 8
THETA = 10000.0
FREQUENCY_SCALE = 1.5


@lru_cache(maxsize=16)
@torch.inference_mode(False)
@torch.no_grad()
def _grid_phases(side: int, head_dim: int, device: torch.device, dtype: torch.dtype):
    if side < 1 or head_dim < 4 or head_dim % 4:
        raise ValueError('2D Spiral RoPE requires a positive grid size and head width divisible by four')
    # The published DiT schedule interleaves groups of two complex pairs on each axis.
    # Narrow heads use the largest compatible number of complete direction groups.
    rotations = next(r for r in range(DIRECTIONS // 2, 0, -1) if r == 1 or head_dim % (8*r) == 0)
    pairs_per_axis = head_dim // 4
    pair = torch.arange(head_dim // 2, device=device)
    frequency = FREQUENCY_SCALE * THETA ** (-(pair % pairs_per_axis).float() / pairs_per_axis)
    angle = ((pair // 2) % rotations).float() * (math.pi / (2 * rotations))
    center = (side - 1) / 2
    coordinate = torch.arange(side, device=device, dtype=torch.float32) - center
    row, column = torch.meshgrid(coordinate, coordinate, indexing='ij')
    x, y = column.reshape(-1, 1), row.reshape(-1, 1)
    # The official code rotates linear row/column frequency maps about the grid
    # center using bilinear interpolation and border padding. Evaluating those
    # linear maps at the clamped coordinates gives the same phases directly.
    row_rotated = angle.sin() * x + angle.cos() * y
    column_rotated = angle.cos() * x - angle.sin() * y
    projected = torch.where(pair < pairs_per_axis, row_rotated, column_rotated)
    phase = (projected + center).clamp(0, side - 1) * frequency
    return phase.cos().to(dtype), phase.sin().to(dtype)


def _rotate(tensor: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    real, imag = tensor.unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((real * cos - imag * sin, real * sin + imag * cos), dim=-1).flatten(-2)


def rotate_interaction_qk(query: Tensor, key: Tensor, source_indices: Tensor, grid_side: int):
    """Apply the full grid to Q and original row-major source indices to K."""
    if query.shape[-2] != grid_side**2 or source_indices.shape != (key.shape[0], key.shape[-2]):
        raise ValueError('Target grid or source indices do not match the interaction projections')
    cos, sin = _grid_phases(grid_side, query.shape[-1], query.device, query.dtype)
    source_shape = (key.shape[0], 1, key.shape[-2], key.shape[-1] // 2)
    flat_indices = source_indices.reshape(-1)
    key_cos = cos.index_select(0, flat_indices).reshape(source_shape)
    key_sin = sin.index_select(0, flat_indices).reshape(source_shape)
    return _rotate(query, cos, sin), _rotate(key, key_cos, key_sin)
