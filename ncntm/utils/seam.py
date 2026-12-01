"""Patch-seam statistics for volumes decoded in ``patch``-sized tiles.

The VoxelDiT2-3D head decodes the volume from 16^3 tokens.  A tile decoder can
leave a period-16 lattice: neighbouring voxels that straddle a tile boundary
differ more than neighbouring voxels inside a tile.  Both helpers compare the
mean squared one-voxel difference *across* tile boundaries with the same
quantity at interior phases (``patch/4``, ``patch/2``, ``3 patch/4``), so they
need no target and do not fight real boundaries, which are equally likely at
every phase.
"""

from __future__ import annotations

from typing import Sequence, Tuple, Union

import torch

Patch = Union[int, Sequence[int]]


def _patch3(patch: Patch) -> Tuple[int, int, int]:
    if isinstance(patch, int):
        return (patch, patch, patch)
    p = tuple(int(v) for v in patch)
    if len(p) != 3:
        raise ValueError(f"patch must be an int or 3 ints, got {patch!r}.")
    return p  # type: ignore[return-value]


def _pair_msd(x: torch.Tensor, axis: int, start: int, patch: int, prob: bool):
    """Mean squared difference of voxels ``(i - 1, i)`` for ``i = start, start + patch, ...``."""
    n = x.shape[axis]
    hi = torch.arange(start, n, patch, device=x.device)
    hi = hi[hi >= 1]
    if hi.numel() == 0:
        return None
    a, b = x.index_select(axis, hi), x.index_select(axis, hi - 1)
    if prob:
        a, b = a.sigmoid(), b.sigmoid()
    return (a.float() - b.float()).pow(2).mean()


def _seam_and_interior(x: torch.Tensor, axis: int, patch: int, prob: bool):
    seam = _pair_msd(x, axis, patch, patch, prob)
    inner = [
        _pair_msd(x, axis, s, patch, prob)
        for s in (patch // 4, patch // 2, (3 * patch) // 4)
        if 1 <= s < patch
    ]
    inner = [v for v in inner if v is not None]
    if seam is None or not inner:
        return None
    return seam, torch.stack(inner).mean()


def seam_excess(x: torch.Tensor, patch: Patch = 16, *, prob: bool = True) -> torch.Tensor:
    """``relu(seam - interior)`` averaged over z, y, x (interior is detached).

    ``x``: ``[B, C, D, H, W]`` logits (``prob=True`` takes their sigmoid) or
    values.  Zero when tile boundaries are no rougher than the interior.
    """
    terms = []
    for axis, p in zip((-3, -2, -1), _patch3(patch)):
        if p <= 1 or x.shape[axis] <= p:
            continue
        pair = _seam_and_interior(x, axis, p, prob)
        if pair is not None:
            terms.append(torch.relu(pair[0] - pair[1].detach()))
    if not terms:
        return x.new_zeros(())
    return torch.stack(terms).mean()


@torch.no_grad()
def seam_ratio(x: torch.Tensor, patch: Patch = 16, *, prob: bool = True) -> float:
    """``seam / interior`` mean squared one-voxel difference (1.0 = no lattice).

    About 1 for a clean volume; the epoch-9 affinity head of the run that
    motivated this measured 2.1 on held-out crops.
    """
    ratios = []
    for axis, p in zip((-3, -2, -1), _patch3(patch)):
        if p <= 1 or x.shape[axis] <= p:
            continue
        pair = _seam_and_interior(x, axis, p, prob)
        if pair is not None:
            ratios.append((pair[0] / pair[1].clamp_min(1e-12)).item())
    return float(sum(ratios) / len(ratios)) if ratios else float("nan")
