"""Random permutation of the Z, Y, and X axes of a cubic-FOV crop.

Sampling is uniform over the 6 axis orders, identity included.  The finest
native axis (smallest voxel size -- the highest-resolution dimension) therefore
lands on network z, y, or x equally often, instead of staying in the
orientation stored on disk (xy for anisotropic serial-section EM).

The fine field of view must be cubic (``patch_size`` and ``pixel_size`` both
cubic; :class:`~ncntm.datamodules.joint3d.Joint3DDataModule` raises
``ValueError`` otherwise), so a permutation is a pure reorientation: spatial
arrays and the native ``(z, y, x)`` voxel-size vector move together.  The text
prompt carries no spacing and is left as is.

Run this **after** :class:`~ncntm.transforms.fine_grid.ToFineGridd` and
:class:`~ncntm.transforms.degrade.RandResolutionDegraded`.  The joint
datamodule attaches it to train crops only.  The network image is already on
the cubic fine grid (its shape is unchanged); the recon target, which may
still be anisotropic, is permuted with it.  Section degradation has already been applied on the native
section axis, and that axis moves with the permutation.
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
import torch
from monai.config import KeysCollection
from monai.transforms import MapTransform, Randomizable

# Output axis i reads input axis ``perm[i]`` (``np.transpose`` / ``Tensor.permute``
# convention on the spatial axes).
_ZYX_PERMS: Tuple[Tuple[int, int, int], ...] = (
    (0, 1, 2),
    (0, 2, 1),
    (1, 0, 2),
    (1, 2, 0),
    (2, 0, 1),
    (2, 1, 0),
)

# Sample key that forces permutation ``_ZYX_PERMS[i]`` instead of a random draw.
# The batch sampler sets it so every sample of one batch shares an orientation
# (see ``Joint3DDataModule``); the transform pops it before collation.
ZYX_PERM_KEY = "zyx_perm"
N_ZYX_PERMS = len(_ZYX_PERMS)


def _permute_spatial(val, perm: Tuple[int, int, int]):
    """Permute the last three axes of a tensor or ndarray.  ``perm[i]`` is the
    old spatial axis that becomes new spatial axis ``i``."""
    if isinstance(val, torch.Tensor):
        if val.ndim < 3:
            return val
        nd = val.ndim
        axes = tuple(range(nd - 3)) + tuple(nd - 3 + p for p in perm)
        return val.permute(*axes).contiguous()
    if isinstance(val, np.ndarray):
        if val.ndim < 3:
            return val
        nd = val.ndim
        axes = tuple(range(nd - 3)) + tuple(nd - 3 + p for p in perm)
        return np.ascontiguousarray(np.transpose(val, axes))
    return val


class RandTransposeZYXd(MapTransform, Randomizable):
    """Randomly permute Z, Y, and X so the finest native axis is augmented.

    Args:
        keys: Spatial arrays to permute together (image, recon target, label).
        native_resolution: Voxel size ``(z, y, x)`` nm of those arrays **before**
            permutation.
        allow_missing_keys: Skip keys that are absent from the sample.

    A sample that carries ``ZYX_PERM_KEY`` (an index into the six axis orders)
    uses that permutation and the key is removed; otherwise one is drawn at
    random.  Labels stay on the native grid, so a labeled anisotropic batch only
    stacks when all of its samples share one permutation.
    """

    def __init__(
        self,
        keys: KeysCollection,
        native_resolution: Sequence[float],
        allow_missing_keys: bool = False,
        in_plane_only: bool = False,
    ) -> None:
        super().__init__(keys, allow_missing_keys=allow_missing_keys)
        if len(native_resolution) < 3:
            raise ValueError(
                "native_resolution must be (z, y, x) nm; "
                f"got {list(native_resolution)!r}."
            )
        self.native_resolution = tuple(float(r) for r in native_resolution[:3])
        self.in_plane_only = bool(in_plane_only)
        self._perm: Tuple[int, int, int] = (0, 1, 2)

    def randomize(self, data=None) -> None:
        n = 2 if self.in_plane_only else len(_ZYX_PERMS)
        self._perm = _ZYX_PERMS[int(self.R.randint(0, n))]

    def __call__(self, data: Dict) -> Dict:
        d = dict(data)
        forced = d.pop(ZYX_PERM_KEY, None)
        if forced is None:
            self.randomize()
            perm = self._perm
        else:
            n = 2 if self.in_plane_only else len(_ZYX_PERMS)
            perm = _ZYX_PERMS[int(forced) % n]
        if perm != (0, 1, 2):
            for key in self.key_iterator(d):
                d[key] = _permute_spatial(d[key], perm)
        return d


__all__ = ["RandTransposeZYXd", "ZYX_PERM_KEY", "N_ZYX_PERMS"]
