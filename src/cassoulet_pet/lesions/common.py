"""Shared lesion containers, local background statistics and partial-volume blending."""

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage


@dataclass
class LesionPatch:
    values: np.ndarray  # lesion uptake for every voxel with mask > 0 (not pre-multiplied by mask)
    mask: np.ndarray  # partial-volume fraction in [0, 1]
    corner: tuple  # (i0, j0, k0) index of patch[0, 0, 0] in the image
    stats: dict = field(default_factory=dict)


# ------------------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------------------
def local_background(image, centre, voxel_mm, half_width_mm=15.0):
    """Mean / median / max of a (2 x half_width) mm box around ``centre`` (voxel index)."""
    hw = [int(round(half_width_mm / v)) for v in voxel_mm]
    c = [int(round(t)) for t in centre]
    sl = tuple(slice(max(0, ci - h), min(n, ci + h + 1)) for ci, h, n in zip(c, hw, image.shape))
    patch = image[sl]
    return dict(mean=float(patch.mean()), median=float(np.median(patch)), max=float(patch.max()))


def _core_by_distance(binary, fraction):
    idx = np.argwhere(binary)
    if len(idx) == 0:
        return np.zeros_like(binary)
    d = np.linalg.norm(idx - idx.mean(0), axis=1)
    n = int(round(len(idx) * fraction))
    core = np.zeros_like(binary)
    sel = idx[np.argsort(d, kind="stable")[:n]]
    core[tuple(sel.T)] = True
    return core


def _blend(image, values, mask, corner):
    out = image.copy()
    src, dst = [], []
    for c, n, N in zip(corner, mask.shape, image.shape):
        lo, hi = max(c, 0), min(c + n, N)
        if hi <= lo:
            return out
        dst.append(slice(lo, hi))
        src.append(slice(lo - c, hi - c))
    src, dst = tuple(src), tuple(dst)
    m = np.clip(mask[src], 0, 1)
    out[dst] = image[dst] * (1 - m) + values[src] * m
    return out


# ------------------------------------------------------------------------------------------------------------
# mask-based lesions
# ------------------------------------------------------------------------------------------------------------
