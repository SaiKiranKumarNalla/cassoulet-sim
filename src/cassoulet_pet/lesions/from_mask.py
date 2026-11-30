"""Mask-based lesions: resample a segmented lesion and fill it (homogeneous, necrotic, crescent, textured)."""

import numpy as np
from scipy import ndimage

from .common import LesionPatch, _blend, _core_by_distance


def prepare_lesion_from_mask(
    mask_hr,
    voxel_hr_mm,
    centre,
    voxel_mm,
    background,
    contrast=4.0,
    kind="homogeneous",
    upsample=8,
    necrosis_fraction=0.4,
    necrosis_contrast=0.0,
    crescent_axis="y",
    texture_contrast=(2.0, 6.0),
    texture_clusters=6,
    seed=42,
):
    """Resample a binary high-resolution lesion mask onto the PET grid and fill it with uptake.

    mask_hr : binary 3D array (x, y, z) with voxel size ``voxel_hr_mm``
    centre : target lesion centre on the PET grid (voxel index)
    background : local background uptake; the lesion uptake is ``contrast * background``
    kind : "homogeneous" | "necrotic" | "crescent" | "textured"
    """
    mask_hr = np.asarray(mask_hr) > 0.5
    idx = np.argwhere(mask_hr)
    if len(idx) == 0:
        raise ValueError("empty lesion mask")
    hr_centroid = idx.mean(0)
    span = (idx.max(0) - idx.min(0) + 1) * np.asarray(voxel_hr_mm) / np.asarray(voxel_mm)
    half = np.maximum(np.ceil(span * 0.75).astype(int), 2)
    c = np.round(centre).astype(int)
    corner = tuple(c - half)
    shape = tuple(2 * half + 1)

    # Sub-voxel sample centres, mapped into the HR mask (linear interpolation, threshold 0.5).
    u = int(upsample)
    axes = []
    for n, lo, vp, vh, cen, hc in zip(shape, corner, voxel_mm, voxel_hr_mm, centre, hr_centroid):
        g = lo - 0.5 + (np.arange(n * u) + 0.5) / u
        axes.append((g - cen) * (vp / vh) + hc)
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    sub = ndimage.map_coordinates(mask_hr.astype("f4"), [X, Y, Z], order=1, cval=0.0) > 0.5
    frac = sub.reshape(shape[0], u, shape[1], u, shape[2], u).mean(axis=(1, 3, 5))

    hot = background * contrast
    binary = frac >= 0.5
    boundary = (frac > 0) & (frac < 0.5)
    vals = np.zeros(shape, "f4")
    if kind == "homogeneous":
        vals[frac > 0] = hot
    elif kind == "necrotic":
        core = _core_by_distance(binary, necrosis_fraction)
        vals[binary & ~core] = hot
        vals[core] = background * necrosis_contrast
        vals[boundary] = hot
    elif kind == "crescent":
        ax = "xyz".index(crescent_axis)
        pts = np.argwhere(binary)
        coord = pts[:, ax] - pts[:, ax].mean()
        n_cold = int(round(len(pts) * necrosis_fraction))
        cold = pts[np.argsort(coord, kind="stable")[:n_cold]]
        vals[binary] = hot
        vals[tuple(cold.T)] = background * necrosis_contrast
        vals[boundary] = hot
    elif kind == "textured":
        vals = _textured(
            frac, binary, boundary, background, voxel_mm, texture_contrast, texture_clusters, seed
        )
    else:
        raise ValueError(f"unknown lesion kind {kind!r}")
    stats = dict(
        kind=kind,
        volume_hr_mm3=float(mask_hr.sum() * np.prod(voxel_hr_mm)),
        volume_pet_mm3=float(frac.sum() * np.prod(voxel_mm)),
        background=float(background),
        contrast=float(contrast),
    )
    return LesionPatch(vals, frac.astype("f4"), corner, stats)


def _textured(frac, binary, boundary, background, voxel_mm, crange, n, seed):
    cr_min, cr_max = crange
    rng = np.random.default_rng(seed)
    levels = np.array([(cr_min + cr_max) / 2]) if n < 2 else np.linspace(cr_min, cr_max, n)
    n = len(levels)
    pts = np.argwhere(binary)
    out = np.zeros(frac.shape, "f4")
    if len(pts) == 0:
        return out
    pmm = pts * np.asarray(voxel_mm)
    seeds = [int(rng.integers(len(pts)))]
    dmin = np.full(len(pts), np.inf)
    for _ in range(1, n):  # maximin (k-means++ style) seed spread
        dmin = np.minimum(dmin, ((pmm - pmm[seeds[-1]]) ** 2).sum(1))
        seeds.append(int(np.argmax(dmin)))
    smm = pmm[seeds]
    label = np.argmin(((pmm[:, None] - smm[None]) ** 2).sum(2), axis=1)
    assigned = levels[rng.permutation(n)]
    hard = np.zeros(frac.shape)
    hard[tuple(pts.T)] = assigned[label]
    vol = frac.sum() * np.prod(voxel_mm)
    eff_d = (vol * 6 / np.pi) ** (1 / 3)
    sig_mm = max(0.25 * eff_d / n, 0.5 * float(np.mean(voxel_mm)))
    padded = np.where(binary, hard, hard[binary].mean())
    smooth = ndimage.gaussian_filter(padded, [sig_mm / v for v in voxel_mm])
    field_ = np.zeros(frac.shape)
    field_[binary] = smooth[binary]
    m = field_[binary].mean()
    if m > 1e-12:
        field_[binary] *= ((cr_min + cr_max) / 2) / m
    field_[binary] = np.clip(field_[binary], cr_min, cr_max)
    bpts = np.argwhere(boundary)
    if len(bpts):
        bl = np.argmin((((bpts * np.asarray(voxel_mm))[:, None] - smm[None]) ** 2).sum(2), axis=1)
        field_[tuple(bpts.T)] = assigned[bl]
    out = (field_ * background).astype("f4")
    out[frac == 0] = 0
    return out


def insert_lesion(image, patch):
    """Blend a LesionPatch into ``image`` (returns a new array)."""
    return _blend(np.asarray(image, dtype="f4"), patch.values, patch.mask, patch.corner)


# ------------------------------------------------------------------------------------------------------------
# analytic lesions
# ------------------------------------------------------------------------------------------------------------
