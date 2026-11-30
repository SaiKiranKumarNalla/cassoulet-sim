"""Lesion preparation and insertion into activity maps (NumPy, CPU).

Arrays are indexed (x, y, z); voxel sizes are (dx, dy, dz) in mm; positions are voxel indices (may be
fractional). All inserted lesions carry a partial-volume mask in [0, 1] obtained by sub-voxel sampling, and
are blended as ``result = background * (1 - mask) + lesion * mask``.

Two families (ported from the MATLAB CASSOULET simulator):

* mask-based lesions (``prepare_lesion_from_mask``): a segmented high-resolution lesion mask is resampled
  onto the PET grid with sub-voxel accuracy and filled as homogeneous, necrotic (cold core), crescent or
  textured (Voronoi clusters with shuffled uptake levels) uptake;
* analytic lesions (``analytic_lesion``): sphere, sphere with a cold core, crescent, optionally inside a cube
  of diluted background (porous-insert style), inserted with ``insert_analytic`` in "lesion", "background" or
  "both" mode.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage


@dataclass
class LesionPatch:
    values: np.ndarray        # lesion uptake for every voxel with mask > 0 (not pre-multiplied by mask)
    mask: np.ndarray          # partial-volume fraction in [0, 1]
    corner: tuple             # (i0, j0, k0) index of patch[0, 0, 0] in the image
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
def prepare_lesion_from_mask(mask_hr, voxel_hr_mm, centre, voxel_mm, background, contrast=4.0,
                             kind="homogeneous", upsample=8, necrosis_fraction=0.4, necrosis_contrast=0.0,
                             crescent_axis="y", texture_contrast=(2.0, 6.0), texture_clusters=6, seed=42):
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
        vals = _textured(frac, binary, boundary, background, voxel_mm, texture_contrast, texture_clusters, seed)
    else:
        raise ValueError(f"unknown lesion kind {kind!r}")
    stats = dict(kind=kind, volume_hr_mm3=float(mask_hr.sum() * np.prod(voxel_hr_mm)),
                 volume_pet_mm3=float(frac.sum() * np.prod(voxel_mm)), background=float(background),
                 contrast=float(contrast))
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
    for _ in range(1, n):                                       # maximin (k-means++ style) seed spread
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
def _default_core_diameter(d_mm):
    """Cold-core diameter used for a given sphere diameter (linear interpolation/extrapolation of a table)."""
    t, v = [10, 13, 17, 22, 28, 37], [6, 8, 11, 12, 17, 20]
    if d_mm < t[0]:
        val = v[0] + (v[1] - v[0]) / (t[1] - t[0]) * (d_mm - t[0])
    elif d_mm > t[-1]:
        val = v[-1] + (v[-1] - v[-2]) / (t[-1] - t[-2]) * (d_mm - t[-1])
    else:
        val = np.interp(d_mm, t, v)
    return max(float(val), 2.0)


@dataclass
class AnalyticLesion:
    values: np.ndarray
    sphere: np.ndarray       # partial-volume sphere fraction
    cube: np.ndarray         # soft cube mask
    corner: tuple
    stats: dict


def analytic_lesion(centre, voxel_mm, background, diameter_mm=17.0, shape="sphere", contrast=4.0,
                    cold_contrast=0.0, core_diameter_mm=None, crescent_axis="x", overlap_mm=1.5,
                    cube_mm=40.0, dilution=1.0, transition_mm=None, upsample=8):
    """Analytic sphere ("sphere"), sphere with cold core ("core") or crescent ("crescent"), with a cube.

    diameter_mm = 0 gives a cube only. ``dilution`` is the cube uptake relative to ``background`` (e.g. the
    fluid fraction of a porous insert). The cube edge is a linear ramp over ``transition_mm``.
    """
    dx = np.asarray(voxel_mm, dtype=float)
    r = diameter_mm / 2
    rc = (core_diameter_mm or _default_core_diameter(diameter_mm)) / 2 if diameter_mm > 0 else 0
    trans = float(dx.max()) if transition_mm is None else float(transition_mm)
    half_ext = max(cube_mm / 2, r) + trans + dx.max()
    rv = np.ceil(half_ext / dx).astype(int)
    c = np.round(centre).astype(int)
    corner = tuple(c - rv)
    coords = [(np.arange(-n, n + 1)) * d for n, d in zip(rv, dx)]
    X, Y, Z = np.meshgrid(*coords, indexing="ij")
    dist_face = np.minimum(np.minimum(cube_mm / 2 - abs(X), cube_mm / 2 - abs(Y)), cube_mm / 2 - abs(Z))
    cube = np.clip((dist_face + trans) / (2 * trans), 0, 1) if trans > 0 else (dist_face >= 0).astype(float)

    if diameter_mm <= 0:
        sphere = np.zeros(X.shape)
        hot = cold = np.zeros(X.shape, bool)
    else:
        u = max(int(upsample), 4)
        off = [((np.arange(u) + 0.5) / u - 0.5) * d for d in dx]
        sphere = np.zeros(X.shape)
        for ox in off[0]:
            for oy in off[1]:
                for oz in off[2]:
                    sphere += ((X + ox) ** 2 + (Y + oy) ** 2 + (Z + oz) ** 2) <= r * r
        sphere /= u ** 3
        d2 = X ** 2 + Y ** 2 + Z ** 2
        outer = d2 <= r * r
        if shape == "core":
            cold = d2 <= rc * rc
        elif shape == "crescent":
            shift = r - rc + overlap_mm
            S = {"x": X, "y": Y, "z": Z}
            S[crescent_axis] = S[crescent_axis] + shift
            cold = (S["x"] ** 2 + S["y"] ** 2 + S["z"] ** 2 <= rc * rc) & outer
        elif shape == "sphere":
            cold = np.zeros(X.shape, bool)
        else:
            raise ValueError("shape must be sphere, core or crescent")
        hot = outer & ~cold
    vals = np.full(X.shape, background, "f4")
    vals[cube > 0.5] = background * dilution
    vals[hot] = background * contrast
    vals[cold] = background * cold_contrast
    vals[(sphere > 0) & (sphere < 0.5) & ~hot & ~cold] = background * contrast
    vol = float(sphere.sum() * dx.prod())
    ideal = 4 / 3 * np.pi * r ** 3
    stats = dict(diameter_mm=diameter_mm, shape=shape, core_diameter_mm=2 * rc, cube_mm=cube_mm,
                 sphere_volume_mm3=vol, sphere_volume_error_pct=100 * abs(vol - ideal) / max(ideal, 1e-12),
                 background=float(background), contrast=contrast, dilution=dilution)
    return AnalyticLesion(vals, sphere.astype("f4"), cube.astype("f4"), corner, stats)


def insert_analytic(image, lesion, mode="lesion", background=None):
    """Insert an AnalyticLesion. mode: "lesion" (sphere only), "background" (cube only) or "both"."""
    image = np.asarray(image, dtype="f4")
    bgv = lesion.stats["background"] if background is None else background
    cube_val = np.full(lesion.cube.shape, bgv * lesion.stats["dilution"], "f4")
    if mode == "lesion":
        return _blend(image, lesion.values, lesion.sphere, lesion.corner)
    if mode == "background":
        return _blend(image, cube_val, lesion.cube * (1 - lesion.sphere), lesion.corner)
    if mode == "both":
        mid = _blend(image, cube_val, lesion.cube, lesion.corner)
        return _blend(mid, lesion.values, lesion.sphere, lesion.corner)
    raise ValueError("mode must be lesion, background or both")
