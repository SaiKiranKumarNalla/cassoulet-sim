"""Analytic lesions: sphere, cold-core sphere and crescent, optionally inside a diluted cube."""

from dataclasses import dataclass

import numpy as np

from .common import _blend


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
    sphere: np.ndarray  # partial-volume sphere fraction
    cube: np.ndarray  # soft cube mask
    corner: tuple
    stats: dict


def analytic_lesion(
    centre,
    voxel_mm,
    background,
    diameter_mm=17.0,
    shape="sphere",
    contrast=4.0,
    cold_contrast=0.0,
    core_diameter_mm=None,
    crescent_axis="x",
    overlap_mm=1.5,
    cube_mm=40.0,
    dilution=1.0,
    transition_mm=None,
    upsample=8,
):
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
    dist_face = np.minimum(
        np.minimum(cube_mm / 2 - abs(X), cube_mm / 2 - abs(Y)), cube_mm / 2 - abs(Z)
    )
    cube = (
        np.clip((dist_face + trans) / (2 * trans), 0, 1)
        if trans > 0
        else (dist_face >= 0).astype(float)
    )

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
        sphere /= u**3
        d2 = X**2 + Y**2 + Z**2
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
    ideal = 4 / 3 * np.pi * r**3
    stats = dict(
        diameter_mm=diameter_mm,
        shape=shape,
        core_diameter_mm=2 * rc,
        cube_mm=cube_mm,
        sphere_volume_mm3=vol,
        sphere_volume_error_pct=100 * abs(vol - ideal) / max(ideal, 1e-12),
        background=float(background),
        contrast=contrast,
        dilution=dilution,
    )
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
