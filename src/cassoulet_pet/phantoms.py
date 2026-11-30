"""Analytic activity / attenuation phantoms on a simulator grid."""

import numpy as np

from .physics.attenuation import MU_WATER_511
from .lesions import analytic_lesion, insert_analytic


def grid(shape, voxel_mm):
    """Centred grid: returns origin_mm and the X, Y, Z coordinate arrays (mm)."""
    origin = [-(n - 1) / 2 * v for n, v in zip(shape, voxel_mm)]
    axes = [np.arange(n) * v + o for n, v, o in zip(shape, voxel_mm, origin)]
    return origin, np.meshgrid(*axes, indexing="ij")


def cylinder(shape=(128, 128, 60), voxel_mm=(4.0, 4.0, 4.0), radius_mm=100.0, length_mm=180.0):
    """Uniform water cylinder. Returns (activity, mu, origin_mm)."""
    origin, (X, Y, Z) = grid(shape, voxel_mm)
    body = (X**2 + Y**2 <= radius_mm**2) & (np.abs(Z) <= length_mm / 2)
    return body.astype("f4"), (body * MU_WATER_511).astype("f4"), origin


IEC_SPHERES_MM = (10, 13, 17, 22, 28, 37)


def iec_like(
    shape=(128, 128, 60), voxel_mm=(4.0, 4.0, 4.0), sphere_to_background=4.0, cold_lung=True
):
    """NEMA IEC-like body: D-shaped body, six spheres on a 57.2 mm ring, optional cold lung insert.

    An approximation for simulation, not the exact NEMA drawing. Returns (activity, mu, origin_mm, spheres)
    where spheres lists (diameter_mm, centre_index).
    """
    origin, (X, Y, Z) = grid(shape, voxel_mm)
    lower = (X**2 + (Y + 0) ** 2 <= 147**2) & (Y >= 0)
    upper = (np.abs(X) <= 147) & (Y < 0) & (Y >= -77) | (
        (np.abs(X) - 70) ** 2 + (Y + 77) ** 2 <= 77**2
    ) & (Y < -77)
    body = (lower | upper) & (np.abs(Z) <= 90)
    act = body.astype("f4")
    mu = (body * MU_WATER_511).astype("f4")
    if cold_lung:
        lung = (X**2 + (Y + 0) ** 2 <= 25**2) & (np.abs(Z) <= 90)
        act[lung] = 0
        mu[lung] = 0.3 * MU_WATER_511
    spheres = []
    for k, d in enumerate(IEC_SPHERES_MM):
        ang = np.pi / 3 * k
        c_mm = np.array([57.2 * np.cos(ang), -57.2 * np.sin(ang), 0.0])
        c_idx = tuple((c_mm - np.asarray(origin)) / np.asarray(voxel_mm))
        les = analytic_lesion(
            c_idx, voxel_mm, 1.0, diameter_mm=d, contrast=sphere_to_background, cube_mm=0
        )
        act = insert_analytic(act, les)
        spheres.append((d, c_idx))
    return act, mu, origin, spheres


def recovery(image, spheres, voxel_mm, true_value):
    """Recovery coefficient per sphere: mean over the central half radius / true sphere activity."""
    idx = np.indices(image.shape).astype("f4")
    out = []
    for d, c in spheres:
        dist2 = sum(((idx[i] - c[i]) * voxel_mm[i]) ** 2 for i in range(3))
        r = max(d / 4, 0.75 * max(voxel_mm))  # at least the nearest voxels on coarse grids
        m = float(image[dist2 <= r**2].mean())
        out.append(dict(diameter_mm=d, mean=m, recovery=m / true_value))
    return out
