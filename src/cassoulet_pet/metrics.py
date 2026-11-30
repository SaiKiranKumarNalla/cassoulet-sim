"""Image quality metrics for simulated scans (NumPy)."""

import numpy as np


def roi_mean(image, mask):
    return float(np.asarray(image)[mask].mean())


def coefficient_of_variation(image, mask):
    """Voxel COV (%) inside a uniform region: std / mean * 100."""
    v = np.asarray(image)[mask]
    return float(v.std() / v.mean() * 100)


def contrast_recovery(image, lesion_mask, background_mask, true_ratio):
    """Hot-contrast recovery (%): (C_lesion / C_bg - 1) / (true_ratio - 1) * 100 (NEMA NU 2 style)."""
    r = roi_mean(image, lesion_mask) / roi_mean(image, background_mask)
    return float((r - 1) / (true_ratio - 1) * 100)


def ensemble_noise(images, mask=None):
    """Across-realisation noise: mean voxel std / mean (%) over ``mask`` from a stack of images."""
    stack = np.stack([np.asarray(i) for i in images])
    std, mean = stack.std(0, ddof=1), stack.mean(0)
    m = mask if mask is not None else mean > 0.1 * mean.max()
    return float((std[m] / mean[m]).mean() * 100)


def sphere_mask(shape, centre_index, voxel_mm, radius_mm):
    idx = np.indices(shape).astype("f4")
    d2 = sum(((idx[i] - centre_index[i]) * voxel_mm[i]) ** 2 for i in range(3))
    mask = d2 <= radius_mm**2
    if not mask.any():  # sphere smaller than a voxel: use the voxel containing the centre
        mask[tuple(int(round(c)) for c in centre_index)] = True
    return mask
