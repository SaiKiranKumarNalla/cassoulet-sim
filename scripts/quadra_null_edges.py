"""Edge-width analysis for the Quadra null test (no GPU).

For a blurred step edge of contrast C, the maximum gradient is C / (sigma * sqrt(2 pi)). At the brain surface
(MOOSE organs label 4) the effective edge FWHM = 2.3548 * C / (sqrt(2 pi) * |grad|), with |grad| the mean
gradient magnitude on the one-voxel boundary shell and C = mean(inner shell) - mean(outer shell). The extra blur
of a simulated image over the input (both calibrated on synthetic spheres of known blur) is sqrt(FWHM_sim^2 - FWHM_input^2). Input noise affects both images
equally, unlike a least-squares fit of a blurred input, which is biased towards large blur by the input's noise.
"""

import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter

sys.path.insert(0, str(Path(__file__).parent))
from quadra_null_test import resample  # noqa: E402


def edge_fwhm(img, mask, voxel):
    g = np.gradient(gaussian_filter(img, 0.5), *voxel)
    gm = np.sqrt(sum(v * v for v in g))
    inner = mask & ~binary_erosion(mask, iterations=1)
    shell_in = binary_erosion(mask, iterations=6) & ~binary_erosion(mask, iterations=9)
    shell_out = binary_dilation(mask, iterations=9) & ~binary_dilation(mask, iterations=6)
    c = img[shell_in].mean() - img[shell_out].mean()
    return float(2.3548 * c / (np.sqrt(2 * np.pi) * gm[inner].mean())), float(c)


def calibration(voxel, fwhms=np.arange(2.0, 14.01, 1.0), radius_mm=60.0):
    """Measured edge FWHM for a sphere blurred by known FWHMs on this voxel grid (the measure is not linear)."""
    n = [int(2 * (radius_mm + 40) / v) for v in voxel]
    g = np.indices(n).astype("f4")
    m = np.sqrt(sum(((g[i] - n[i] / 2) * voxel[i]) ** 2 for i in range(3))) < radius_mm
    meas = [edge_fwhm(gaussian_filter(m * 5.0 + 0.5, [f / 2.3548 / v for v in voxel]), m, voxel)[0] for f in fwhms]
    return np.asarray(meas), fwhms


def main(out_dir, pet, labels, label=4):
    out = Path(out_dir)
    P = nib.load(pet)
    voxel = tuple(float(v) for v in P.header.get_zooms()[:3])
    mask = resample(nib.load(labels), P, order=0).astype(np.int16) == label
    ref = np.load(out / "input_suv.npy")
    cm, cf = calibration(voxel)
    cal = lambda x: float(np.interp(x, cm, cf))  # measured -> true Gaussian FWHM
    f_in, c_in = edge_fwhm(ref, mask, voxel)
    f_in = cal(f_in)
    res = dict(label=label, input_edge_fwhm_mm=round(f_in, 2), input_contrast=round(c_in, 3), variants={})
    for f in sorted(out.glob("sim_*.npy")):
        fs, cs = edge_fwhm(np.load(f), mask, voxel)
        fs = cal(fs)
        res["variants"][f.stem[4:]] = dict(edge_fwhm_mm=round(fs, 2), contrast=round(cs, 3),
                                          extra_blur_fwhm_mm=round(float(np.sqrt(max(fs**2 - f_in**2, 0))), 2))
    (out / "edges.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main(*sys.argv[1:4])
