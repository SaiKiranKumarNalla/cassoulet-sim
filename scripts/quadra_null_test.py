"""Quadra null test: a measured clinical image goes in, CASSOULET simulates and reconstructs it, compare with the input.

Two forward models, both reconstructed on the input's own grid:
  full : full acquisition physics (positron range, non-collinearity, detector blur, DOI), vendor-like
         reconstruction (TOF OSEM 4 x 5 with resolution model, 2 mm Gaussian). Measures the DOUBLE BLUR that
         results when an already-blurred image is used as the truth.
  B    : resolution effects switched off in the forward model, OSEM 4 x 5 without resolution model and no
         post-filter. The input already carries the scanner's resolution, so only noise is added.

Metrics against the input: organ SUVmean ratio (MOOSE labels), liver noise (COV), and the extra blur FWHM:
the Gaussian that, applied to the input, best matches the simulated image in least squares within the body.

Count level: estimated from injected activity, uptake time, scan time and the published Quadra sensitivity;
every factor is an assumption and is recorded in the output.
"""

import argparse
import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter, map_coordinates

import cassoulet_pet as cp
from cassoulet_pet.physics.attenuation import ct_to_mu511

FWHM2SIG = 1 / 2.3548


def resample(src, ref, order):
    """Values of NIfTI ``src`` on the voxel grid of NIfTI ``ref``."""
    M = np.linalg.inv(src.affine) @ ref.affine
    data = np.asarray(src.dataobj, dtype="f4")
    out = np.empty(ref.shape, "f4")
    ii, jj = np.meshgrid(np.arange(ref.shape[0]), np.arange(ref.shape[1]), indexing="ij")
    for k in range(ref.shape[2]):  # slice-wise to keep memory low
        p = np.stack([ii.ravel(), jj.ravel(), np.full(ii.size, k)]).astype("f4")
        q = M[:3, :3] @ p + M[:3, 3:4]
        out[:, :, k] = map_coordinates(data, q, order=order, mode="constant", cval=-1000 if order else 0).reshape(ii.shape)
    return out


def to_scanner(a):
    """NIfTI (RAS, x left->right flipped by affine) to a C-ordered (x, y, z) array; orientation is irrelevant for
    the metrics as long as input and output share it, so only the voxel order is kept."""
    return np.ascontiguousarray(a, dtype="f4")


def extra_blur(ref, img, mask, voxel, fwhms=np.arange(0.0, 6.01, 0.25)):
    errs = []
    for f in fwhms:
        g = gaussian_filter(ref, [f * FWHM2SIG / v for v in voxel]) if f > 0 else ref
        errs.append(float(np.mean((g[mask] - img[mask]) ** 2)))
    i = int(np.argmin(errs))
    if 0 < i < len(errs) - 1:  # parabolic refinement
        y0, y1, y2 = errs[i - 1 : i + 2]
        d = (y0 - y2) / (2 * (y0 - 2 * y1 + y2))
        return float(fwhms[i] + d * (fwhms[1] - fwhms[0])), errs
    return float(fwhms[i]), errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pet", required=True)
    ap.add_argument("--ct", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--weight-kg", type=float, required=True)
    ap.add_argument("--injected-mbq", type=float, required=True)
    ap.add_argument("--uptake-min", type=float, required=True)
    ap.add_argument("--scan-min", type=float, default=10.0)  # assumption, not in the dataset
    ap.add_argument("--n-lors", type=int, default=10_000_000)
    ap.add_argument("--downsample", type=int, default=1)  # >1 only for quick tests
    ap.add_argument("--variants", default="full,B")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="quadra_null_test")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    P = nib.load(a.pet)
    suv = to_scanner(P.dataobj)
    mu = ct_to_mu511(resample(nib.load(a.ct), P, order=1))
    lab = resample(nib.load(a.labels), P, order=0).astype(np.int16)
    voxel = tuple(float(v) for v in P.header.get_zooms()[:3])
    if a.downsample > 1:
        d = a.downsample
        suv, mu, lab = suv[::d, ::d, ::d].copy(), mu[::d, ::d, ::d].copy(), lab[::d, ::d, ::d].copy()
        voxel = tuple(v * d for v in voxel)
    suv = np.maximum(suv, 0)
    print("grid", suv.shape, voxel, f"{time.time()-t0:.0f}s", flush=True)

    # SUV -> Bq/mL at scan time (images are decay-corrected to injection)
    decay = 2 ** (-a.uptake_min / 109.77)
    bq_ml = suv * a.injected_mbq * 1e6 / (a.weight_kg * 1e3)
    vox_ml = np.prod(voxel) / 1e3
    a_fov_kbq = float(bq_ml.sum() * vox_ml * decay / 1e3)
    # trues ~ activity x NEMA sensitivity (MRD 85, 83.4 cps/kBq) x patient attenuation x scan time  [assumptions]
    att, sf, rf = 0.30, 0.35, 0.10
    trues = a_fov_kbq * 83.4 * att * a.scan_min * 60 * 2 ** (-a.scan_min / 2 / 109.77)
    prompts = trues / (1 - sf) / (1 - rf)
    budget = cp.CountBudget(prompts, prompts * rf, sf)
    assumptions = dict(scan_min=a.scan_min, attenuation_factor=att, scatter_fraction=sf, randoms_fraction=rf,
                       sensitivity_cps_per_kbq=83.4, activity_in_fov_kbq=round(a_fov_kbq), prompts=round(prompts))
    print("budget", assumptions, flush=True)

    sc = cp.load_scanner("quadra")
    origin = tuple(-(n - 1) / 2 * v for n, v in zip(suv.shape, voxel))
    grid = cp.ImageGrid(suv.shape, voxel, origin)
    body = mu > 0.005
    liver = binary_erosion(lab == 8, iterations=3)  # MOOSE organs label 8 = liver (checked by volume and SUV)
    vendor = cp.presets.vendor_osem("quadra")
    results = dict(assumptions=assumptions, voxel_mm=voxel, shape=list(suv.shape), variants={})
    ref_cov = float(suv[liver].std() / suv[liver].mean())

    for name in a.variants.split(","):
        t1 = time.time()
        if name == "full":
            phys, psf, post = cp.Physics(), (3.35, 3.31, 3.77), vendor["postfilter_fwhm_mm"]
        else:
            phys = cp.Physics(positron_range=False, non_collinearity=False, residual_blur_mm=0, doi_points=1)
            psf, post = (1e-3, 1e-3, 1e-3), 0.0
        sm = cp.SystemMatrix(sc, grid, n_lors=a.n_lors, mode="2.5d", max_ring_difference=85, physics=phys,
                             device=a.device, lor_seed=1)
        scan = sm.simulate(cp.Object(bq_ml, mu), budget, seed=1)
        img = cp.OSEM(sm, psf_fwhm_mm=psf, subsets=vendor["subsets"])(scan, iterations=vendor["iterations"])
        img = np.nan_to_num(img)  # 0/0 where a voxel has no sensitivity (outside the body without resolution model)
        raw_suv = img * (a.weight_kg * 1e3) / (a.injected_mbq * 1e6)
        if a.downsample == 1:  # unsmoothed reconstruction in SUV on the input grid, for post-filtering by the user
            nib.save(nib.Nifti1Image(raw_suv.astype("f4"), P.affine), out / f"recon_{name}_unsmoothed_SUV.nii.gz")
        if post:
            img = gaussian_filter(img, [post * FWHM2SIG / v for v in voxel])
        img_suv = img * (a.weight_kg * 1e3) / (a.injected_mbq * 1e6)
        organs = {}
        for k in np.unique(lab)[1:]:
            m = lab == k
            if m.sum() > 50:
                organs[int(k)] = dict(input=round(float(suv[m].mean()), 3), sim=round(float(img_suv[m].mean()), 3),
                                      ratio=round(float(img_suv[m].mean() / max(suv[m].mean(), 1e-6)), 3))
        fw, errs = extra_blur(suv, img_suv, body, voxel)
        r = dict(seconds=round(time.time() - t1), body_total_ratio=round(float(img_suv[body].sum() / suv[body].sum()), 4),
                 liver_cov_input=round(ref_cov, 4), liver_cov_sim=round(float(img_suv[liver].std() / img_suv[liver].mean()), 4),
                 extra_blur_fwhm_mm=round(fw, 2), organs=organs)
        results["variants"][name] = r
        print(name, json.dumps({k: v for k, v in r.items() if k != "organs"}), flush=True)
        np.save(out / f"sim_{name}.npy", img_suv.astype("f4"))
        del sm, scan
    np.save(out / "input_suv.npy", suv)
    (out / "null_test.json").write_text(json.dumps(results, indent=1))
    print("ALLDONE", f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
