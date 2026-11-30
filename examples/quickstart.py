"""Cylinder phantom with three lesions on the DMI 5R model: simulate, reconstruct, save NIfTI.

python examples/quickstart.py --device cuda --out quickstart_out
Use --n-lors 300000 for a fast low-quality CPU run.
"""
import argparse
from pathlib import Path

import numpy as np

import cassoulet_pet as cp3

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="auto")
ap.add_argument("--n-lors", type=int, default=3_000_000)
ap.add_argument("--out", default="quickstart_out")
args = ap.parse_args()
out = Path(args.out)
out.mkdir(exist_ok=True)

shape, voxel = (128, 128, 60), (4.0, 4.0, 4.0)
origin = [-(n - 1) / 2 * v for n, v in zip(shape, voxel)]
g = [np.arange(n) * v + o for n, v, o in zip(shape, voxel, origin)]
X, Y, Z = np.meshgrid(*g, indexing="ij")
body = (X ** 2 + Y ** 2 < 140 ** 2) & (np.abs(Z) < 100)
activity = body.astype("f4")
mu = cp3.uniform_mu(body)

# 1) analytic hot sphere, 2) sphere with cold core inside a diluted cube, 3) textured lesion from a mask
c = np.array(shape) / 2
activity = cp3.insert_analytic(activity, cp3.analytic_lesion(c + (15, 0, 0), voxel, 1.0, diameter_mm=20,
                                                             contrast=4.0, cube_mm=0))
activity = cp3.insert_analytic(activity, cp3.analytic_lesion(c + (-15, 0, 0), voxel, 1.0, diameter_mm=28,
                                                             shape="core", contrast=5.0, cube_mm=40,
                                                             dilution=0.5), mode="both")
gg = np.arange(61) - 30
mask = (gg[:, None, None] ** 2 / 1.0 + gg[None, :, None] ** 2 / 0.6 + gg[None, None, :] ** 2 / 0.8) <= 24 ** 2
patch = cp3.prepare_lesion_from_mask(mask, (0.5, 0.5, 0.5), c + (0, 18, 0), voxel, background=1.0, contrast=4.0,
                                     kind="textured", texture_contrast=(2.0, 6.0), texture_clusters=5, seed=1)
activity = cp3.insert_lesion(activity, patch)
cp3.save_nifti(out / "truth.nii.gz", activity, origin, voxel)

bk = cp3.get_backend(args.device)
scanner = cp3.load_scanner("dmi_5r")
a, b = cp3.sample_lors(scanner, args.n_lors, seed=1)
system = cp3.PETSystem(bk, scanner, a, b, origin, voxel, shape)
scan = cp3.simulate_scan(system, activity, mu, mu, cp3.CountBudget(1.5e8, 3e7, 0.3), seed=7)
print("prompts", scan.qc["realized_prompts"])
image, info = cp3.bsrem(system, scan, beta=0.5, psf_fwhm_mm=(4.5, 4.5, 4.5))
cp3.save_nifti(out / "bsrem.nii.gz", bk.asnumpy(image), origin, voxel)
print("saved", out)
