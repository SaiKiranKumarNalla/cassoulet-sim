"""Prepare and insert lesions into an activity map, then simulate and reconstruct it."""

from pathlib import Path

import numpy as np

import cassoulet_pet as cp3
from cassoulet_pet.plotting import plot_lines, show_slices
from _common import grid, parser, save_json

args = parser(__doc__, "out_lesions").parse_args()
shape, vox, n_lors = grid(args)
act, mu, origin = cp3.cylinder(shape, vox, radius_mm=140)
c = np.array(shape) / 2

# Analytic: hot sphere, cold-core sphere inside a diluted cube ("both"), crescent
hot = cp3.analytic_lesion(c + (12, 0, 0), vox, 1.0, diameter_mm=20, contrast=4.0, cube_mm=0)
core = cp3.analytic_lesion(
    c + (-12, 0, 0), vox, 1.0, diameter_mm=30, shape="core", contrast=5.0, cube_mm=48, dilution=0.5
)
cres = cp3.analytic_lesion(
    c + (0, 12, 0), vox, 1.0, diameter_mm=26, shape="crescent", contrast=4.0, cube_mm=0
)
act = cp3.insert_analytic(act, hot)
act = cp3.insert_analytic(act, core, mode="both")
act = cp3.insert_analytic(act, cres)

# Mask-based: a high-resolution (0.5 mm) segmented lesion, filled as textured uptake
g = np.arange(61) - 30
X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
mask_hr = ((X / 28) ** 2 + (Y / 20) ** 2 + (Z / 16) ** 2 <= 1).astype("u1")
bg = cp3.local_background(act, tuple(c + (0, -12, 0)), vox)["median"]
tex = cp3.prepare_lesion_from_mask(
    mask_hr,
    (0.5, 0.5, 0.5),
    tuple(c + (0, -12, 0)),
    vox,
    bg,
    kind="textured",
    texture_contrast=(2.0, 6.0),
    seed=3,
)
act = cp3.insert_lesion(act, tex)

setup = cp3.build_system(args.scanner, shape, vox, origin, n_lors=n_lors, device=args.device)
img, scan = cp3.simulate_and_reconstruct(
    setup, act, mu, cp3.CountBudget(1e8, 2e7, 0.3), method="bsrem", beta=20.0
)
out = Path(args.out)
cp3.save_nifti(out / "activity_with_lesions.nii.gz", act, origin, vox)
cp3.save_nifti(out / "bsrem.nii.gz", img, origin, vox)
show_slices(
    {"Activity with lesions": act, "Simulated scan, BSREM": img},
    out / "lesions.png",
    z=int(c[2]),
    title="Hot, cold-core in diluted cube, crescent and textured lesions",
)
save_json(
    out,
    "results.json",
    dict(
        lesions=["hot", "core+cube", "crescent", "textured"],
        textured_stats=tex.stats,
        prompts=scan.qc["realized_prompts"],
    ),
)
