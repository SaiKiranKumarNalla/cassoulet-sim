"""Insert a lesion into your own activity map (NIfTI), then simulate and reconstruct it.

Inputs: an activity map (any unit, e.g. a reconstructed PET or a phantom) and optionally a CT in HU on the
same grid, converted to 511 keV attenuation. Without --ct, a water-equivalent body mask is used.

python examples/11_insert_into_nifti.py --activity pet.nii.gz --ct ct.nii.gz --centre 120,140,60 \\
    --diameter 15 --contrast 4
"""

from pathlib import Path

import numpy as np

import cassoulet_pet as cp3
from cassoulet_pet.plotting import plot_lines, show_slices
from _common import parser, save_json

ap = parser(__doc__, "out_insert")
ap.add_argument("--activity", help="activity NIfTI (default: built-in IEC-like phantom)")
ap.add_argument("--ct", help="CT in HU on the same grid (optional)")
ap.add_argument("--centre", default=None, help="lesion centre, voxel indices x,y,z")
ap.add_argument("--diameter", type=float, default=15.0)
ap.add_argument("--contrast", type=float, default=4.0)
ap.add_argument("--shape", default="sphere", choices=["sphere", "core", "crescent"])
ap.add_argument("--lesion-mask", help="optional high-res lesion mask NIfTI (mask-based insertion)")
args = ap.parse_args()

if args.activity:
    act, origin, vox = cp3.load_nifti(args.activity)
    mu = (
        cp3.ct_to_mu511(cp3.load_nifti(args.ct)[0])
        if args.ct
        else cp3.uniform_mu(act > 0.05 * act.max())
    )
else:
    shape, vox = ((64, 64, 30), (8.0,) * 3) if args.fast else ((128, 128, 60), (4.0,) * 3)
    act, mu, origin, _ = cp3.iec_like(shape, vox)
act = np.asarray(act, "f4")
centre = (
    tuple(float(v) for v in args.centre.split(","))
    if args.centre
    else tuple(n / 2 + 0.3 * n / 2 for n in act.shape[:2]) + (act.shape[2] / 2,)
)
bg = cp3.local_background(act, centre, vox)
if args.lesion_mask:
    m, _, vhr = cp3.load_nifti(args.lesion_mask)
    lesion = cp3.prepare_lesion_from_mask(
        m > 0.5, vhr, centre, vox, bg["median"], contrast=args.contrast
    )
    act = cp3.insert_lesion(act, lesion)
else:
    lesion = cp3.analytic_lesion(
        centre,
        vox,
        bg["median"],
        diameter_mm=args.diameter,
        shape=args.shape,
        contrast=args.contrast,
        cube_mm=0,
    )
    act = cp3.insert_analytic(act, lesion)

n_lors = 300_000 if args.fast else 3_000_000
setup = cp3.build_system(args.scanner, act.shape, vox, origin, n_lors=n_lors, device=args.device)
img, scan = cp3.simulate_and_reconstruct(
    setup, act, mu, cp3.CountBudget(1.5e8, 3e7, 0.3), method="bsrem", beta=20.0
)
out = Path(args.out)
cp3.save_nifti(out / "activity_with_lesion.nii.gz", act, origin, vox)
cp3.save_nifti(out / "bsrem.nii.gz", img, origin, vox)
show_slices(
    {"Activity with lesion": act, "Simulated BSREM": img},
    out / "insertion.png",
    z=int(round(centre[2])),
    title="Lesion inserted into an existing activity map",
)
save_json(out, "results.json", dict(centre=centre, local_background=bg, lesion=lesion.stats))
