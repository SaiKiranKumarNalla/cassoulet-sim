"""IEC-like phantom (4:1 spheres): reconstruct with OSEM and BSREM, compare sphere recovery."""

from pathlib import Path

import cassoulet_pet as cp3
from cassoulet_pet.plotting import plot_lines, show_slices
from _common import grid, parser, save_json

ap = parser(__doc__, "out_iec")
ap.add_argument("--beta", type=float, default=20.0, help="BSREM beta (CASSOULET scale)")
args = ap.parse_args()
shape, vox, n_lors = grid(args)
act, mu, origin, spheres = cp3.iec_like(shape, vox, sphere_to_background=4.0)
setup = cp3.build_system(args.scanner, shape, vox, origin, n_lors=n_lors, device=args.device)
scan = cp3.simulate_scan(setup.system, act, mu, mu, cp3.CountBudget(1e8, 2e7, 0.3), seed=1)

bg_mask = (act == 1) & cp3.metrics.sphere_mask(shape, [n / 2 for n in shape], vox, 100)
results, recon = {}, {"Truth": act}
for method, kw in [("osem", dict(iterations=3)), ("bsrem", dict(beta=args.beta, iterations=10))]:
    img = cp3.reconstruct(setup, scan, method=method, **kw)
    cp3.save_nifti(Path(args.out) / f"{method}.nii.gz", img, origin, vox)
    recon[method.upper()] = img
    results[method] = dict(
        background_cov_pct=cp3.metrics.coefficient_of_variation(img, bg_mask),
        contrast_recovery_pct={
            d: cp3.metrics.contrast_recovery(
                img, cp3.metrics.sphere_mask(shape, cen, vox, d / 2), bg_mask, 4.0
            )
            for d, cen in spheres
        },
    )
cp3.save_nifti(Path(args.out) / "truth.nii.gz", act, origin, vox)
show_slices(recon, Path(args.out) / "iec_osem_bsrem.png", title="IEC-like phantom: OSEM vs BSREM")
d = [s[0] for s in spheres]
plot_lines(
    d,
    {m.upper(): [r["contrast_recovery_pct"][k] for k in d] for m, r in results.items()},
    Path(args.out) / "recovery.png",
    "Sphere diameter (mm)",
    "Contrast recovery (%)",
)
save_json(args.out, "results.json", results)
