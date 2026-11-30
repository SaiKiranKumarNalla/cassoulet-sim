"""Effect of frame duration: same phantom and count rate, 30 s to 10 min.

Counts scale with time, so background noise should fall roughly as 1/sqrt(t) while recovery stays similar.
"""

import cassoulet_pet as cp3
from cassoulet_pet.plotting import plot_lines, show_slices
from _common import grid, parser, save_json

ap = parser(__doc__, "out_time")
ap.add_argument(
    "--rate", type=float, default=4e5, help="prompt rate (counts/s) on the sampled LORs"
)
ap.add_argument("--durations", default="30,60,120,300,600")
args = ap.parse_args()
shape, vox, n_lors = grid(args)
act, mu, origin, spheres = cp3.iec_like(shape, vox)
setup = cp3.build_system(args.scanner, shape, vox, origin, n_lors=n_lors, device=args.device)
bg_mask = (act == 1) & cp3.metrics.sphere_mask(shape, [n / 2 for n in shape], vox, 100)
d, cen = spheres[2]
results, imgs = {}, {}
for t in [float(s) for s in args.durations.split(",")]:
    budget = cp3.CountBudget.from_rates(args.rate, t, randoms_fraction=0.2, scatter_fraction=0.3)
    img, _ = cp3.simulate_and_reconstruct(setup, act, mu, budget, method="bsrem", beta=20.0)
    cp3.save_nifti(f"{args.out}/bsrem_{int(t)}s.nii.gz", img, origin, vox)
    imgs[f"{int(t)} s"] = img
    results[f"{int(t)}s"] = dict(
        prompts=budget.prompts,
        background_cov_pct=cp3.metrics.coefficient_of_variation(img, bg_mask),
        recovery_17mm_pct=cp3.metrics.contrast_recovery(
            img, cp3.metrics.sphere_mask(shape, cen, vox, d / 2), bg_mask, 4.0
        ),
    )
covs = [r["background_cov_pct"] for r in results.values()]
ts = [float(k[:-1]) for k in results]
show_slices(imgs, f"{args.out}/frames.png", title="Frame duration (BSREM)")
plot_lines(
    ts,
    {"Measured": covs, "1/sqrt(t) from shortest": [covs[0] * (ts[0] / t) ** 0.5 for t in ts]},
    f"{args.out}/noise_vs_time.png",
    "Frame duration (s)",
    "Background COV (%)",
    logx=True,
)
results["cov_ratio_longest_vs_shortest"] = covs[-1] / covs[0]
save_json(args.out, "results.json", results)
