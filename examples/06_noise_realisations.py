"""Noise study: several Poisson realisations per setting.

Reports ensemble noise (voxel std across realisations), mean bias against the truth, and how BSREM beta
trades noise for recovery. Use --counts to change the noise level.
"""

import numpy as np

import cassoulet_pet as cp3
from cassoulet_pet.plotting import plot_lines, show_slices
from _common import grid, parser, save_json

ap = parser(__doc__, "out_noise")
ap.add_argument("--realisations", type=int, default=5)
ap.add_argument("--counts", default="2e7,1e8", help="prompt budgets (noise levels)")
ap.add_argument("--betas", default="5,20,80", help="BSREM betas (CASSOULET scale)")
args = ap.parse_args()
shape, vox, n_lors = grid(args)
act, mu, origin, spheres = cp3.iec_like(shape, vox)
setup = cp3.build_system(args.scanner, shape, vox, origin, n_lors=n_lors, device=args.device)
body = act > 0
bg_mask = (act == 1) & cp3.metrics.sphere_mask(shape, [n / 2 for n in shape], vox, 100)
results = {}
for prompts in [float(c) for c in args.counts.split(",")]:
    budget = cp3.CountBudget(prompts, 0.2 * prompts, 0.3)
    scans = [
        cp3.simulate_scan(setup.system, act, mu, mu, budget, seed=s)
        for s in range(1, args.realisations + 1)
    ]
    for beta in [float(b) for b in args.betas.split(",")]:
        imgs = [cp3.reconstruct(setup, s, method="bsrem", beta=beta) for s in scans]
        mean = np.mean(imgs, axis=0)
        scale = act[bg_mask].mean() / mean[bg_mask].mean()
        results[f"{prompts:.0e}_beta{beta}"] = dict(
            ensemble_noise_pct=cp3.metrics.ensemble_noise(imgs, body),
            mean_abs_bias_pct=float(
                np.abs(mean[body] * scale - act[body]).mean() / act[body].mean() * 100
            ),
        )
for prompts in [float(c) for c in args.counts.split(",")]:
    keys = [k for k in results if k.startswith(f"{prompts:.0e}_")]
    betas = [float(k.split("beta")[1]) for k in keys]
    plot_lines(
        betas,
        {
            "Ensemble noise (%)": [results[k]["ensemble_noise_pct"] for k in keys],
            "Mean |bias| (%)": [results[k]["mean_abs_bias_pct"] for k in keys],
        },
        f"{args.out}/beta_{prompts:.0e}.png",
        "BSREM beta",
        "%",
        logx=True,
        title=f"{prompts:.0e} prompts, {args.realisations} realisations",
    )
save_json(args.out, "results.json", results)
