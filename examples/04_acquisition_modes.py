"""2D vs 2.5D vs 3D acquisition with the same activity and scan time.

With a constant frame time, 2D (direct planes only) and 2.5D keep a fraction of the 3D coincidences,
approximated here by the fraction of crystal pairs each mode accepts.
"""

import cassoulet_pet as cp3
from cassoulet_pet.plotting import plot_lines, show_slices
from _common import grid, parser, save_json

args = parser(__doc__, "out_modes").parse_args()
shape, vox, n_lors = grid(args)
act, mu, origin, spheres = cp3.iec_like(shape, vox)
sc = cp3.load_scanner(args.scanner)
nr = sc.geometry["crystal_rows"]
budget_3d = cp3.CountBudget(1e8, 2e7, 0.3)
bg_mask = (act == 1) & cp3.metrics.sphere_mask(shape, [n / 2 for n in shape], vox, 100)
d, cen = spheres[-1]
results, imgs = {}, {}
for mode, mrd in [("3d", None), ("2.5d", 4), ("2d", 0)]:
    accepted = 1.0 if mode == "3d" else (2 * mrd + 1) / nr  # fraction of ring pairs kept
    setup = cp3.build_system(
        sc,
        shape,
        vox,
        origin,
        n_lors=n_lors,
        mode=mode,
        max_ring_difference=mrd,
        device=args.device,
    )
    img, scan = cp3.simulate_and_reconstruct(
        setup, act, mu, budget_3d.scaled(accepted), method="osem", iterations=3
    )
    cp3.save_nifti(f"{args.out}/{mode}.nii.gz", img, origin, vox)
    imgs[mode.upper()] = img
    results[mode] = dict(
        prompts=scan.qc["realized_prompts"],
        background_cov_pct=cp3.metrics.coefficient_of_variation(img, bg_mask),
        recovery_37mm_pct=cp3.metrics.contrast_recovery(
            img, cp3.metrics.sphere_mask(shape, cen, vox, d / 2), bg_mask, 4.0
        ),
    )
show_slices(
    imgs, f"{args.out}/modes.png", title="Same activity and scan time: 3D vs 2.5D vs 2D (OSEM)"
)
save_json(args.out, "results.json", results)
