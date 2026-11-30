"""Reconstruction matrix size: simulate once on a fine grid, reconstruct at several matrices (e.g. 256, 384).

Finer voxels resolve small spheres better but are noisier and slower (time and memory scale with voxels).
"""

import time

import cassoulet_pet as cp3
from cassoulet_pet.plotting import plot_lines, show_slices
from _common import parser, save_json

ap = parser(__doc__, "out_matrix")
ap.add_argument("--matrices", default="128,256,384")
ap.add_argument("--n-lors", type=int, default=3_000_000)
args = ap.parse_args()
matrices = [int(m) for m in args.matrices.split(",")]
if args.fast:
    matrices, args.n_lors = [64, 128], 300_000

# Truth on a fine 1.37 mm grid (512 x 512 over 70 cm), axial extent of the IEC body
fine_shape, fine_vox = (512, 512, 96), (700 / 512, 700 / 512, 2.0)
if args.fast:
    fine_shape, fine_vox = (256, 256, 48), (700 / 256, 700 / 256, 4.0)
act, mu, origin, spheres = cp3.iec_like(fine_shape, fine_vox)
sim = cp3.build_system(
    args.scanner, fine_shape, fine_vox, origin, n_lors=args.n_lors, device=args.device
)
scan = cp3.simulate_scan(sim.system, act, mu, mu, cp3.CountBudget(1.5e8, 3e7, 0.3), seed=1)

results, imgs = {}, {}
for m in matrices:
    shape, vox = (m, m, fine_shape[2]), (700 / m, 700 / m, fine_vox[2])
    rec = cp3.recon_grid(sim, shape, vox)
    t = time.time()
    img = cp3.reconstruct(rec, scan, method="bsrem", beta=20.0)
    cp3.save_nifti(f"{args.out}/bsrem_{m}.nii.gz", img, rec.origin_mm, vox)
    c0 = [int(n * 0.3) for n in shape[:2]]  # crop to the phantom for display
    imgs[f"{m} x {m} ({vox[0]:.2f} mm)"] = img[c0[0] : shape[0] - c0[0], c0[1] : shape[1] - c0[1]]
    # sphere centres in this grid's index space
    to_idx = [
        lambda c, i=i: (origin[i] + c[i] * fine_vox[i] - rec.origin_mm[i]) / vox[i]
        for i in range(3)
    ]
    bg = (img > 0) & cp3.metrics.sphere_mask(shape, [n / 2 for n in shape], vox, 100)
    bg &= ~cp3.metrics.sphere_mask(shape, [n / 2 for n in shape], vox, 90)  # ring inside the body
    results[m] = dict(
        voxel_mm=vox[0],
        seconds=time.time() - t,
        background_cov_pct=cp3.metrics.coefficient_of_variation(img, bg),
        recovery_pct={
            d: cp3.metrics.contrast_recovery(
                img, cp3.metrics.sphere_mask(shape, [f(c) for f in to_idx], vox, d / 2), bg, 4.0
            )
            for d, c in spheres
        },
    )
show_slices(
    imgs,
    f"{args.out}/matrix_size.png",
    title="One simulation, reconstructed at several matrix sizes",
)
save_json(args.out, "results.json", results)
