"""Quickstart: simulate a NEMA-like phantom on a GE Discovery MI and measure sphere recovery (about 2 min on a GPU)."""

import time

import cassoulet_pet as cp

t0 = time.time()
scanner = "dmi_5r"                                                   # GE Discovery MI, 5 rings, TOF
grid = cp.ImageGrid.fov(cp.load_scanner(scanner), matrix=128)        # 128 x 128 x 89 voxels

# 1. Object: IEC-like body phantom, six hot spheres at 4:1 contrast (the ground truth)
activity, mu, origin, spheres = cp.iec_like(grid.shape, grid.voxel_mm, sphere_to_background=4.0)
grid = cp.ImageGrid(grid.shape, grid.voxel_mm, origin)

# 2. Scanner model and simulated acquisition (200 M prompts, 20 % randoms, 30 % scatter)
system = cp.SystemMatrix(scanner, grid, n_lors=1_000_000)
scan = system.simulate(cp.Object(activity, mu), cp.CountBudget(2.0e8, 4.0e7, 0.30), seed=1)

# 3. Reconstruction with the validated DMI settings
image, info = cp.BSREM(system, prior=cp.RDP(cp.presets.beta(scanner)), **cp.presets.recon(scanner))(scan)

# 4. Compare with the truth
for s in cp.recovery(image, spheres, grid.voxel_mm, true_value=4.0):
    print(f"sphere {s['diameter_mm']:5.1f} mm   recovery {s['recovery']:.2f}")
cp.save_nifti("quickstart_bsrem.nii.gz", image, grid.origin_mm, grid.voxel_mm)
print(f"done in {time.time() - t0:.0f} s on {system.backend.name}")
