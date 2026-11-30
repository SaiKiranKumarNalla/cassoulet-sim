"""Coronal and brain slices: measured input, full physics, B, B + 2 mm Gaussian (same SUV window)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter

out = Path(sys.argv[1]); pet = nib.load(sys.argv[2]); vox = pet.header.get_zooms()[:3]
inp = np.asarray(pet.dataobj, dtype="f4")
full = np.asarray(nib.load(out / "recon_full_unsmoothed_SUV.nii.gz").dataobj)
full2 = gaussian_filter(full, [2 / 2.3548 / v for v in vox])
b = np.asarray(nib.load(out / "recon_B_unsmoothed_SUV.nii.gz").dataobj)
b2 = gaussian_filter(b, [2 / 2.3548 / v for v in vox])
imgs = [("measured", inp), ("full physics + 2 mm", full2), ("B, unsmoothed", b), ("B + 2 mm", b2)]
y = int(np.argmax(inp.sum((0, 2))))
zb = int(np.argmax((inp > 4).sum((0, 1))))
fig, ax = plt.subplots(2, 4, figsize=(14, 10), gridspec_kw=dict(height_ratios=[3, 1.2]))
for k, (t, v) in enumerate(imgs):
    ax[0, k].imshow(np.rot90(v[:, y, :]), cmap="gray_r", vmin=0, vmax=6, aspect=vox[2] / vox[0])
    ax[1, k].imshow(np.rot90(v[:, :, zb]), cmap="gray_r", vmin=0, vmax=12)
    ax[0, k].set_title(t)
for a_ in ax.ravel():
    a_.axis("off")
fig.suptitle("QUADRA_HC_003 test scan: measured vs CASSOULET Quadra (OSEM 4 x 5, SUV; coronal 0-6, brain axial 0-12)")
fig.tight_layout(); fig.savefig(out / "null_test_slices.png", dpi=110)
print("FIG OK")
