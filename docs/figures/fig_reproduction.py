"""Reproduced validation scan: truth and the reconstruction for three layer-centre planes.

Usage: python fig_reproduction.py TEMPLATE_INPUTS.npz RECON.nii.gz OUT.png
"""

import sys

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy import ndimage

import style


def plane(vol, j, vox, h=50):
    img = ndimage.zoom(vol[:, j, :].T, (vox[2] / vox[0], 1), order=1)
    cy, cx = img.shape[0] // 2, 128
    img = np.pad(img, h, mode="constant")
    return img[cy:cy + 2 * h, cx:cx + 2 * h]


def main(tpl, recon, out):
    style.apply()
    z = np.load(tpl)
    truth, vox = z["truth_normalized"], z["voxel_mm"]
    rec = nib.load(recon).get_fdata().astype("f4")
    prof = np.array([truth[:, j, :].std() for j in range(truth.shape[1])])
    js = sorted(np.argsort(prof)[::-1][:1].tolist())
    # three layer centres: peaks of the per-plane variance, at least 12 planes apart
    js = []
    for j in np.argsort(prof)[::-1]:
        if all(abs(j - k) > 12 for k in js):
            js.append(int(j))
        if len(js) == 3:
            break
    js.sort()
    vmax = np.percentile(rec[rec > 0], 99.5)

    fig = plt.figure(figsize=(6.4, 4.3))
    gs = fig.add_gridspec(2, 3, wspace=0.04, hspace=0.06, left=0.07, right=0.99, top=0.93, bottom=0.02)
    for c, j in enumerate(js):
        for r, (vol, lab, vm) in enumerate(((truth, "truth", 1.0), (rec, "reproduced scan", vmax))):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(plane(vol, j, vox), cmap=style.PET_CMAP, vmin=0, vmax=vm)
            ax.set_xticks([]), ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(f"layer {c + 1}", fontsize=9)
            if c == 0:
                ax.set_ylabel(lab, fontsize=9)
    fig.savefig(out)
    print("wrote", out, js)


if __name__ == "__main__":
    main(*sys.argv[1:4])
