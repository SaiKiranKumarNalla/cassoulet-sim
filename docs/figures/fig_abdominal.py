"""Abdominal phantom: coronal planes (truth and three reconstructions) and lesion recovery.

Usage: python fig_abdominal.py STITCHED_DIR OUTDIR

STITCHED_DIR holds abdominal_lesion_truth_fullbody.nii.gz and abdominal_lesion_stitched_{OSEM_5mm,BSREM_beta150,
BSREM_beta250}.nii.gz (lesion study, DMI 5R, multi-bed). The lesion RCmean values are those of the table on
docs/source/evidence/abdominal.md.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy import ndimage

import style

RECONS = [("abdominal_lesion_truth_fullbody", "truth"), ("abdominal_lesion_stitched_OSEM_5mm", "OSEM + 5 mm filter"),
          ("abdominal_lesion_stitched_BSREM_beta150", "BSREM, β 150"), ("abdominal_lesion_stitched_BSREM_beta250", "BSREM, β 250")]

LESIONS = [  # name, OSEM+5mm, BSREM 150, BSREM 250  (docs table)
    ("liver 6 mm", 0.26, 0.19, 0.17), ("liver 8 mm", 0.40, 0.32, 0.29), ("lung 8 mm", 0.41, 0.69, 0.60),
    ("liver 10 mm", 0.52, 0.46, 0.36), ("node 10 mm", 0.52, 0.61, 0.50), ("lung spiculated 12 mm", 0.59, 0.83, 0.78),
    ("liver 15 mm", 0.71, 0.66, 0.59), ("liver 20 mm", 0.76, 0.77, 0.72), ("node matted 20 mm", 0.63, 0.65, 0.54),
    ("liver necrotic 22 mm", 0.73, 0.79, 0.74), ("liver infiltrative cluster", 0.39, 0.25, 0.21)]


def coronal(vol, j, vox):
    img = np.flipud(vol[:, j, :].T)[:, ::-1]  # radiological view: patient right on viewer left
    return ndimage.zoom(img, (vox[2] / vox[0], 1), order=1)


def images(d, out):
    vols = []
    for f, _ in RECONS:
        im = nib.load(Path(d) / f"{f}.nii.gz")
        vols.append((im.get_fdata().astype("f4"), im.header.get_zooms()))
    truth, vox = vols[0]
    liver_like = (truth > 2000) & (truth < 3000)
    j = int(np.argmax(liver_like.sum((0, 2))))
    body = truth.sum((1, 2)) > 0
    xs = np.nonzero(body)[0]
    zs = np.nonzero(truth.sum((0, 1)) > 0)[0]
    vmax = 1.6 * np.median(truth[liver_like])  # liver at ~60 % grey
    fig, axes = plt.subplots(1, 4, figsize=(10.2, 4.4))
    for ax, (v, _), (_, lab) in zip(axes, vols, RECONS):
        img = coronal(v[xs.min():xs.max(), :, zs.min():zs.max()], j, vox)
        ax.imshow(img, cmap=style.PET_CMAP, vmin=0, vmax=vmax)
        ax.set_title(lab, fontsize=9.5)
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    a = axes[0]
    f = (50 / vox[0]) / img.shape[1]
    a.plot([0.03, 0.03 + f], [-0.03, -0.03], transform=a.transAxes, color=style.INK, lw=2, clip_on=False,
           solid_capstyle="butt")
    a.text(0.03 + f / 2, -0.05, "5 cm", transform=a.transAxes, ha="center", va="top", fontsize=7.5)
    fig.tight_layout(w_pad=0.4)
    fig.savefig(out)


def lesions(out):
    names = [l[0] for l in LESIONS]
    y = np.arange(len(LESIONS))
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    shades = [("OSEM + 5 mm", "#9db4c8", "o", 0), ("BSREM β 150", style.DMI, "o", 1), ("BSREM β 250", "#183a55", "s", 2)]
    for lab, c, m, k in shades:
        ax.plot([l[1 + k] for l in LESIONS], y + (k - 1) * 0.22, m, color=c, ms=5, label=lab, ls="")
    for i, l in enumerate(LESIONS):
        ax.plot([min(l[1:]), max(l[1:])], [i, i], color=style.RULE, lw=1, zorder=0)
    ax.axvline(1, color=style.MUTED, lw=0.6, ls=(0, (3, 3)))
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("RC$_{mean}$ (reconstructed / assigned activity)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(out)


def main(d, outdir):
    style.apply()
    o = Path(outdir)
    images(d, o / "abdominal_coronal.png")
    lesions(o / "abdominal_lesions.png")
    print("wrote", o)


if __name__ == "__main__":
    main(*sys.argv[1:3])
