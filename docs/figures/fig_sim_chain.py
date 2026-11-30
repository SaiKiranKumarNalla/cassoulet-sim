"""Simulation chain: object -> attenuation -> detected counts -> simulated scan, next to the measured scan.

Usage:
    python fig_sim_chain.py CROSS_SECTIONS.npz TEMPLATE_INPUTS.npz SINO_COMPONENTS.npz OUT.png [LAYER]

CROSS_SECTIONS.npz   co-registered 94 x 94 planes (2.34 mm) per layer: DMI_theory, DMI_sim, DMI_Toulouse (manuscript data)
TEMPLATE_INPUTS.npz  511 keV attenuation map on the DMI grid (256 x 256 x 89)
SINO_COMPONENTS.npz  one detector ring from the simulator: crystal-pair end points and prompts, trues, scatter, randoms
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch
from scipy import ndimage

import style


def mu_plane(mu, vox, j=118):
    img = mu[:, j, :].T                                   # cylinder axis is y: x-z plane
    img = ndimage.zoom(img, (vox[2] / vox[0], 1), order=1)
    m = img > 0.3 * img.max()
    ys, xs = np.nonzero(m)
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    h = 47                                                # same field as the 94 x 94 planes
    img = np.pad(img, h, mode="constant")
    return img[cy:cy + 2 * h, cx:cx + 2 * h]


def sinogram(z, n_phi=140, n_s=110, smax=170):
    a, b, y = z["a"][:, :2], z["b"][:, :2], z["prompts"].astype("f8")
    d = b - a
    phi = np.mod(np.arctan2(d[:, 1], d[:, 0]) + np.pi / 2, np.pi)
    n = np.stack([np.cos(phi), np.sin(phi)], 1)
    s = (a * n).sum(1)
    keep = np.abs(s) < smax
    H, _, _ = np.histogram2d(phi[keep], s[keep], bins=(n_phi, n_s), weights=y[keep], range=((0, np.pi), (-smax, smax)))
    C, _, _ = np.histogram2d(phi[keep], s[keep], bins=(n_phi, n_s), range=((0, np.pi), (-smax, smax)))
    # detector gaps leave empty bins: normalised convolution fills them for display
    Hs, Cs = ndimage.gaussian_filter(H, 0.7), ndimage.gaussian_filter(C, 0.7)
    return np.where(Cs > 0.05, Hs / np.maximum(Cs, 1e-9), 0)


def main(xs_path, tpl_path, sino_path, out, layer=0):
    style.apply()
    P = np.load(xs_path)
    tpl = np.load(tpl_path)
    zc = np.load(sino_path)
    layer = int(layer)

    truth, sim, meas = P["DMI_theory"][layer], P["DMI_sim"][layer], P["DMI_Toulouse"][layer]
    mu = mu_plane(tpl["mu"], tpl["voxel_mm"])
    sino = sinogram(zc)
    tot = {k: float(zc[k].sum()) for k in ("trues", "scatter", "randoms", "prompts")}
    frac = {k: 100 * tot[k] / tot["prompts"] for k in ("trues", "scatter", "randoms")}

    fig = plt.figure(figsize=(10.2, 2.85))
    gs = fig.add_gridspec(1, 6, width_ratios=[1, 1, 1, 1, 0.16, 1], wspace=0.12,
                          left=0.01, right=0.99, top=0.80, bottom=0.17)
    axes = [fig.add_subplot(gs[0, i]) for i in (0, 1, 2, 3, 5)]
    titles = ["Object (truth)", "Attenuation, 511 keV", "Detected counts", "Simulated scan", "Measured scan"]
    subs = ["activity map you supply", "μ map from CT or geometry", "one ring, prompts sinogram",
            "BSREM, validated settings", "GE Discovery MI, same phantom"]

    axes[0].imshow(truth, cmap=style.PET_CMAP, vmin=0, vmax=1)
    axes[1].imshow(mu, cmap=style.MU_CMAP, vmin=0, vmax=0.0125)
    axes[2].imshow(sino, cmap=style.PET_CMAP, aspect="auto", vmin=0, vmax=np.percentile(sino[sino > 0], 99.5))
    axes[3].imshow(sim, cmap=style.PET_CMAP, vmin=0, vmax=1)
    axes[4].imshow(meas, cmap=style.PET_CMAP, vmin=0, vmax=1)

    for i, (ax, t, s) in enumerate(zip(axes, titles, subs)):
        ax.set_box_aspect(1)
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(t, fontsize=9.5, pad=15, color=style.INK, fontweight="bold")
        ax.text(0.5, 1.025, s, transform=ax.transAxes, ha="center", va="bottom", fontsize=8, color=style.MUTED)
        style.panel_label(ax, "abcde"[i], x=0.02, y=1.13)

    axes[2].text(0.5, -0.05, f"trues {frac['trues']:.0f} %  ·  scatter {frac['scatter']:.0f} %  ·  "
                 f"randoms {frac['randoms']:.0f} %", transform=axes[2].transAxes, ha="center", va="top",
                 fontsize=7.5, color=style.MUTED)
    axes[2].text(0.5, -0.15, "positron range · non-collinearity · DOI · TOF", transform=axes[2].transAxes,
                 ha="center", va="top", fontsize=7.5, color=style.MUTED)
    axes[3].text(0.5, -0.05, "error vs truth is known exactly", transform=axes[3].transAxes, ha="center",
                 va="top", fontsize=7.5, color=style.MUTED)

    frac50 = (50 / 2.34375) / truth.shape[1]
    axes[0].plot([0.02, 0.02 + frac50], [-0.05, -0.05], transform=axes[0].transAxes, color=style.INK, lw=2,
                 clip_on=False, solid_capstyle="butt")
    axes[0].text(0.02 + frac50 / 2, -0.09, "5 cm", transform=axes[0].transAxes, ha="center", va="top", fontsize=7.5)

    y_mid = (axes[0].get_position().y0 + axes[0].get_position().y1) / 2
    for a, b in ((axes[0], axes[1]), (axes[1], axes[2]), (axes[2], axes[3])):
        pa, pb = a.get_position(), b.get_position()
        fig.patches.append(FancyArrowPatch((pa.x1 + 0.002, y_mid), (pb.x0 - 0.002, y_mid), transform=fig.transFigure,
                                           arrowstyle="-|>", mutation_scale=9, color=style.ACCENT, lw=1))
    pd, pe = axes[3].get_position(), axes[4].get_position()
    fig.text((pd.x1 + pe.x0) / 2, y_mid, "vs", ha="center", va="center", fontsize=9, color=style.MUTED)

    fig.savefig(out)
    print("wrote", out, {k: round(v, 1) for k, v in frac.items()})


if __name__ == "__main__":
    main(*sys.argv[1:6])
