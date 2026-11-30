"""Layer-centre planes: truth, then simulation and both facilities for each scanner, on one grey scale.

Usage: python fig_cross_sections.py CROSS_SECTIONS.npz OUT.png
"""

import sys

import matplotlib.pyplot as plt
import numpy as np

import style

VOX = 2.34375


def main(path, out):
    style.apply()
    P = np.load(path)
    cols = [("DMI_theory", "Truth", None), ("DMI_sim", "Simulated", "DMI"), ("DMI_Toulouse", "Facility 1", "DMI"),
            ("DMI_Rambam", "Facility 2", "DMI"), ("OMNI_sim", "Simulated", "OMNI"), ("OMNI_Toulouse", "Facility 1", "OMNI"),
            ("OMNI_Rambam", "Facility 2", "OMNI")]
    fig = plt.figure(figsize=(10.2, 6.4))
    W = [1, 0.12, 1, 1, 1, 0.12, 1, 1, 1]
    gs = fig.add_gridspec(4, len(W), width_ratios=W, wspace=0.04, hspace=0.04, left=0.04, right=0.995, top=0.88, bottom=0.1)
    pos = [0, 2, 3, 4, 6, 7, 8]
    for c, (key, lab, sc) in zip(pos, cols):
        for r in range(4):
            ax = fig.add_subplot(gs[r, c])
            im = ax.imshow(P[key][r], cmap=style.PET_CMAP, vmin=0, vmax=1)
            ax.set_xticks([]), ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(lab, fontsize=8.5, color=style.INK, pad=3)
            if c == 0:
                ax.set_ylabel(f"layer {r + 1}", fontsize=8.5, color=style.INK)
                ax.yaxis.set_visible(True)
                ax.tick_params(left=False, labelleft=False)
            if c == 0 and r == 3:
                f = (50 / VOX) / P[key][r].shape[1]
                ax.plot([0.02, 0.02 + f], [-0.06, -0.06], transform=ax.transAxes, color=style.INK, lw=2, clip_on=False,
                        solid_capstyle="butt")
                ax.text(0.02 + f / 2, -0.1, "5 cm", transform=ax.transAxes, ha="center", va="top", fontsize=7.5)

    def header(c0, c1, text, color):
        a0, a1 = fig.axes[[i for i, p in enumerate(pos) if p == c0][0] * 4], fig.axes[[i for i, p in enumerate(pos) if p == c1][0] * 4]
        x0, x1 = a0.get_position().x0, a1.get_position().x1
        y = a0.get_position().y1 + 0.045
        fig.add_artist(plt.Line2D([x0, x1], [y, y], color=color, lw=1.6))
        fig.text((x0 + x1) / 2, y + 0.012, text, ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=color)

    header(2, 4, "GE Discovery MI 5R · TOF", style.DMI)
    header(6, 8, "GE Omni Legend 32 · non-TOF", style.OMNI)

    cax = fig.add_axes([0.38, 0.045, 0.3, 0.018])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, 0.25, 0.5, 0.75, 1])
    cb.outline.set_linewidth(0.5)
    cb.set_label("activity relative to water (SUV, normalised)", fontsize=8)
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
