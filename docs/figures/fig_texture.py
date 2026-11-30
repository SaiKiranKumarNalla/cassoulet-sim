"""Texture agreement: bias and 95 % limits of agreement per texture metric, scanner and facility.

Usage: python fig_texture.py BLAND_ALTMAN_TEXTURE.csv OUT.png
"""

import sys

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

import style

ROWS = [("insert_texture", "cube_background_CoV_pct", "porous background, spatial COV"),
        ("insert_texture", "GLCM_correlation_d1", "porous background, grain (2.3 mm)"),
        ("insert_texture", "GLCM_correlation_d2", "porous background, grain (4.7 mm)"),
        ("water", "water_CoV_pct", "uniform water, spatial COV"),
        ("water", "GLCM_correlation_d1", "uniform water, grain (2.3 mm)")]
COL = {"DMI": style.DMI, "OMNI": style.OMNI}
TITLE = {"DMI": "GE Discovery MI 5R · TOF", "OMNI": "GE Omni Legend 32 · non-TOF"}


def main(csv, out):
    style.apply()
    d = pd.read_csv(csv)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.4), sharey=True)
    for ax, sc in zip(axes, ("DMI", "OMNI")):
        ax.axvspan(-10, 10, color=style.RULE, alpha=0.45, lw=0)
        ax.axvline(0, color=style.MUTED, lw=0.6)
        for i, (reg, ep, _) in enumerate(ROWS):
            for j, site in enumerate(("Toulouse", "Rambam")):
                r = d[(d.scanner == sc) & (d.site == site) & (d.region == reg) & (d.endpoint == ep)].iloc[0]
                y = i + (j - 0.5) * 0.32
                ax.plot([r.loa_lo, r.loa_hi], [y, y], color=COL[sc], lw=1.2)
                ax.plot(r.bias, y, "o" if site == "Toulouse" else "s", ms=5, color=COL[sc],
                        mfc=COL[sc] if site == "Toulouse" else "white", mew=1)
        ax.axhline(2.5, color=style.RULE, lw=0.8)
        ax.set_xlim(-115, 60)
        ax.set_xlabel("simulated − measured: bias and 95 % limits of agreement (%)")
        ax.set_title(TITLE[sc], color=COL[sc], fontweight="bold", loc="left")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(ROWS)))
    axes[0].set_yticklabels([r[2] for r in ROWS])
    axes[0].invert_yaxis()
    h = [Line2D([], [], marker="o", ls="", color=style.INK, ms=5, label="Facility 1 (Toulouse)"),
         Line2D([], [], marker="s", ls="", color=style.INK, mfc="white", ms=5, label="Facility 2 (Haifa)")]
    fig.legend(handles=h, loc="lower center", ncol=2, bbox_to_anchor=(0.6, -0.03), fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=2)
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
