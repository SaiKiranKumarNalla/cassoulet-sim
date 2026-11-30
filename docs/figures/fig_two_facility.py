"""Two-facility agreement figures from the manuscript tables.

Usage: python fig_two_facility.py TOST_2D.csv OUTDIR

Writes OUTDIR/agreement.png (simulated vs measured, and Bland-Altman, for RCmean and TBRmean) and
OUTDIR/equivalence.png (simulation/measurement ratio with 90 % CI per insert, TOST at +-10 %).
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import style

COL = {"DMI": style.DMI, "OMNI": style.OMNI}
NAME = {"DMI": "Discovery MI 5R (TOF)", "OMNI": "Omni Legend 32 (non-TOF)"}
MARK = {"Toulouse": "o", "Rambam": "s"}
SITE = {"Toulouse": "Facility 1", "Rambam": "Facility 2"}
EP = {"RC_target_mean": "RC$_{mean}$", "TBR": "TBR$_{mean}$"}


def agreement(d, out):
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 6.2), gridspec_kw=dict(width_ratios=[1, 1.15, 1.15]))
    for r, ep in enumerate(EP):
        e = d[d.endpoint == ep]
        ax = axes[r, 0]
        lo, hi = e[["sim_mean", "exp_mean"]].min().min() * 0.92, e[["sim_mean", "exp_mean"]].max().max() * 1.05
        xx = np.array([lo, hi])
        ax.fill_between(xx, xx * 0.9, xx * 1.1, color=style.RULE, alpha=0.5, lw=0)
        ax.plot(xx, xx, color=style.MUTED, lw=0.8)
        for (sc, site), g in e.groupby(["scanner", "site"]):
            ax.scatter(g.exp_mean, g.sim_mean, s=16, marker=MARK[site], facecolor=COL[sc] if site == "Toulouse" else "white",
                       edgecolor=COL[sc], lw=0.9, zorder=3)
        ax.set_xlim(lo, hi), ax.set_ylim(lo, hi), ax.set_aspect("equal")
        ax.set_xlabel(f"measured {EP[ep]}"), ax.set_ylabel(f"simulated {EP[ep]}")
        ax.text(0.04, 0.97, "identity line, ±10 % band", transform=ax.transAxes, va="top", fontsize=7.5,
                color=style.MUTED)
        style.panel_label(ax, "ad"[r], x=-0.18, y=1.0)

        for c, sc in enumerate(("DMI", "OMNI")):
            ax = axes[r, 1 + c]
            g = e[e.scanner == sc]
            m = (g.sim_mean + g.exp_mean) / 2
            diff = 100 * (g.sim_mean - g.exp_mean) / m
            for site, gs in g.groupby("site"):
                mm = (gs.sim_mean + gs.exp_mean) / 2
                dd = 100 * (gs.sim_mean - gs.exp_mean) / mm
                ax.scatter(mm, dd, s=16, marker=MARK[site], facecolor=COL[sc] if site == "Toulouse" else "white",
                           edgecolor=COL[sc], lw=0.9, zorder=3)
            bias, sd = diff.mean(), diff.std(ddof=1)
            ax.axhspan(-10, 10, color=style.RULE, alpha=0.35, lw=0)
            ax.axhline(0, color=style.MUTED, lw=0.6)
            ax.axhline(bias, color=COL[sc], lw=1.2)
            for v in (bias - 1.96 * sd, bias + 1.96 * sd):
                ax.axhline(v, color=COL[sc], lw=0.9, ls=(0, (4, 3)))
            ax.text(0.98, 0.97, f"bias {bias:+.1f} %\n95 % LoA {bias - 1.96 * sd:+.1f} to {bias + 1.96 * sd:+.1f} %",
                    transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=style.INK, linespacing=1.4,
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5), zorder=5)
            ax.set_ylim(-30, 34)
            ax.set_xlabel(f"mean of simulated and measured {EP[ep]}")
            if c == 0:
                ax.set_ylabel("simulated − measured (%)")
            if r == 0:
                ax.set_title(NAME[sc], color=COL[sc], fontweight="bold", loc="left")
            style.panel_label(ax, "bcef"[2 * r + c], x=-0.12, y=1.0)

    h = [Line2D([], [], marker="o", ls="", color=style.INK, mfc=style.INK, ms=5, label="Facility 1 (Toulouse)"),
         Line2D([], [], marker="s", ls="", color=style.INK, mfc="white", ms=5, label="Facility 2 (Haifa)"),
         Line2D([], [], color=style.DMI, lw=4, label="Discovery MI"), Line2D([], [], color=style.OMNI, lw=4, label="Omni Legend"),
         Line2D([], [], color=style.INK, lw=1.2, label="bias"),
         Line2D([], [], color=style.INK, lw=0.9, ls=(0, (4, 3)), label="95 % limits of agreement")]
    fig.legend(handles=h, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.01), fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=2.2, w_pad=1.6)
    fig.savefig(out)


def equivalence(d, out):
    eps = ["RC_target_mean", "RC_target_max", "TBR", "TBR_max", "RC_cube_mean"]
    lab = {"RC_target_mean": "RC$_{mean}$", "RC_target_max": "RC$_{max}$", "TBR": "TBR$_{mean}$",
           "TBR_max": "TBR$_{max}$", "RC_cube_mean": "cube RC$_{mean}$"}
    fig, axes = plt.subplots(1, len(eps), figsize=(10.2, 3.6), sharey=True)
    n_eq, n = 0, 0
    for ax, ep in zip(axes, eps):
        e = d[d.endpoint == ep].copy()
        e["equiv"] = e.p_tost_10 < 0.05
        n_eq += int(e.equiv.sum()); n += len(e)
        order = [("DMI", "Toulouse"), ("DMI", "Rambam"), ("OMNI", "Toulouse"), ("OMNI", "Rambam")]
        for k, (sc, site) in enumerate(order):
            g = e[(e.scanner == sc) & (e.site == site)].sort_values("ratio")
            x = k + np.linspace(-0.35, 0.35, len(g))
            for xi, (_, row) in zip(x, g.iterrows()):
                ax.plot([xi, xi], [row.ci90_lo, row.ci90_hi], color=COL[sc], lw=0.8, alpha=0.9 if row.equiv else 0.45)
                ax.plot(xi, row.ratio, marker="o", ms=3.2, color=COL[sc],
                        mfc=COL[sc] if row.equiv else "white", mew=0.8, ls="")
        ax.axhspan(0.9, 1.1, color=style.RULE, alpha=0.45, lw=0)
        ax.axhline(1, color=style.MUTED, lw=0.6)
        ax.set_xticks(range(4))
        ax.set_xticklabels(["DMI\nF1", "DMI\nF2", "Omni\nF1", "Omni\nF2"], fontsize=7.5)
        ax.tick_params(axis="x", length=0)
        ax.spines["bottom"].set_visible(False)
        ax.set_title(f"{lab[ep]}\n{int(e.equiv.sum())} / {len(e)} equivalent", fontsize=8.5)
        ax.set_ylim(0.55, 1.45)
    axes[0].set_ylabel("simulated / measured (90 % CI)")
    h = [Line2D([], [], marker="o", ls="", color=style.INK, mfc=style.INK, ms=4.5, label="equivalent at ±10 % (TOST)"),
         Line2D([], [], marker="o", ls="", color=style.INK, mfc="white", ms=4.5, label="not shown equivalent")]
    fig.legend(handles=h, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02), fontsize=8)
    fig.suptitle(f"{n_eq} of {n} comparisons equivalent at ±10 %  (one point per insert design, sorted)",
                 x=0.01, ha="left", fontsize=9.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 0.98), w_pad=0.6)
    fig.savefig(out)
    return n_eq, n


def main(csv, outdir):
    style.apply()
    d = pd.read_csv(csv)
    out = Path(outdir)
    agreement(d, out / "agreement.png")
    print("equivalent", equivalence(d, out / "equivalence.png"))


if __name__ == "__main__":
    main(*sys.argv[1:3])
