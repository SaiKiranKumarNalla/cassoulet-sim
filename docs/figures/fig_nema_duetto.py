"""NEMA micro-sphere recovery: measured (Q.Clear), CASSOULET and DUETTO, four contrasts.

Usage: python fig_nema_duetto.py RC_QClear_Cassoulet_DUETTO_with_90CI_CoV.xlsx STUDY_DIR OUT.png

Measured (Q.Clear) and DUETTO values come from the spreadsheet; CASSOULET values are the current model's
12-frame run (STUDY_DIR/downloaded/<R2|R4|R6|R8>_F<1-3>/summary.json), mean and SD over the three frames.
"""

import json
from pathlib import Path

import numpy as np

import sys

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

import style

SBR = {"R8": "8:1", "R6": "6:1", "R4": "4:1", "R2": "2:1"}
DUET = "#8a959f"


def cassoulet(study, coh, key):
    v = []
    for i in (1, 2, 3):
        b = json.loads((Path(study) / f"downloaded/{coh}_F{i}/summary.json").read_text())["betas"]
        v.append(next(iter(b.values()))["final"]["metrics"][key])
    v = np.array(v)
    return v.mean(0), v.std(0, ddof=1)


def main(xlsx, study, out):
    style.apply()
    d = pd.read_excel(xlsx, sheet_name="QClear_Cassoulet_DUETTO_90CI")
    fig, axes = plt.subplots(2, 4, figsize=(10.2, 4.9), sharex=True)
    for c, coh in enumerate(SBR):
        g = d[d.Cohort == coh].sort_values("Exact_Diameter_mm")
        x = g.Exact_Diameter_mm
        for r, (k, lab) in enumerate((("Mean", "RC$_{mean}$"), ("Max", "RC$_{max}$"))):
            ax = axes[r, c]
            m = g[f"QClear_RC_{k}_%"] / 100
            ax.fill_between(x, m * 0.9, m * 1.1, color=style.RULE, alpha=0.6, lw=0)
            ax.plot(x, m, color=style.INK, lw=1.4, marker="o", ms=3.5)
            ax.errorbar(x * 1.02, g[f"DUETTO_RC_{k}_%"] / 100, g[f"DUETTO_{k}_SD_%"] / 100, color=DUET, lw=1.1,
                        marker="s", ms=3.5, mfc="white", capsize=0, elinewidth=0.8)
            cm, cs = cassoulet(study, coh, "RCmean" if k == "Mean" else "RCmax")
            ax.errorbar(x * 0.98, cm, cs, color=style.DMI,
                        lw=1.4, marker="o", ms=3.8, capsize=0, elinewidth=0.8)
            ax.set_xscale("log")
            ax.set_xticks([4, 5, 6, 8, 10, 12.4])
            ax.set_xticklabels(["4", "5", "6", "8", "10", "12.4"])
            ax.minorticks_off()
            ax.set_ylim(0, 1.0 if k == "Mean" else 2.1)
            if c == 0:
                ax.set_ylabel(lab)
            else:
                ax.tick_params(labelleft=False)
            if r == 0:
                ax.set_title(f"sphere : background {SBR[coh]}", fontsize=9)
            if r == 1:
                ax.set_xlabel("sphere diameter (mm)")
    h = [Line2D([], [], color=style.INK, lw=1.4, marker="o", ms=4, label="measured, GE Discovery MI (Q.Clear) ± 10 %"),
         Line2D([], [], color=style.DMI, lw=1.4, marker="o", ms=4, label="CASSOULET"),
         Line2D([], [], color=DUET, lw=1.1, marker="s", ms=4, mfc="white", label="DUETTO (GE simulator, published)")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01), fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=1.2, w_pad=0.8)
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:4])
