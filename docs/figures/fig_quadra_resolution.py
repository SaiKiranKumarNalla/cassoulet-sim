"""Quadra NEMA spatial resolution: CASSOULET vs measurement (Prenosil 2022) and GATE twin (Pommranz 2025).

Usage: python fig_quadra_resolution.py RESOLUTION.json OUT.png   (iteration 20 used; FWHM is identical at 5-20)
"""

import json
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import style

TWIN = "#8a959f"
SIM = "#2f6690"


def main(path, out):
    style.apply()
    d = json.load(open(path))
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.1), sharey=True)
    for k, (ax, name) in enumerate(zip(axes, ("radial", "tangential", "axial"))):
        for z, ls, mk in ((0, "-", "o"), (1, (0, (4, 2)), "s")):
            pts = sorted([p for p in d if (p["axial_mm"] > 0) == bool(z)], key=lambda p: p["radial_mm"])
            r = [p["radial_mm"] / 10 for p in pts]
            ax.plot(r, [p["published_FWHM"][k] for p in pts], color=style.INK, ls=ls, marker=mk, ms=4, lw=1.3,
                    mfc=style.INK if z == 0 else "white")
            ax.plot(r, [p["iterations"]["20"]["FWHM"][k] for p in pts], color=SIM, ls=ls, marker=mk, ms=4, lw=1.3,
                    mfc=SIM if z == 0 else "white")
            ax.plot(r, [p["twin_FWHM"][k] for p in pts], color=TWIN, ls=ls, marker=mk, ms=3.5, lw=1,
                    mfc=TWIN if z == 0 else "white")
        ax.set_title(name, fontsize=9.5)
        ax.set_xlabel("radial position (cm)")
        ax.set_xticks([1, 10, 20])
        ax.set_ylim(2, 6.5)
    axes[0].set_ylabel("FWHM (mm)")
    h = [Line2D([], [], color=style.INK, lw=1.3, label="measured (Prenosil 2022)"),
         Line2D([], [], color=SIM, lw=1.3, label="CASSOULET, no fitting"),
         Line2D([], [], color=TWIN, lw=1, label="GATE digital twin (Pommranz 2025)"),
         Line2D([], [], color=style.MUTED, marker="o", lw=1, label="axial centre"),
         Line2D([], [], color=style.MUTED, marker="s", mfc="white", ls=(0, (4, 2)), lw=1, label="1/8 axial FOV")]
    fig.legend(handles=h, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.02), fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1)
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
