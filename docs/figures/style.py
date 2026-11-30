"""Shared figure style for the CASSOULET docs: white background, one font, two scanner colours."""

import matplotlib as mpl

INK = "#1f2933"      # text, axes
MUTED = "#6b7785"    # secondary text
RULE = "#d5dbe1"     # light rules, grids
DMI = "#2f6690"      # GE Discovery MI
OMNI = "#c8553d"     # GE Omni Legend
ACCENT = "#2f6690"
PET_CMAP = "gray_r"  # clinical convention: white = 0, black = high uptake
MU_CMAP = "gray"


def apply():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.titleweight": "regular",
        "axes.labelsize": 9,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "image.interpolation": "nearest",
        "text.color": INK,
    })


def panel_label(ax, letter, x=-0.02, y=1.02):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.5, fontweight="bold",
            va="bottom", ha="right", color=INK)


def scale_bar(ax, length_px, label, color=INK, pad=0.06):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    w, h = x1 - x0, y0 - y1 if y0 > y1 else y1 - y0
    bx = x0 + pad * abs(w)
    by = max(y0, y1) - pad * h
    ax.plot([bx, bx + length_px], [by, by], color=color, lw=2, solid_capstyle="butt")
    ax.text(bx + length_px / 2, by - 0.03 * h, label, color=color, ha="center", va="bottom", fontsize=7.5)
