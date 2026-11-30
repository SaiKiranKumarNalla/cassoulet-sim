"""Quick-look figures (needs matplotlib). Used by the examples to write PNGs next to the NIfTI outputs."""

from pathlib import Path

import numpy as np


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def show_slices(images, path, z=None, vmax=None, cmap="gray_r", title=None, colorbar_label=None):
    """One axial slice per image, side by side. ``images`` is {label: 3D array}; shared grey scale."""
    plt = _plt()
    items = list(images.items())
    first = np.asarray(items[0][1])
    z = first.shape[2] // 2 if z is None else z
    vmax = vmax or max(float(np.percentile(np.asarray(a)[..., z], 99.8)) for _, a in items)
    fig, axes = plt.subplots(1, len(items), figsize=(3.2 * len(items) + 0.8, 3.6), squeeze=False)
    for ax, (label, a) in zip(axes[0], items):
        im = ax.imshow(np.asarray(a)[..., z].T, cmap=cmap, vmin=0, vmax=vmax, origin="lower")
        ax.set_title(label, fontsize=10)
        ax.axis("off")
    cb = fig.colorbar(im, ax=axes[0].tolist(), fraction=0.025, pad=0.02)
    if colorbar_label:
        cb.set_label(colorbar_label)
    if title:
        fig.suptitle(title, fontsize=11)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_lines(x, series, path, xlabel, ylabel, title=None, logx=False, markers=True):
    """Line plot of {label: y values} against x."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for label, y in series.items():
        ax.plot(x, y, "o-" if markers else "-", label=label, lw=1.8, ms=4)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.3)
    if len(series) > 1:
        ax.legend(frameon=False, fontsize=9)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
