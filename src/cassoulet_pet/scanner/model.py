"""Scanner models (geometry + acquisition physics) and line-of-response sampling."""

import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np

AVAILABLE = ("dmi_5r", "omni_legend_32", "quadra")


@dataclass
class Scanner:
    name: str
    description: str
    tof: bool
    geometry: dict
    detector_response: dict
    physics: dict

    @property
    def n_crystals(self):
        return self.geometry["crystals_per_row"] * self.geometry["crystal_rows"]

    @property
    def tof_bins(self):
        return self.physics["tof"]["num_bins"] if self.tof else 1


def load_scanner(name_or_path):
    """Load a bundled scanner ("dmi_5r", "omni_legend_32") or a JSON file with the same layout."""
    p = Path(str(name_or_path))
    if p.suffix == ".json" and p.exists():
        d = json.loads(p.read_text())
    else:
        if name_or_path not in AVAILABLE:
            raise ValueError(f"Unknown scanner {name_or_path!r}; available: {AVAILABLE}")
        d = json.loads(
            resources.files("cassoulet_pet.scanners").joinpath(f"{name_or_path}.json").read_text()
        )
    return Scanner(
        d["name"],
        d.get("description", ""),
        bool(d["tof"]),
        d["geometry"],
        d["detector_response"],
        d["physics"],
    )


ACQUISITION_MODES = ("3d", "2.5d", "2d")


def sample_lors(scanner, n_lors, seed=0, mode="3d", max_ring_difference=None, rows=None):
    """Uniformly sample ``n_lors`` crystal pairs (a != b). Returns (ids_a, ids_b) as int64 NumPy arrays.

    mode : "3d" (all ring differences), "2.5d" (|ring difference| <= max_ring_difference, default 4, like a
           span-limited acquisition) or "2d" (ring difference 0 only: direct planes, as with septa)
    rows : optional list of crystal rows to restrict both ends to (e.g. one row for a single-slice 2D study)

    The simulator works on a random sample of crystal pairs instead of full sinograms; counts are scaled to
    the requested budget, so the sample only sets the sampling density.
    """
    if mode not in ACQUISITION_MODES:
        raise ValueError(f"mode must be one of {ACQUISITION_MODES}")
    nc, nr = scanner.geometry["crystals_per_row"], scanner.geometry["crystal_rows"]
    mrd = {"3d": nr, "2.5d": 4 if max_ring_difference is None else max_ring_difference, "2d": 0}[
        mode
    ]
    row_set = np.arange(nr) if rows is None else np.asarray(rows, dtype="i8")
    rng = np.random.default_rng(seed)
    if mode == "3d" and rows is None:
        nd = scanner.n_crystals
        a = rng.integers(0, nd, n_lors, dtype="i8")
        b = rng.integers(0, nd, n_lors, dtype="i8")
        while np.any(a == b):
            bad = a == b
            b[bad] = rng.integers(0, nd, bad.sum(), dtype="i8")
        return a, b
    ra = rng.choice(row_set, n_lors)
    rb = ra + rng.integers(-mrd, mrd + 1, n_lors)
    ok = np.isin(rb, row_set)
    while not ok.all():
        n = (~ok).sum()
        ra[~ok] = rng.choice(row_set, n)
        rb[~ok] = ra[~ok] + rng.integers(-mrd, mrd + 1, n)
        ok = np.isin(rb, row_set)
    ca = rng.integers(0, nc, n_lors, dtype="i8")
    cb = rng.integers(0, nc, n_lors, dtype="i8")
    same = (ca == cb) & (ra == rb)
    while same.any():
        cb[same] = rng.integers(0, nc, same.sum(), dtype="i8")
        same = (ca == cb) & (ra == rb)
    return ra * nc + ca, rb * nc + cb


def lors_from_codes(scanner, codes):
    """Decode pair codes (a * n_crystals + b) into (ids_a, ids_b)."""
    codes = np.asarray(codes, dtype="i8")
    return codes // scanner.n_crystals, codes % scanner.n_crystals
