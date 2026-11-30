"""Scanner models (geometry + acquisition physics) and line-of-response sampling."""
import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np

AVAILABLE = ("dmi_5r", "omni_legend_32")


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
        d = json.loads(resources.files("cassoulet_pet.scanners").joinpath(f"{name_or_path}.json").read_text())
    return Scanner(d["name"], d.get("description", ""), bool(d["tof"]), d["geometry"],
                   d["detector_response"], d["physics"])


def sample_lors(scanner, n_lors, seed=0):
    """Uniformly sample ``n_lors`` crystal pairs (a != b). Returns (ids_a, ids_b) as int64 NumPy arrays.

    The simulator works on a random sample of crystal pairs instead of full sinograms; counts are scaled to
    the requested budget, so the sample only sets the sampling density.
    """
    nd = scanner.n_crystals
    rng = np.random.default_rng(seed)
    a = rng.integers(0, nd, n_lors, dtype="i8")
    b = rng.integers(0, nd, n_lors, dtype="i8")
    while np.any(a == b):
        bad = a == b
        b[bad] = rng.integers(0, nd, bad.sum(), dtype="i8")
    return a, b


def lors_from_codes(scanner, codes):
    """Decode pair codes (a * n_crystals + b) into (ids_a, ids_b)."""
    codes = np.asarray(codes, dtype="i8")
    return codes // scanner.n_crystals, codes % scanner.n_crystals
