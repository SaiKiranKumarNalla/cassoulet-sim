"""Object layer: build a study from parts, each replaceable.

    import cassoulet_pet as cp
    scanner = cp.load_scanner("dmi_5r")
    grid = cp.ImageGrid.fov(scanner, 256)
    system = cp.SystemMatrix(scanner, grid, n_lors=3_000_000, physics=cp.Physics(positron_range=False))
    scan = system.simulate(cp.Object(activity, mu), cp.CountBudget(2e8, 4e7, 0.3), seed=1)
    image, info = cp.BSREM(system, prior=cp.RDP(40), **cp.presets.recon("dmi_5r"))(scan)

The functions underneath (simulate_scan, bsrem, osem, PETSystem) remain available for full control.
"""

import copy
from dataclasses import dataclass, field

import numpy as np

from .backends import get_backend
from .io import load_nifti
from .projection import PETSystem
from .recon import bsrem as _bsrem
from .recon import osem as _osem
from .scanner import load_scanner, lors_from_codes, sample_lors
from .simulation import simulate_scan


@dataclass
class ImageGrid:
    """Voxel grid: shape (nx, ny, nz), voxel size and origin (centre of voxel 0) in mm."""

    shape: tuple
    voxel_mm: tuple
    origin_mm: tuple = None

    def __post_init__(self):
        self.shape, self.voxel_mm = tuple(int(n) for n in self.shape), tuple(float(v) for v in self.voxel_mm)
        if self.origin_mm is None:
            self.origin_mm = tuple(-(n - 1) / 2 * v for n, v in zip(self.shape, self.voxel_mm))

    @classmethod
    def fov(cls, scanner, matrix=256, slices=None):
        """Grid covering the transaxial FOV with matrix x matrix voxels and the scanner's axial planes."""
        from .pipeline import fov_grid

        return cls(*fov_grid(scanner, matrix, slices))


@dataclass
class Physics:
    """Acquisition physics switches. ``None`` keeps the scanner file's value.

    positron_range, non_collinearity : bool
    residual_blur_mm : (x, y, z) FWHM of the residual detector blur, or 0 to switch it off
    doi_points : depth-of-interaction quadrature points per crystal (1 = no parallax)
    scatter, randoms : include single scatter / randoms in the data
    """

    positron_range: bool = None
    non_collinearity: bool = None
    residual_blur_mm: tuple = None
    doi_points: int = None
    scatter: bool = True
    randoms: bool = True

    def apply(self, scanner):
        sc = copy.deepcopy(scanner)
        P = sc.physics
        if self.positron_range is not None:
            P["positron_range"]["enabled"] = bool(self.positron_range)
        if self.non_collinearity is not None:
            P["non_collinearity"]["enabled"] = bool(self.non_collinearity)
        if self.residual_blur_mm is not None:
            r = self.residual_blur_mm
            P["residual_intrinsic_fwhm_mm"] = [float(r)] * 3 if np.ndim(r) == 0 else [float(v) for v in r]
        if self.doi_points is not None:
            P["doi_points"] = int(self.doi_points)
        return sc


@dataclass
class Object:
    """What is scanned: activity (any unit) and 511 keV attenuation (1/mm) on one grid.

    mu_recon is the attenuation used for correction (e.g. from a CT); defaults to mu.
    labels : optional integer map (organs, lesions) for analysis.
    """

    activity: np.ndarray
    mu: np.ndarray
    mu_recon: np.ndarray = None
    labels: np.ndarray = None
    meta: dict = field(default_factory=dict)

    @classmethod
    def from_nifti(cls, activity_path, mu_path, labels_path=None):
        act, aff = load_nifti(activity_path)
        mu, _ = load_nifti(mu_path)
        lab = load_nifti(labels_path)[0].astype(np.int32) if labels_path else None
        return cls(act.astype("f4"), mu.astype("f4"), labels=lab, meta=dict(affine=aff))


class SystemMatrix:
    """Scanner + image grid + sampled crystal pairs (LORs) + physics, on a compute backend."""

    def __init__(self, scanner, grid, n_lors=1_000_000, lor_seed=0, lor_codes=None, mode="3d",
                 max_ring_difference=None, physics=None, device="auto", chunk=50_000):
        sc = load_scanner(scanner) if isinstance(scanner, str) else scanner
        self.physics = physics or Physics()
        self.scanner = self.physics.apply(sc)
        self.grid = grid
        if lor_codes is not None:
            a, b = lors_from_codes(self.scanner, np.asarray(lor_codes))
        else:
            a, b = sample_lors(self.scanner, n_lors, seed=lor_seed, mode=mode, max_ring_difference=max_ring_difference)
        self.system = PETSystem(get_backend(device), self.scanner, a, b, grid.origin_mm, grid.voxel_mm, grid.shape, chunk=chunk)
        self.backend = self.system.bk

    def simulate(self, obj, counts, seed):
        """One noisy acquisition of ``obj`` with the totals in ``counts`` (CountBudget)."""
        mu_r = obj.mu if obj.mu_recon is None else obj.mu_recon
        return simulate_scan(self.system, obj.activity, obj.mu, mu_r, counts, seed=seed,
                             scatter=self.physics.scatter, randoms=self.physics.randoms)

    def adjoint_check(self):
        return self.system.adjoint_check()

    def to_numpy(self, x):
        return np.asarray(self.backend.asnumpy(x), dtype="f4")


class BSREM:
    """Penalised reconstruction. ``prior`` is any cassoulet_pet.priors.Prior (default RDP(40))."""

    def __init__(self, system, prior=None, psf_fwhm_mm=(4.5, 4.5, 4.5), subsets=10, step0=0.8, beta_mask=None):
        from .priors import RDP

        self.sm, self.prior = system, prior or RDP(40)
        self.kw = dict(psf_fwhm_mm=tuple(psf_fwhm_mm), subsets=subsets, step0=step0, beta_mask=beta_mask)

    def __call__(self, scan, passes=35, warmup_passes=5, callback=None):
        kw = dict(self.kw)
        if kw["beta_mask"] is not None:
            kw["beta_mask"] = self.sm.backend.xp.asarray(kw["beta_mask"], dtype=bool)
        x, info = _bsrem(self.sm.system, scan, beta=getattr(self.prior, "beta", 0.0), prior=self.prior,
                         passes=passes, warmup_passes=warmup_passes, callback=callback, **kw)
        return self.sm.to_numpy(x), info


class OSEM:
    """Unpenalised OSEM with the same PSF model."""

    def __init__(self, system, psf_fwhm_mm=(4.5, 4.5, 4.5), subsets=10):
        self.sm, self.psf, self.subsets = system, tuple(psf_fwhm_mm), subsets

    def __call__(self, scan, iterations=3):
        return self.sm.to_numpy(_osem(self.sm.system, scan, self.psf, subsets=self.subsets, iterations=iterations))
