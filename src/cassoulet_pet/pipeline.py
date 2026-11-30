"""One-call helpers chaining scanner -> system -> simulation -> reconstruction."""

from dataclasses import dataclass, field

import numpy as np

from .backends import get_backend
from .recon import bsrem, osem
from .scanner import load_scanner, sample_lors
from .simulation import simulate_scan


@dataclass
class Setup:
    """A scanner, a LOR sample and the image grid, ready to simulate on."""

    system: object
    scanner: object
    origin_mm: tuple
    voxel_mm: tuple
    shape: tuple
    info: dict = field(default_factory=dict)


def build_system(
    scanner,
    shape,
    voxel_mm,
    origin_mm=None,
    n_lors=1_000_000,
    mode="3d",
    max_ring_difference=None,
    rows=None,
    device="auto",
    seed=0,
):
    """Load a scanner, sample LORs for an acquisition mode and build the projection system."""
    from .projection import PETSystem

    sc = load_scanner(scanner) if isinstance(scanner, str) else scanner
    if origin_mm is None:
        origin_mm = [-(n - 1) / 2 * v for n, v in zip(shape, voxel_mm)]
    a, b = sample_lors(
        sc, n_lors, seed=seed, mode=mode, max_ring_difference=max_ring_difference, rows=rows
    )
    system = PETSystem(get_backend(device), sc, a, b, origin_mm, voxel_mm, shape)
    return Setup(
        system, sc, tuple(origin_mm), tuple(voxel_mm), tuple(shape), dict(mode=mode, n_lors=n_lors)
    )


def recon_grid(setup, shape, voxel_mm, origin_mm=None):
    """Same scanner and LORs on a different image grid, e.g. simulate at 1 mm and reconstruct at 256 or 384.

    The simulated data (counts, background, weights) are per-LOR, so a scan simulated with ``setup`` can be
    reconstructed with the returned setup. By default the new grid is centred like the original.
    """
    from .projection import PETSystem

    if origin_mm is None:
        centre = [
            o + (n - 1) / 2 * v for o, n, v in zip(setup.origin_mm, setup.shape, setup.voxel_mm)
        ]
        origin_mm = [c - (n - 1) / 2 * v for c, n, v in zip(centre, shape, voxel_mm)]
    s = setup.system
    a, b = s.bk.asnumpy(s.ids_a), s.bk.asnumpy(s.ids_b)
    system = PETSystem(s.bk, setup.scanner, a, b, origin_mm, voxel_mm, shape)
    return Setup(
        system,
        setup.scanner,
        tuple(origin_mm),
        tuple(voxel_mm),
        tuple(shape),
        dict(setup.info, recon_grid=True),
    )


def fov_grid(scanner, matrix, slices=None):
    """Grid covering the scanner's transaxial FOV with ``matrix`` x ``matrix`` voxels (e.g. 256 or 384)."""
    from .scanner import load_scanner

    sc = load_scanner(scanner) if isinstance(scanner, str) else scanner
    g = sc.geometry
    fov = g.get("transaxial_fov_mm", 700.0)  # both bundled scanners: 70 cm
    nz = slices or 2 * g["crystal_rows"] - 1  # direct + cross planes (89 for the DMI 5-ring)
    dz = g["nominal_afov_mm"] / nz
    vxy = fov / matrix
    return (matrix, matrix, nz), (vxy, vxy, dz)


def reconstruct(
    setup, scan, method="bsrem", psf_fwhm_mm=4.5, beta=20.0, subsets=10, iterations=10, **kwargs
):
    """Reconstruct a simulated scan. method: "osem" or "bsrem". Returns a NumPy image."""
    psf = psf_fwhm_mm if np.ndim(psf_fwhm_mm) else (psf_fwhm_mm,) * 3
    if method == "osem":
        x = osem(setup.system, scan, psf, subsets=subsets, iterations=iterations)
    elif method == "bsrem":
        x, _ = bsrem(
            setup.system,
            scan,
            beta=beta,
            psf_fwhm_mm=psf,
            subsets=subsets,
            passes=iterations,
            **kwargs,
        )
    else:
        raise ValueError("method must be 'osem' or 'bsrem'")
    return np.asarray(setup.system.bk.asnumpy(x), dtype="f4")


def simulate_and_reconstruct(setup, activity, mu, budget, seed=1, **recon_kwargs):
    """Simulate one noisy scan and reconstruct it. Returns (image, scan)."""
    scan = simulate_scan(setup.system, activity, mu, mu, budget, seed=seed)
    return reconstruct(setup, scan, **recon_kwargs), scan
