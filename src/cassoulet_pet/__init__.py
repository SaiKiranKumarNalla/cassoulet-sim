"""CASSOULET PET: a physics-based 3D PET simulator with lesion tools (CT simulation in cassoulet_pet.ct).

Typical use::

    import cassoulet_pet as cp3
    bk = cp3.get_backend("auto")                       # CUDA GPU recommended
    sc = cp3.load_scanner("dmi_5r")
    a, b = cp3.sample_lors(sc, 3_000_000, seed=1)
    system = cp3.PETSystem(bk, sc, a, b, origin_mm, voxel_mm, shape)
    scan = cp3.simulate_scan(system, activity, mu, mu, cp3.CountBudget(2e8, 4e7, 0.3), seed=1)
    image, info = cp3.bsrem(system, scan, beta=..., psf_fwhm_mm=(...))
"""
from .attenuation import ct_to_mu511, uniform_mu
from .backend import get_backend
from .io import load_nifti, save_nifti
from .lesions import (analytic_lesion, insert_analytic, insert_lesion, local_background,
                      prepare_lesion_from_mask)
from .projector import PETSystem
from .recon import bsrem, osem
from .scanner import load_scanner, lors_from_codes, sample_lors
from .simulate import CountBudget, ScanData, project, simulate_scan

__version__ = "0.1.0"
