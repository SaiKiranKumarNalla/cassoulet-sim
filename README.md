# CASSOULET PET

A physics-based 3D PET simulator in Python. You get lesion preparation, lesion insertion, forward projection
and penalised reconstruction, plus an optional CT simulator.

CASSOULET PET turns a voxelised activity map and an attenuation map into realistic list-of-LOR PET data and
reconstructed images:

- **Detector geometry.** Polygonal module geometry for the bundled scanners: GE Discovery MI 5-ring (TOF) and
  Omni Legend 32 cm (non-TOF).
- **Physics.** Depth of interaction / parallax (3×3 sub-LORs per crystal pair), F-18 positron range,
  non-collinearity and a residual detector blur.
- **TOF.** Time-of-flight projection (Joseph projectors from [parallelproj](https://github.com/gschramm/parallelproj)).
- **Scatter and randoms.** Single-scatter simulation (Watson, TOF-resolved) and singles-product randoms.
- **Counts and noise.** Count totals imposed from a measured or chosen budget, then Poisson noise.
- **Reconstruction.** BSREM with a relative difference prior and an image-space resolution model, plus OSEM.
- **Lesions.** Resampling a segmented lesion mask to the PET grid with partial-volume accuracy, filled as
  homogeneous, necrotic, crescent or textured uptake; analytic sphere / cold-core / crescent lesions with
  optional cube inserts.
- **CT (optional).** A polychromatic fan-beam CT simulator with tissue materials, noise, beam-hardening
  correction, FBP/PWLS and projection-domain lesions.

It was benchmarked against two-site measurements of a 3D-printed phantom on both bundled scanners; see
[VALIDATION.md](VALIDATION.md).

> **A CUDA GPU is strongly recommended.** Everything runs on NumPy/CPU, but a full 3D scan (3 million LORs,
> 256×256×89 voxels, 40 BSREM passes) takes about 5 minutes on an NVIDIA T4 and hours on a CPU. The CT
> simulator requires a GPU.

## What this package is not

- It is not a Monte Carlo code. For photon-level transport use GATE; for a mature reconstruction toolbox use
  [PyTomography](https://github.com/PyTomography/PyTomography), STIR or CASToR. CASSOULET PET is a fast
  analytical simulator meant for generating realistic images with known ground truth.
- It does not ship vendor-matched reconstruction settings. β, the reconstruction PSF and the step size are
  your inputs.
- Scanner models are research approximations built from public specifications, not vendor system matrices.

## Installation

parallelproj and its compiled library come from conda-forge:

```bash
conda env create -f environment.yml      # CUDA 12, parallelproj 1.10.2, CuPy 13 (reference environment)
conda activate cassoulet-pet
```

or into an existing environment:

```bash
conda install -c conda-forge parallelproj libparallelproj   # add cupy for GPU
pip install -e .            # [ct] adds the CT dependencies (also: conda install -c conda-forge astra-toolbox)
```

## Quick start

```python
import numpy as np
import cassoulet_pet as cp3

bk = cp3.get_backend("auto")                  # CUDA if available, else CPU (with a warning)
scanner = cp3.load_scanner("dmi_5r")          # or "omni_legend_32", or your own JSON

shape, voxel = (256, 256, 89), (2.34375, 2.34375, 2.8)
origin = [-(n - 1) / 2 * v for n, v in zip(shape, voxel)]

# activity (any unit) and 511 keV attenuation (1/mm), e.g. from CT: mu = cp3.ct_to_mu511(ct_hu)
activity, mu = ..., ...

# insert a 15 mm sphere at contrast 4 into the local background
centre = (140, 120, 44)
bg = cp3.local_background(activity, centre, voxel)["mean"]
activity = cp3.insert_analytic(activity, cp3.analytic_lesion(centre, voxel, bg, diameter_mm=15, contrast=4, cube_mm=0))

a, b = cp3.sample_lors(scanner, 3_000_000, seed=1)
system = cp3.PETSystem(bk, scanner, a, b, origin, voxel, shape)
scan = cp3.simulate_scan(system, activity, mu, mu,
                         cp3.CountBudget(prompts=2.0e8, delays=4.2e7, scatter_fraction=0.30), seed=7)
image, info = cp3.bsrem(system, scan, beta=1.0, psf_fwhm_mm=(3.6, 3.6, 3.8))
cp3.save_nifti("recon.nii.gz", bk.asnumpy(image), origin, voxel)
```

See [`examples/`](examples) for a complete script with a cylinder phantom, mask-based lesions and the CT
simulator.

## Main API

| Area | Functions |
|---|---|
| Scanners | `load_scanner`, `sample_lors`, `lors_from_codes` |
| System | `PETSystem` (data model, reconstruction projector, `adjoint_check`) |
| Simulation | `simulate_scan`, `CountBudget`, `project` (noise-free projections) |
| Reconstruction | `bsrem`, `osem` |
| Lesions | `prepare_lesion_from_mask`, `insert_lesion`, `analytic_lesion`, `insert_analytic`, `local_background` |
| Attenuation / IO | `ct_to_mu511`, `uniform_mu`, `load_nifti`, `save_nifti` |
| CT | `cassoulet_pet.ct.simulate_ct`, `materials_json`, `label_table_from_names` |

## Tests

```bash
pytest                       # unit tests; projection tests run when parallelproj is installed
python scripts/reproduce_reference_scan.py --help     # bit-level reproduction of an archived validation scan (GPU)
```

## Origin

CASSOULET (*Compositional Anthropomorphic Spatial Synthesizer for ground-truth Lesion Export*) was developed
during a PhD at IUCT Oncopole / Université de Toulouse. This package is the Python release of the PET
simulation core; the lesion tools are ported from the earlier MATLAB implementation.

## Citing

Manuscript in preparation: S. K. K. Nalla, Q. Maronnier, T. Palchan-Hazan, O. Caselles, J. A. Kennedy,
*Retrospective benchmarking of a physics-based PET simulator against two-facility measurements of a porous
3D-printed phantom.* Until it is published, please cite this repository.

## Licence

To be confirmed before public release.
