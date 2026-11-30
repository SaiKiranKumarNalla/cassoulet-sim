<p align="center"><img src="docs/assets/cassoulet-logo.png" alt="CASSOULET" width="520"></p>

# CASSOULET PET

**C**ompositional **A**nthropomorphic **S**patial **S**ynthesizer f**O**r gro**U**nd-truth **L**esion **E**xpor**T**

CASSOULET was designed and built by Sai Kiran Kumar Nalla during his PhD in medical imaging and radiophysics at
IUCT Oncopole / Université de Toulouse, as a way to generate PET images with a known ground truth. This
repository is its open-source release:

- `src/cassoulet_pet`: the Python PET simulator, with an optional CT simulator.
- `legacy/matlab`: the original MATLAB "Simulator with CT", which will be released here.

A VeriTomiX open-source project.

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
- The scanner models are the authors' own parameter sets, built from public specifications and tuned on
  phantom measurements. They are not vendor system matrices.

## Backends

The same code runs on three array backends, chosen with `get_backend(device)`:

| `device` | Arrays | Notes |
|---|---|---|
| `"torch"`, `"torch-cuda"`, `"torch-cpu"` | PyTorch tensors | Inputs/outputs are tensors, easy to combine with PyTorch pipelines |
| `"cuda"` | CuPy | Reference backend; bit-identical to the validation runs |
| `"cpu"` / `"auto"` | NumPy (CuPy if a GPU is found with `"auto"`) | Slow for full 3D scans |

Deterministic results (projections, scatter, reconstruction) agree across backends to floating-point
precision. Poisson noise comes from each library's own generator, so noisy data from PyTorch are
statistically equivalent to, not bit-identical with, a CuPy run with the same seed.

## Installation

parallelproj and its compiled library come from conda-forge. Pick one environment:

| File | Backend | Use when |
|---|---|---|
| `environment.yml` | CuPy (CUDA 12) | Reference backend, bit-exact with the validation runs |
| `environment-torch.yml` | PyTorch (CUDA 12) | You work in PyTorch; results are statistically equivalent |
| `environment-cpu.yml` | NumPy | Tests and small grids only |

```bash
conda env create -f environment-torch.yml   # or environment.yml / environment-cpu.yml
conda activate cassoulet-pet-torch
cassoulet-pet info                          # lists scanners and which backends work
```

Or install into an existing environment:

```bash
conda install -c conda-forge parallelproj libparallelproj
pip install -e ".[gpu]"     # CuPy backend
pip install -e ".[torch]"   # PyTorch backend
pip install -e ".[ct]"      # CT simulator (also: conda install -c conda-forge astra-toolbox)
```

PyTorch is optional. Nothing imports it unless you ask for a `torch` backend.

## Command line

```bash
cassoulet-pet simulate --phantom iec --scanner omni_legend_32 --mode 3d --recon bsrem --beta 0.5 \
    --duration 120 --device torch --out run1        # writes truth.nii.gz, bsrem.nii.gz, report.json
cassoulet-pet simulate --mode 2.5d --max-ring-difference 4 --recon osem --iterations 3
```

Options include:
- acquisition mode: `--mode 2d|2.5d|3d`
- reconstruction: `--recon osem|bsrem`
- count level: `--prompts`, or `--duration` for a frame time
- grid: `--matrix`, `--slices`, `--voxel`

## Quick start

```python
import numpy as np
import cassoulet_pet as cp3

bk = cp3.get_backend("torch")                 # PyTorch (CUDA if available); or "cuda" (CuPy), "cpu" (NumPy)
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

## Examples

[`examples/`](examples) holds short, independent scripts. Each takes `--device` and `--fast`, and writes
NIfTI images plus a `results.json`.

| Script | Topic |
|---|---|
| `01_reproduce_reference_scan.py` | Exact reproduction of an archived validation scan |
| `02_lesion_insertion.py` | Analytic, cold-core, cube-diluted and mask-based textured lesions |
| `03_analytic_phantom_recon.py` | IEC-like phantom, OSEM vs BSREM, contrast recovery |
| `04_acquisition_modes.py` | 2D vs 2.5D vs 3D |
| `05_acquisition_time.py` | Frame duration and noise (about 1/sqrt(t)) |
| `06_noise_realisations.py` | Multiple Poisson realisations, ensemble noise, bias, β sweep |
| `07_ct_simulation.py` | CT from a label map |
| `08_matrix_size.py` | Reconstruction matrix 128 / 256 / 384 from one simulation |
| `09_insert_into_nifti.py` | Lesion insertion into your own NIfTI data |

## Package layout

```
cassoulet_pet/
  backends/     NumPy / CuPy / PyTorch array backends
  scanner/      scanner models, LOR sampling (2D / 2.5D / 3D)
  scanners/     bundled scanner parameter files (JSON)
  physics/      geometry, detector response (DOI, positron range), normalisation, attenuation, scatter
  projection/   PETSystem: projectors + physics
  simulation/   count budgets, trues/scatter/randoms, Poisson noise
  recon/        OSEM, BSREM, relative difference prior
  lesions/      analytic and mask-based lesion preparation and insertion
  phantoms.py   cylinder and IEC-like phantoms
  metrics.py    COV, contrast recovery, ensemble noise
  pipeline.py   build_system / simulate_and_reconstruct one-call helpers
  io/           NIfTI
  ct/           CT simulator (optional)
  cli/          the cassoulet-pet command
```

## Main API

| Area | Functions |
|---|---|
| One call | `build_system`, `simulate_and_reconstruct`, `reconstruct` |
| Scanners | `load_scanner`, `sample_lors(mode="2d"\|"2.5d"\|"3d")`, `lors_from_codes` |
| System | `PETSystem` (data model, reconstruction projector, `adjoint_check`) |
| Simulation | `simulate_scan`, `CountBudget` (`.from_rates`, `.scaled`), `project` (noise-free projections) |
| Phantoms / metrics | `cylinder`, `iec_like`, `metrics.coefficient_of_variation`, `metrics.contrast_recovery`, `metrics.ensemble_noise` |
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

CASSOULET was developed during a PhD at IUCT Oncopole / Université de Toulouse. This package is the Python
release of the PET simulation core. Its lesion tools are ported from the earlier MATLAB implementation, which
will be published in [`legacy/matlab`](legacy/matlab).

## Citing

Manuscript in preparation: S. K. K. Nalla, Q. Maronnier, T. Palchan-Hazan, O. Caselles, J. A. Kennedy,
*Retrospective benchmarking of a physics-based PET simulator against two-facility measurements of a porous
3D-printed phantom.* Until it is published, please cite this repository.

## Credits and licences

[docs/CREDITS.md](docs/CREDITS.md) lists the published methods implemented here (BSREM, RDP, SSS, OSEM,
the Joseph projector and others) with citations. It also states what is original to CASSOULET: the
simulation design, the scanner parameter sets, the reconstruction implementation, the lesion tools and the
CT simulator.

Licences of the libraries used are in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). The optional CT
extra uses the ASTRA Toolbox (GPL-3.0).

CASSOULET PET itself is under the Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).
