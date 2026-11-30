<p align="center"><img src="docs/source/_static/assets/cassoulet-logo.png" width="180" alt="CASSOULET logo"></p>

# CASSOULET PET

**C**ompositional **A**natomical **S**patial **S**ynthesizer for gr**OU**nd-truth **LE**sion Expor**T**: PET data
with a known ground truth on research models of the GE Discovery MI 5-ring and Omni Legend 32. Developed during
a PhD at IUCT Oncopole, Toulouse. Apache 2.0. A CUDA GPU is recommended (CuPy or PyTorch); CPU works for small grids.

$$\bar y_{it} = c_T\,\varepsilon_i A_i \sum_k w_{ik}\,[P_{ikt}(\mathcal{B}x)] + c_S s_{it} + c_R r_i/n_t,\qquad y_{it}\sim\mathrm{Poisson}(\bar y_{it})$$

Positron range (Levin–Hoffman), 0.5° non-collinearity, 3 × 3 DOI quadrature, TOF (29 × 169.26 ps, 385 ps),
TOF single-scatter simulation, singles-product randoms, counts conditioned on measured prompts, delays and scatter
fraction; BSREM with the relative-difference prior, or OSEM. Joseph projectors from parallelproj.
Full definitions: [Data model](docs/source/data_model.md).

## What is this, in plain terms

A PET scan shows where a radioactive tracer is in the body. To test a scanner setting, a reconstruction method or
an AI model, you need images where **the true answer is known**, and real patients never give you that.

CASSOULET makes such images. You describe an object (a phantom or a patient-like anatomy with lesions), it
simulates what a real GE scanner would record, reconstructs the image the way the clinic would, and measures how
far the result is from the truth. It is a **simulator with its own reconstruction and analysis**, not a scanner
reconstruction product and not a CAD tool.

It sits between fast image-based simulators and slow Monte Carlo ones: physics detailed enough to match measured
scans at two hospitals, fast enough (minutes on one GPU) to run hundreds of scenarios. A **study harness** can run whole studies hands-off: an AI agent designs, runs and reports a study, and the harness checks the result against hidden ground truth.

<p align="center"><img src="docs/source/_static/assets/where_cassoulet_sits.png" width="95%" alt="CASSOULET among PET simulators and workflow coverage"></p>

<p align="center"><img src="docs/source/_static/assets/harness_loops.svg" width="95%" alt="Study harness: four nested loops and agent tiers"></p>

## Evidence

| Study | Result |
|---|---|
| [NEMA micro-spheres vs measurement and DUETTO](docs/source/evidence/r8_nema_duetto.md) | RC curves for 3.95–12.43 mm spheres at SBR 2:1–8:1 track the measured DMI scans and DUETTO; both simulators over-recover at 8:1 |
| [Two facilities, porous phantom](docs/source/evidence/two_facility.md) | 20 measured volumes, 2 sites, 2 scanners: RCmean bias −2.2 to −2.9 %, MARE 3.9–8.3 %, 377 / 576 equivalent at ±10 % |
| [Abdominal phantom](docs/source/evidence/abdominal.md) | organ RCmean 0.95–1.01, 11 inserted lesions; proof of concept, no measurement |
| [Reproduction](docs/source/evidence/reproduction.md) | archived validation scan reproduced bit for bit, also by an autonomous agent |

<p align="center"><img src="docs/source/_static/evidence/two_facility/Fig1_framework.png" width="90%" alt="Two-facility validation"></p>
<p align="center"><img src="docs/source/_static/evidence/r8/rc_experiment_duetto_cassoulet.png" width="70%" alt="RC vs sphere size: measurement, DUETTO, CASSOULET"></p>

## Install

```bash
conda env create -f environment.yml        # CuPy;   environment-torch.yml for PyTorch, environment-cpu.yml for CPU
pip install -e .
cassoulet-pet info
```

## Use

```python
import cassoulet_pet as cp
setup = cp.build_system("dmi_5r", *cp.fov_grid("dmi_5r", 256), n_lors=3_000_000)
activity, mu, _, spheres = cp.iec_like(setup.shape, setup.voxel_mm, sphere_to_background=4.0)
scan = cp.simulate_scan(setup.system, activity, mu, mu, cp.CountBudget(2.0e8, 4.0e7, 0.30), seed=1)
image = cp.reconstruct(setup, scan, method="bsrem", beta=40, psf_fwhm_mm=(3.6125, 3.6125, 3.825))
cp.save_nifti("bsrem.nii.gz", image, setup.origin_mm, setup.voxel_mm)
```

β is on the CASSOULET scale (validated: DMI 40, Omni Legend 17.5); it is not a vendor β.

## Documentation

[Installation](docs/source/installation.md) · [Data model](docs/source/data_model.md) ·
[Scanner models](docs/source/scanners.md) · [Tutorials](docs/source/tutorials/index.md) ·
[Study harness](docs/source/harness.md) · [Credits and licences](docs/source/credits.md)

## What this package is not

Not a vendor system matrix, not Monte Carlo, not true listmode (binned TOF data on sampled crystal pairs), and
the reconstruction uses the known expected scatter and randoms. Dead time and multiple scatter are carried by the
count budget, not modelled.

The legacy MATLAB version will be released in `legacy/matlab/`.

## Cite

Nalla SKK et al. Cassoulet Sim 3D against measured images of a 3D-printed porous phantom at two facilities.
EJNMMI Physics (submitted 2026). Third-party components and their licences: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
