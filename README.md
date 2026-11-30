<p align="center"><img src="docs/source/_static/assets/cassoulet-logo.png" width="160" alt="CASSOULET"></p>

# CASSOULET PET

GPU simulator of clinical PET acquisitions with known ground truth. Given an activity map and an attenuation map,
it generates count-conditioned TOF data on research models of the GE Discovery MI 5-ring and Omni Legend 32,
reconstructs them (BSREM with a relative-difference prior, or OSEM) and reports recovery and noise against the truth.
An agent harness runs complete studies without a human in the loop and grades them against hidden references.

Apache 2.0 · Python ≥ 3.10 · CuPy or PyTorch (CUDA recommended; CPU for small grids)

## Validation

| Study | Data | Result |
|---|---|---|
| [NEMA IEC micro-spheres](docs/source/evidence/r8_nema_duetto.md) | DMI 5R, SBR 2:1–8:1, 3 frames each; GE DUETTO on the same acquisitions | RC tracks measurement for 6–13 mm spheres; both simulators over-recover at 8:1 |
| [Porous phantom, two facilities](docs/source/evidence/two_facility.md) | 20 measured volumes, 2 sites, DMI 5R and Omni Legend 32 | RCmean bias −2.2 to −2.9 %; MARE 3.9–8.3 %; 377 / 576 equivalent at ±10 % (TOST) |
| [Abdominal phantom](docs/source/evidence/abdominal.md) | CT-derived anatomy (ColonVessels pat_016), 11 lesions | Organ RCmean 0.95–1.01; proof of concept, no measurement |
| [Reproduction](docs/source/evidence/reproduction.md) | Archived DMI validation frame | Counts SHA-256 identical; image difference < 1e-6 |

<p align="center"><img src="docs/source/_static/evidence/two_facility/Fig1_framework.png" width="92%" alt="Two-facility validation"></p>

## Model

$$\bar y_{it} = c_T\,\varepsilon_i A_i \sum_k w_{ik}\,[P_{ikt}(\mathcal{B}x)] + c_S s_{it} + c_R r_i/n_t,\qquad y_{it}\sim\mathrm{Poisson}(\bar y_{it})$$

Positron range (Levin–Hoffman), non-collinearity, 3 × 3 depth-of-interaction quadrature, TOF (29 × 169.26 ps,
385 ps FWHM), TOF single-scatter simulation, singles-product randoms; totals conditioned on measured prompts,
delays and scatter fraction. DMI 5R, 256 × 256 × 89, 3 × 10⁶ crystal pairs: simulation 63 s, BSREM 40 passes
about 4 min on one T4. Definitions: [data model](docs/source/data_model.md); parameters and sources:
[scanner models](docs/source/scanners.md).

Not modelled: multiple scatter, dead time (both carried by the count budget). Not a vendor system matrix, not
Monte Carlo, not list mode.

## Study harness

<p align="center"><img src="docs/source/_static/assets/harness_loops.svg" width="100%" alt="Study harness"></p>

Any headless CLI agent (Claude Code, Mistral Vibe, OpenCode with hosted or local models) receives a brief, a
read-only sandbox and one tool. Deterministic gates compare its GPU outputs with hidden references; a blinded LLM
judge scores the report. Every prompt, tool call, token and file hash is recorded. On the replication task, three
agents from three providers reproduced the archived counts hash exactly. [Details](docs/source/harness.md).

## Install

```bash
conda env create -f environment.yml      # CuPy; environment-torch.yml or environment-cpu.yml
pip install -e .
cassoulet-pet info
```

## Example

```python
import cassoulet_pet as cp

scanner = "dmi_5r"
grid    = cp.ImageGrid.fov(cp.load_scanner(scanner), 256)
system  = cp.SystemMatrix(scanner, grid, n_lors=3_000_000, physics=cp.Physics())   # every effect switchable
activity, mu, _, spheres = cp.iec_like(grid.shape, grid.voxel_mm, sphere_to_background=4.0)
scan    = system.simulate(cp.Object(activity, mu), cp.CountBudget(2.0e8, 4.0e7, 0.30), seed=1)
image, info = cp.BSREM(system, prior=cp.RDP(40), **cp.presets.recon(scanner))(scan)
cp.save_nifti("bsrem.nii.gz", image, grid.origin_mm, grid.voxel_mm)
```

Penalties, physics, scanners and objects are replaceable: [building and customising a study](docs/source/customize.md).
β is on the CASSOULET scale (validated: DMI 5R 40, Omni Legend 32 17.5); it is not a vendor β.
Worked examples: [examples/](examples/README.md).

## Documentation

[Installation](docs/source/installation.md) · [Customising](docs/source/customize.md) · [Data model](docs/source/data_model.md) ·
[Scanner models](docs/source/scanners.md) · [Tutorials](docs/source/tutorials/index.md) ·
[Harness](docs/source/harness.md) · [Credits and licences](docs/source/credits.md)

## Citation

Nalla SKK et al. Cassoulet Sim 3D against measured images of a 3D-printed porous phantom at two facilities.
EJNMMI Physics, submitted 2026. Third-party components: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
