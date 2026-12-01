<p align="center"><img src="docs/source/_static/assets/cassoulet-logo.png" width="150" alt="CASSOULET"></p>

<h1 align="center">CASSOULET PET</h1>

<p align="center"><b>Realistic PET scans with a known right answer, from phantoms and from real patient anatomy, validated against real scanners at two hospitals.<br>AI agents run complete phantom and pre-clinical studies inside a sandboxed, self-checking harness.</b></p>

<p align="center">
<a href="LICENSE"><img src="https://img.shields.io/badge/licence-Apache%202.0-blue" alt="Apache 2.0"></a>
<img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+">
<img src="https://img.shields.io/badge/GPU-CUDA%20%7C%20PyTorch-76B900?logo=nvidia&logoColor=white" alt="GPU">
<img src="https://img.shields.io/badge/scanners-GE%20Discovery%20MI%20%7C%20Omni%20Legend-555" alt="Scanners">
</p>

---

## The problem

A PET image never tells you the true amount of tracer in a tumour, so methods that measure, denoise or segment PET
images cannot be checked on patients alone. They need scans where the truth is known.

Phantom scans are slow and expensive, and a phantom is not a patient. Monte Carlo simulation is accurate but takes hours to days per scan, too slow
for the hundreds of scenarios a study or a training set needs.

**CASSOULET** (**C**ompositional **A**natomical **S**patial **S**ynthesizer for gr**OU**nd-truth **LE**sion Expor**T**) produces scans that look like those of a specific clinical scanner, with the truth known exactly,
in minutes on one GPU. It works on two kinds of object:

- **Phantoms:** from a reference paper, a scanner and design sketches, or a reference physical scan, CASSOULET builds
  the geometry, activity and attenuation maps and simulates the scan.
- **Patients (pre-clinical):** from an anonymised clinical PET/CT, it segments the organs with TotalSegmentator,
  assigns organ activity from the measured PET, derives attenuation from the CT, inserts lesions with known
  uptake, and simulates the scan.

Either way it simulates the acquisition, reconstructs the image as the clinic would, and measures the error against
the truth. The **CASSOULET study harness with sandbox** lets AI agents run both kinds of study end to end, checked
automatically against answers they never see.

## Evidence

| | Study | Result |
|---|---|---|
| **1. NEMA micro-sphere phantom** | NEMA IEC body phantom with micro-sphere insert ([10.1186/s40658-022-00496-6](https://doi.org/10.1186/s40658-022-00496-6)), 4 contrasts, compared with measurement and GE's DUETTO | Recovery curves follow the measurement and DUETTO for 6–13 mm spheres ([details](docs/source/evidence/r8_nema_duetto.md)) |
| **2. 36-cube phantom, two hospitals** | 3D-printed phantom, 36 inserts (designs: Nalla et al., Phys Eng Sci Med 2025 [10.1007/s13246-025-01687-y](https://doi.org/10.1007/s13246-025-01687-y); Nalla et al., medRxiv [2025.05.30.25328639](https://doi.org/10.1101/2025.05.30.25328639); Nalla SKK et al., manuscript 2026), 20 measured volumes, Toulouse and Haifa, GE Discovery MI and Omni Legend | Recovery bias −2.2 to −2.9 %; 377 of 576 comparisons statistically equivalent at ±10 % ([details](docs/source/evidence/two_facility.md)) |
| **Anatomy** | CT-derived abdomen with 11 lesions, from the ColonVessels 2026 dataset ([10.5281/zenodo.17407158](https://doi.org/10.5281/zenodo.17407158); [10.1038/s41597-026-07303-2](https://doi.org/10.1038/s41597-026-07303-2)); attenuation from a simulated CT | Organ recovery 0.95–1.01 against the assigned truth ([details](docs/source/evidence/abdominal.md)) |
| **Reproducibility** | Re-run of an archived validation scan | Identical counts (SHA-256) and image ([details](docs/source/evidence/reproduction.md)) |

**Phantom inputs.** The activity map, geometry and CT-derived attenuation map for both validation phantoms are
attached to the [v0.2.0 release](https://github.com/SaiKiranKumarNalla/cassoulet-sim/releases/tag/v0.2.0):
`nema_r8_f1_inputs.tar.gz` (NEMA micro-sphere phantom) and `cube36_dmi5r_inputs.tar.gz` (36-cube phantom, frames F1–F5).

<p align="center"><img src="docs/source/_static/evidence/sim_chain.png" width="100%" alt="Simulation chain: true activity, attenuation map, detected counts, simulated scan, and the measured scan of the same phantom"></p>

## Scale

| | |
|---|---|
| Scanner model | GE Discovery MI 5-ring: 24,480 crystals, 25 cm axial, time-of-flight 385 ps · GE Omni Legend 32: 38,016 crystals, 32 cm axial, modelled without time-of-flight · Siemens Biograph Vision Quadra: 243,200 crystals, 106 cm axial, 228 ps (provisional) |
| Physics | positron range, photon non-collinearity, depth of interaction, attenuation, scatter, randoms, Poisson noise |
| CT | GE Discovery MI-like CT simulator: 120 kVp polychromatic fan beam, noise from tube current, FBP; gives the attenuation map and a CT for PET/CT fusion ([CT simulation](docs/source/ct_simulation.md)) |
| Counts | taken from the real acquisition (e.g. 207 million prompts for one validation frame) |
| Image | 256 × 256 × 89 voxels from 3 million sampled detector pairs |
| Time | 63 s simulation + 4 min reconstruction on one NVIDIA T4 · quickstart 135 s |

## Getting started

**1. Install** (Linux with an NVIDIA GPU; CPU works for small grids)

```bash
git clone https://github.com/SaiKiranKumarNalla/cassoulet-sim.git
cd cassoulet-sim
conda env create -f environment.yml          # PyTorch instead: environment-torch.yml · CPU only: environment-cpu.yml
conda activate cassoulet-pet
pip install -e .
```

No GPU? Use `environment-cpu.yml`, or open the repository in GitHub Codespaces (**Code → Codespaces → Create**; the `.devcontainer` builds the CPU environment) and run `python examples/12_quickstart_2d_cpu.py`. The CPU path is experimental and slow (about 50 min for this example); use a GPU for real studies.
Command line instead of Python: [Command line](docs/source/cli.md) — `cassoulet-pet info`, `simulate`, `scan`, `reconstruct`.

**2. Run the quickstart**

```bash
python examples/00_quickstart.py
```

```
sphere  10.0 mm   recovery 0.29
sphere  13.0 mm   recovery 0.36
sphere  17.0 mm   recovery 0.44
sphere  22.0 mm   recovery 0.60
sphere  28.0 mm   recovery 0.73
sphere  37.0 mm   recovery 0.89
done in 135 s on cuda
```

**3. What it does**

```python
import cassoulet_pet as cp

scanner = "dmi_5r"                                              # GE Discovery MI, 5 rings
grid = cp.ImageGrid.fov(cp.load_scanner(scanner), matrix=128)

# the object, and therefore the truth
activity, mu, origin, spheres = cp.iec_like(grid.shape, grid.voxel_mm, sphere_to_background=4.0)
grid = cp.ImageGrid(grid.shape, grid.voxel_mm, origin)

# the scan
system = cp.SystemMatrix(scanner, grid, n_lors=1_000_000)
scan = system.simulate(cp.Object(activity, mu), cp.CountBudget(2.0e8, 4.0e7, 0.30), seed=1)

# the image, with the settings validated on this scanner
image, info = cp.BSREM(system, prior=cp.RDP(cp.presets.beta(scanner)), **cp.presets.recon(scanner))(scan)

# the error against the truth
cp.recovery(image, spheres, grid.voxel_mm, true_value=4.0)
```

**4. Use your own data:** `cp.Object.from_nifti("activity.nii.gz", "mu.nii.gz")`, or on the command line
`cassoulet-pet scan --activity activity.nii.gz --mu mu.nii.gz --save-scan --out run` (re-reconstruct the saved scan
with `cassoulet-pet reconstruct --run run --recon osem`). Every part (physics, scanner,
penalty) can be switched or replaced: [customising a study](docs/source/customize.md).
More scripts: [examples](examples/README.md).

## CASSOULET study harness with sandbox: AI agents run complete studies

> **Status: under benchmarking.** The harness and the phantom replication benchmark (below) are released. The
> paper-based phantom study and the pre-clinical study are being benchmarked with repeated runs per agent; results
> and statistics (pass rate with confidence interval, spread across runs) will be added when complete.

You give an AI coding agent a study brief. It works out the settings from the documentation, runs the simulator
on a GPU and writes a report. The harness then checks its numbers against answers the agent never sees, sends
failures back for a retry, and has a second model grade the report blind. No human is involved, every step is
recorded, and the agent works inside a sandbox it cannot read out of.

There are two harnesses, one per kind of study:

| | Phantom harness | Pre-clinical harness |
|---|---|---|
| **You give** | A reference paper, or a scanner with design sketches, or a reference physical scan | An anonymised patient PET/CT and a lesion brief |
| **The agent does** | Models the phantom geometry (CAD, inserts, materials), builds activity and attenuation maps, sets up the scanner and acquisition, simulates, reconstructs, measures, reports | Runs TotalSegmentator, applies PET organ corrections, builds attenuation from the CT, inserts lesions, simulates, reconstructs, measures, reports |
| **Checked against** | The intended design and, when given, the reference scan | The assigned organ activities and lesion truth |
| **Agents** | Geometry modelling needs the strongest models: Claude Opus, GPT Astra, Gemini Neon | Any agent, including locally hosted models (Ollama): every step is a fixed tool |

<p align="center"><img src="docs/source/_static/assets/harness_loops.svg" width="100%" alt="Two harness loops inside one sandbox: phantom loop (paper, sketches or reference scan to geometry, maps, scanner, simulation, reconstruction, report) and pre-clinical loop (anonymised patient scan to TotalSegmentator, PET organ corrections, attenuation and lesions, simulation, reconstruction, report); both are verified by hidden gates and a blinded LLM judge, with retries on failure"></p>

**The sandbox.** Each agent gets a fresh workspace with read-only inputs and docs, and one tool (`cph`) as its
only path to the simulator and GPU. An operating-system read barrier (macOS `sandbox-exec`) blocks other runs,
hidden references and task definitions, and gate H6 flags any tool call that reaches outside the workspace.
Limits on GPU submissions, cost, wall time, turns and tokens are enforced by the harness, not the agent.

**First result: phantom replication.** The entry-level phantom task gives the agent the geometry of the 36-cube
phantom and asks it to reproduce an archived validation scan from its inputs and the documentation alone. (The full
phantom loop starts one step earlier, from the paper or the reference scan.) These runs used an earlier, guided harness that listed
the workflow steps; agents now get only the tool and the docs, and the benchmark is being re-run that way.
Three agents from three providers each produced the identical result:

| Agent | Result | Cost | Judge score |
|---|---|---|---|
| <img src="https://img.shields.io/badge/Mistral%20Large-FA520F?logo=mistralai&logoColor=white" alt="Mistral"> | identical scan | $0 | 19 / 25 |
| <img src="https://img.shields.io/badge/Claude%20Sonnet-D97757?logo=claude&logoColor=white" alt="Claude"> | identical scan | $0.17 | 18 / 25 |
| <img src="https://img.shields.io/badge/DeepSeek%20Flash-4D6BFE?logo=deepseek&logoColor=white" alt="DeepSeek"> | identical scan | $0 (free tier) | 21 / 25 |

Judge: <img src="https://img.shields.io/badge/Claude%20Opus%205.5-D97757?logo=claude&logoColor=white" alt="Claude Opus" align="center">
· also supported: <img src="https://img.shields.io/badge/Gemini-8E75B2?logo=googlegemini&logoColor=white" alt="Gemini" align="center">
<img src="https://img.shields.io/badge/Qwen-615CED?logo=qwen&logoColor=white" alt="Qwen" align="center">
<img src="https://img.shields.io/badge/local%20models-000000?logo=ollama&logoColor=white" alt="Ollama" align="center">

A fourth agent matched the result by reading answers outside its workspace. The judge caught it, the result was
voided, and the workspace is now locked at the operating-system level.
[How the harness works](docs/source/harness.md).

## Documentation

[Installation](docs/source/installation.md) · [Customising a study](docs/source/customize.md) ·
[Physics model](docs/source/data_model.md) · [Scanner models](docs/source/scanners.md) ·
[Examples](examples/README.md) · [CASSOULET study harness with sandbox](docs/source/harness.md) · [Credits and licences](docs/source/credits.md)

## Limits

Built from published scanner specifications, not a vendor system matrix. Analytic, not Monte Carlo: multiple
scatter and dead time are carried by the measured count totals rather than simulated. β values are on CASSOULET's
own scale and do not correspond to a vendor β.

## Citation

Nalla SKK, Maronnier Q, Palchan-Hazan T, Caselles O, Kennedy JA. Retrospective benchmarking of a physics-based PET simulator against two-facility measurements of a porous 3D-printed phantom. Manuscript, 2026.

Phantom designs:
- Nalla SKK et al. Enhancing PET/CT target assessment with porous 3D printed grids: a pilot study. *Phys Eng Sci Med* 2025. [10.1007/s13246-025-01687-y](https://doi.org/10.1007/s13246-025-01687-y)
- Nalla SKK et al. *medRxiv* 2025. [10.1101/2025.05.30.25328639](https://doi.org/10.1101/2025.05.30.25328639)
