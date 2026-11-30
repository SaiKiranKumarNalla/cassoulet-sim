# Command line

`pip install -e .` installs the `cassoulet-pet` command. It runs a full study — scanner, simulated counts,
reconstruction — without writing Python. Four subcommands:

| Subcommand | Purpose |
|---|---|
| `cassoulet-pet info` | list the bundled scanners and the available compute backends |
| `cassoulet-pet simulate` | simulate and reconstruct an analytic phantom (`iec` or `cylinder`) |
| `cassoulet-pet scan` | simulate and reconstruct your own NIfTI activity and attenuation maps |
| `cassoulet-pet reconstruct` | re-reconstruct a scan saved with `--save-scan`, with new reconstruction settings |

```bash
cassoulet-pet info
cassoulet-pet simulate --phantom iec --scanner dmi_5r --recon bsrem --beta 20 --device torch
```

`simulate` and `scan` share the same system, count-budget and reconstruction options.

## Shared options

**System**

| Option | Default | Meaning |
|---|---|---|
| `--scanner` | `dmi_5r` | `dmi_5r`, `omni_legend_32` or `quadra` (see [Scanner models](scanners.md)) |
| `--mode` | `3d` | `3d` (all ring differences), `2.5d` (ring difference ≤ `--max-ring-difference`) or `2d` (ring difference 0, direct planes) |
| `--max-ring-difference` | none | maximum ring difference, used by `2.5d` only (4 when unset) |
| `--lors` | `1000000` | number of sampled crystal pairs |
| `--device` | `auto` | `auto`, `cuda` (CuPy), `cpu` (NumPy), `torch`, `torch-cuda` or `torch-cpu`; `auto` uses CuPy on a CUDA GPU if present, else NumPy on the CPU |
| `--seed` | `1` | seed for the LOR sample and the Poisson noise |
| `--out` | `cassoulet_out` | output directory |

**Count budget**

| Option | Default | Meaning |
|---|---|---|
| `--prompts` | `1e8` | total prompts; with `--duration`, prompts per minute |
| `--duration` | `0` | frame duration in s; counts scale with time, noise as 1/√t. Unused when 0 |
| `--randoms-fraction` | `0.2` | randoms = this fraction of the prompts |
| `--scatter-fraction` | `0.3` | scatter = this fraction of (prompts − randoms) |
| `--save-scan` | off | also write `scan.npz` (counts, background, weights) for `reconstruct` |

**Reconstruction**

| Option | Default | Meaning |
|---|---|---|
| `--recon` | `bsrem` | `bsrem` (penalised) or `osem` |
| `--iterations` | `10` | OSEM iterations or BSREM penalised passes |
| `--subsets` | `10` | subsets per iteration |
| `--beta` | `20.0` | BSREM β on the CASSOULET scale; validated values are DMI 40, Omni Legend 17.5 (see [Building and customising a study](customize.md)) |
| `--psf` | `4.5` | reconstruction PSF FWHM in mm |

## info

No options. Prints the version, one line per bundled scanner (crystal rows × crystals per row, axial FOV, TOF
yes/no) and whether the `cuda`, `torch` and `cpu` backends are available.

```bash
cassoulet-pet info
```

## simulate

Simulates one acquisition of an analytic phantom and reconstructs it.

Additional options:

| Option | Default | Meaning |
|---|---|---|
| `--phantom` | `iec` | `iec` (NEMA-like body with six hot spheres) or `cylinder` (uniform water cylinder) |
| `--matrix` | `128` | transaxial matrix; the image grid is `matrix` × `matrix` × `--slices` |
| `--slices` | `60` | axial slices |
| `--voxel` | `4.0` | isotropic voxel size in mm |
| `--contrast` | `4.0` | sphere-to-background contrast of the `iec` phantom |

With `--mode 2d --slices 1` the study is a single-slice 2D one: only the middle crystal row is used.

Writes to `--out`: `truth.nii.gz` (the phantom), `<recon>.nii.gz` (e.g. `bsrem.nii.gz`), `scan.npz` when
`--save-scan` is given, and `report.json` (all options, the image grid, QC metrics such as `realized_prompts` and
`counts_sha256`, the wall time; for the `iec` phantom also the per-sphere recovery).

```bash
cassoulet-pet simulate --phantom iec --scanner dmi_5r --mode 3d --recon bsrem --beta 20 --device torch --save-scan --out run1
```

A small CPU run (minutes on a CPU-only machine):

```bash
cassoulet-pet simulate --phantom iec --mode 2d --slices 1 --matrix 64 --lors 200000 --prompts 1e6 --device cpu --out quick2d
```

## scan

Same as `simulate`, but the object is your own: NIfTI maps on one shared grid. The NIfTI grid is the image grid.

| Option | Default | Meaning |
|---|---|---|
| `--activity` | required | activity NIfTI, any unit |
| `--mu` | required | 511 keV attenuation NIfTI (1/mm) on the same grid as `--activity` |
| `--mu-recon` | none | attenuation used for correction (e.g. from a CT); default: `--mu` |
| `--labels` | none | optional integer label map (organs, lesions) on the same grid |

Writes to `--out`: `activity.nii.gz`, `mu.nii.gz`, `labels.nii.gz` (if `--labels` was given), `<recon>.nii.gz`,
`scan.npz` when `--save-scan` is given, and `report.json`.

```bash
cassoulet-pet scan --activity activity.nii.gz --mu mu_511.nii.gz --scanner dmi_5r --save-scan --out run1
```

## reconstruct

Re-reconstructs a scan saved with `--save-scan`. The run directory must contain `report.json` and `scan.npz`.
The system is rebuilt from the saved scanner, LOR count, mode and seed; the image grid is read from `report.json`.

| Option | Default | Meaning |
|---|---|---|
| `--run` | required | run directory with `report.json` and `scan.npz` |
| `--device` | `auto` | compute backend (as above) |
| `--out` | the run directory | where to write the image |
| `--recon`, `--iterations`, `--subsets`, `--beta`, `--psf` | the run's saved values | any option set here overrides the saved one |

Writes `<recon>.nii.gz` to `--out`.

```bash
cassoulet-pet reconstruct --run run1 --recon osem --iterations 4
```

## Saving a scan and re-reconstructing it

`simulate --save-scan` (or `scan --save-scan`) writes the raw measurement next to the image. `scan.npz` holds the
arrays `counts` (Poisson prompts per LOR and TOF bin), `background` (expected scatter + randoms) and `weights`
(attenuation × efficiency × count scale); `report.json` records every option and the grid.

`reconstruct --run <dir>` loads that file, rebuilds the identical LOR sample from the saved seed and reconstructs
with new settings. Compare reconstructions on the same counts without re-simulating:

```bash
cassoulet-pet simulate --phantom iec --scanner dmi_5r --save-scan --out run1
cassoulet-pet reconstruct --run run1 --recon osem --iterations 4
cassoulet-pet reconstruct --run run1 --recon bsrem --beta 40
```

Both `reconstruct` runs write into `run1` (`osem.nii.gz`, `bsrem.nii.gz`); use `--out` to write elsewhere.

## Files written

| Subcommand | Files in `--out` |
|---|---|
| `simulate` | `report.json`, `truth.nii.gz`, `<recon>.nii.gz`, `scan.npz` (with `--save-scan`) |
| `scan` | `report.json`, `activity.nii.gz`, `mu.nii.gz`, `labels.nii.gz` (with `--labels`), `<recon>.nii.gz`, `scan.npz` (with `--save-scan`) |
| `reconstruct` | `<recon>.nii.gz` in `--out` (default: the `--run` directory); reads `report.json` and `scan.npz` from `--run` |

The Python API for the same steps is in [Building and customising a study](customize.md); ready-made studies are
in [Tutorials](tutorials/index.md).
