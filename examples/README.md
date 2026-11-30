# Examples

Each script is short and runs on its own. Use `--device torch`, `cuda` (CuPy) or `cpu`.
A CUDA GPU is recommended; on a CPU add `--fast` (smaller grid and fewer LORs) to try them out.
Outputs are NIfTI images (`.nii.gz`) and a `results.json` in `--out`.

| Script | What it shows |
|---|---|
| `01_reproduce_reference_scan.py` | Exact reproduction of an archived validation scan (needs the reference data) |
| `02_lesion_insertion.py` | Analytic, cold-core, cube-diluted and mask-based (textured / necrotic) lesions |
| `03_analytic_phantom_recon.py` | IEC-like phantom, OSEM vs BSREM, sphere recovery |
| `04_acquisition_modes.py` | 2D vs 2.5D vs 3D acquisition: counts, noise and recovery |
| `05_acquisition_time.py` | Frame duration (30 s to 10 min): noise falls as 1/sqrt(t) |
| `06_noise_realisations.py` | Several Poisson realisations: ensemble noise, bias, BSREM beta sweep |
| `07_ct_simulation.py` | CT simulation from a label map (optional `[ct]` extra) |
| `08_matrix_size.py` | Simulate on a fine grid, reconstruct at 128 / 256 / 384: recovery, noise, time |
| `09_insert_into_nifti.py` | Insert an analytic or mask-based lesion into your own NIfTI activity map (+ CT) |

## Example input data

Examples 01–03 read archived phantom inputs (activity, attenuation, sampled LOR list, count budget) from a local
folder given with `--data`. These inputs will be published as a Hugging Face dataset; until then they are
available on request. Only aggregated measured statistics are in this repository (`examples/data/`); no measured
scans are distributed.
