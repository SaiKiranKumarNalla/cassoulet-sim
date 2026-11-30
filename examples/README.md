# Examples

Each script is short and runs on its own. Use `--device torch`, `cuda` (CuPy) or `cpu`.
A CUDA GPU is recommended; on a CPU add `--fast` (smaller grid and fewer LORs) to try them out.
Outputs are NIfTI images (`.nii.gz`) and a `results.json` in `--out`.

| # | Script | What it shows | Input |
|---|---|---|---|
| 00 | [`00_quickstart.py`](00_quickstart.py) | NEMA-like phantom on the DMI: simulate, reconstruct, sphere recovery | synthetic |
| 01 | [`01_nema_r8_replication.py`](01_nema_r8_replication.py) | NEMA micro-spheres, SBR 8:1: counts identical to archive, RC vs the measured scan | archived inputs (`--data`) |
| 02 | [`02_two_facility_replication.py`](02_two_facility_replication.py) | 36-insert porous phantom, DMI frame F1: bit-identical reproduction | archived inputs (`--data`) |
| 03 | [`03_abdominal_phantom.py`](03_abdominal_phantom.py) | CT-derived abdomen with six lesions: recovery against truth | archived inputs (`--data`) |
| 04 | [`04_lesion_insertion.py`](04_lesion_insertion.py) | analytic, cold-core and mask-based lesions | synthetic |
| 05 | [`05_analytic_phantom_recon.py`](05_analytic_phantom_recon.py) | OSEM vs BSREM on an IEC-like phantom | synthetic |
| 06 | [`06_acquisition_modes.py`](06_acquisition_modes.py) | 2D, 2.5D and 3D acquisition | synthetic |
| 07 | [`07_acquisition_time.py`](07_acquisition_time.py) | frame duration 30 s to 10 min: noise ∝ 1/√t | synthetic |
| 08 | [`08_noise_realisations.py`](08_noise_realisations.py) | repeated Poisson realisations, β sweep | synthetic |
| 09 | [`09_ct_simulation.py`](09_ct_simulation.py) | CT simulation for the attenuation map (`[ct]` extra) | synthetic |
| 10 | [`10_matrix_size.py`](10_matrix_size.py) | reconstruct at 128, 256, 384 | synthetic |
| 11 | [`11_insert_into_nifti.py`](11_insert_into_nifti.py) | insert a lesion into your own NIfTI image | synthetic |

## Example input data

Examples 01–03 read archived phantom inputs (activity, attenuation, sampled LOR list, count budget) from a local
folder given with `--data`. These inputs will be published as a Hugging Face dataset; until then they are
available on request. Only aggregated measured statistics are in this repository (`examples/data/`); no measured
scans are distributed.
