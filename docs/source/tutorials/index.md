# Tutorials

Each tutorial follows the same order: object → scanner and system → simulated acquisition → reconstruction →
analysis against the truth, with the numbers printed. Scripts are in `examples/`; run any of them with
`python examples/<name>.py --device auto --out out/<name>`.

| # | Script | What it shows | Input |
|---|---|---|---|
| 00 | [`00_quickstart.py`](../../../examples/00_quickstart.py) | NEMA-like phantom on the DMI: simulate, reconstruct, sphere recovery | synthetic |
| 01 | [`01_nema_r8_replication.py`](../../../examples/01_nema_r8_replication.py) | NEMA micro-spheres, SBR 8:1: counts identical to archive, RC vs the measured scan | archived inputs (`--data`) |
| 02 | [`02_two_facility_replication.py`](../../../examples/02_two_facility_replication.py) | 36-insert porous phantom, DMI frame F1: bit-identical reproduction | archived inputs (`--data`) |
| 03 | [`03_abdominal_phantom.py`](../../../examples/03_abdominal_phantom.py) | CT-derived abdomen with six lesions: recovery against truth | archived inputs (`--data`) |
| 04 | [`04_lesion_insertion.py`](../../../examples/04_lesion_insertion.py) | analytic, cold-core and mask-based lesions | synthetic |
| 05 | [`05_analytic_phantom_recon.py`](../../../examples/05_analytic_phantom_recon.py) | OSEM vs BSREM on an IEC-like phantom | synthetic |
| 06 | [`06_acquisition_modes.py`](../../../examples/06_acquisition_modes.py) | 2D, 2.5D and 3D acquisition | synthetic |
| 07 | [`07_acquisition_time.py`](../../../examples/07_acquisition_time.py) | frame duration 30 s to 10 min: noise ∝ 1/√t | synthetic |
| 08 | [`08_noise_realisations.py`](../../../examples/08_noise_realisations.py) | repeated Poisson realisations, β sweep | synthetic |
| 09 | [`09_ct_simulation.py`](../../../examples/09_ct_simulation.py) | CT simulation for the attenuation map (`[ct]` extra) | synthetic |
| 10 | [`10_matrix_size.py`](../../../examples/10_matrix_size.py) | reconstruct at 128, 256, 384 | synthetic |
| 11 | [`11_insert_into_nifti.py`](../../../examples/11_insert_into_nifti.py) | insert a lesion into your own NIfTI image | synthetic |
| 12 | [`12_quickstart_2d_cpu.py`](../../../examples/12_quickstart_2d_cpu.py) | CPU starting point (no GPU, e.g. GitHub Codespaces): 2D quickstart in minutes | synthetic |
