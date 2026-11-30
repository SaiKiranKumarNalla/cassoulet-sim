# Tutorials

Each tutorial follows the same order: object → scanner and system → simulated acquisition → reconstruction →
analysis against the truth, with the numbers printed. Scripts are in `examples/`; run any of them with
`python examples/<name>.py --device auto --out out/<name>`.

| # | Tutorial | What it shows |
|---|---|---|
| 01 | `01_reproduce_reference_scan.py` | bit-identical reproduction of an archived DMI validation scan |
| 02 | `02_lesion_insertion.py` | prepare a lesion from a mask, insert it, simulate, recover RC |
| 03 | `03_analytic_phantom_recon.py` | IEC-like phantom, OSEM vs BSREM, CRC and background variability |
| 04 | `04_acquisition_modes.py` | 3D, 2.5D and 2D ring-difference sampling |
| 05 | `05_acquisition_time.py` | noise against frame duration, COV ∝ 1/√t |
| 06 | `06_noise_realisations.py` | ensemble noise across Poisson realisations and β |
| 07 | `07_ct_simulation.py` | CT simulation for the attenuation map |
| 08 | `08_matrix_size.py` | reconstruction grid 128, 256, 384 (OMNI) |
| 09 | `09_insert_into_nifti.py` | insert into an existing NIfTI and export |
