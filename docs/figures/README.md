# Documentation figures

One script per figure, sharing `style.py` (one font, white background, Discovery MI blue, Omni Legend red,
clinical grey scale with white = 0). Each script takes its input data paths as arguments; the study data are
not part of this repository (volunteer and phantom measurements, manuscript tables). The rendered PNGs live in
`docs/source/_static/`.

| Script | Figure | Input |
|---|---|---|
| `fig_sim_chain.py` | `evidence/sim_chain.png` | manuscript cross-sections, template inputs, single-ring sinogram components |
| `fig_cross_sections.py` | `evidence/two_facility/cross_sections.png` | manuscript cross-sections |
| `fig_two_facility.py` | `evidence/two_facility/agreement.png`, `equivalence.png` | `tost_2d.csv` |
| `fig_texture.py` | `evidence/two_facility/texture.png` | `bland_altman_texture.csv` |
| `fig_nema_duetto.py` | `evidence/r8/recovery.png` | Q.Clear/DUETTO workbook, 12-frame study summaries |
| `fig_quadra_resolution.py` | `evidence/quadra/resolution.png` | `evidence/quadra/resolution.json` (in repo) |
| `fig_reproduction.py` | `evidence/reproduction/reproduced.png` | template inputs, archived reconstruction |
| `fig_abdominal.py` | `evidence/abdominal/abdominal_coronal.png`, `abdominal_lesions.png` | stitched lesion-run volumes |

The harness diagram (`assets/harness_flow.svg`) is hand-written SVG.
