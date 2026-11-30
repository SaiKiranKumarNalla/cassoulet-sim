# Validation against phantom measurements

The PET image-formation model in this package was benchmarked retrospectively against measured images of a
3D-printed porous phantom acquired at two facilities on two scanner configurations. Full details are in the
manuscript (in preparation, see [Citing](README.md#citing)); this page summarises the results.

**Scope.** These results apply to the phantom, count levels and reconstruction settings of that study. They
are not a calibration of either vendor reconstruction, and the reconstruction parameters used to match the
clinical images are not part of this release.

## Study design

| | |
|---|---|
| Phantom | Porous 3D-printed phantom: 4 layers × 9 inserts (40 mm). Solid fractions 50/60/70 %, pore spacings 5/7/10 mm, central spherical targets of 0, 10, 15 and 20 mm → 27 target-bearing designs + 9 controls |
| Scanners | **5R**: GE Discovery MI, 25 cm axial FOV, TOF (`dmi_5r`). **6R**: GE Omni Legend, 32 cm axial FOV, non-TOF (`omni_legend_32`) |
| Sites | Facility 1 (IUCT Oncopole, Toulouse) and Facility 2 (Rambam Health Care Campus, Haifa); 5 sequential frames per scanner per site (20 measured volumes) |
| Simulation | The phantom voxelised from its design file; count budgets (prompts, delays, scatter fraction) taken from the measured acquisitions |
| Endpoints | RCmean, RCmax, TBRmean, TBRmax per target (central plane; 3D VOIs as a sensitivity analysis), background-to-water ratio, porous-background texture |
| Statistics | Bland–Altman (bias, 95 % limits of agreement), Spearman correlation over design means, TOST equivalence at ±10 % (also ±15 %, ±20 %) |

## Results by scanner

| | 5R (DMI, TOF) | 6R (Omni Legend 32, non-TOF) |
|---|---|---|
| Mean absolute relative error, target endpoints | 3.9–8.3 % | 4.4–7.4 % |
| RCmean bias (Bland–Altman), Toulouse / Haifa | −2.5 % / −2.4 % | −2.9 % / −2.2 % |
| RCmean 95 % limits of agreement, Toulouse | −12.0 % to +7.0 % | −13.7 % to +7.9 % |
| RCmean 95 % limits of agreement, Haifa | −12.5 % to +7.8 % | −12.4 % to +8.1 % |
| Spearman ρ, RCmean over design means (95 % CI) | 0.98 (0.92–0.99) | 0.93 (0.83–0.97) |
| Spearman ρ, TBRmean (95 % CI) | 0.90 (0.73–0.97) | 0.89 (0.71–0.96) |
| TOST equivalent at ±10 % (design × site × frame) | 188 / 288 | 189 / 288 |
| TOST equivalent at ±20 % | 260 / 288 | 261 / 288 |

Both scanners combined: 377 of 576 comparisons equivalent at ±10 % and 521 at ±20 %. For comparison, the
frame-to-frame variability of the measurements themselves was 2.2–4.3 % (as reported in the manuscript).

**Texture.** Insert texture agreed in level, spatial coefficient of variation and noise grain. Noise in
uniform water was lower and finer-grained in simulation than in either measurement, so background noise is
underestimated.

**Summary.** The simulator reproduced relative target recovery and porous-background texture within ranges
that support retrospective benchmarking. It slightly underestimates recovery (about −2 to −3 %) and
underestimates the background noise level.

## Software reproducibility check

`scripts/reproduce_reference_scan.py` re-runs one archived validation scan (5R, frame F1) with this package,
using only the archived inputs and settings, and compares:

* the SHA-256 of the simulated Poisson counts with the archived run, and
* the reconstructed image and the VOI means with the archived reconstruction.

The result of the last run is recorded in [docs/reproduction.md](docs/reproduction.md).

## CT simulator

The CT module (`cassoulet_pet.ct`) has **not** been validated against measured phantom CT images. Its checks
so far are internal: water-region mean HU and noise in simulated water phantoms (mean ≈ 0.4 HU, spatial SD ≈
3.2 HU at 2.5 mm slices; the 1.25 / 2.5 mm noise ratio of 1.39 is close to the expected √2), and visual
comparison with patient CT. Treat CT outputs as realistic attenuation and anatomy inputs, not as
quantitatively validated CT images.
