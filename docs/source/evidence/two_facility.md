# 36-cube phantom: two-facility validation

Nalla SKK, Maronnier Q, Palchan-Hazan T, Caselles O, Kennedy JA, *Retrospective benchmarking of a physics-based PET simulator against two-facility measurements of a porous 3D-printed phantom* (manuscript, 2026). Phantom designs: Nalla et al., Phys Eng Sci Med 2025, [10.1007/s13246-025-01687-y](https://doi.org/10.1007/s13246-025-01687-y). Phantom designs and measured data: Nalla et al., medRxiv [2025.05.30.25328639](https://doi.org/10.1101/2025.05.30.25328639).

**Design.** A 3D-printed phantom with four layers of nine 40 mm inserts: solid fractions 50, 60 and 70 %, pore
spacings 5, 7 and 10 mm and central targets of 0, 10, 15 and 20 mm (27 target-bearing designs, 9 controls). It was
imaged at IUCT Oncopole, Toulouse and Rambam Health Care Campus, Haifa, each on a GE Discovery MI 5-ring (5R,
25 cm, TOF) and an Omni Legend 32 (6R, 32 cm, non-TOF), five sequential frames per session: 20 measured volumes.
Simulations used count totals from the measured DICOM headers.

![From the true activity (a) and attenuation map (b), the simulator produces detected counts (c, one ring shown) and reconstructs them with the validated settings (d)](../_static/evidence/sim_chain.png)

*From the true activity (a) and attenuation map (b), the simulator produces detected counts (c, one ring shown) and reconstructs them with the validated settings (d). The measured scan of the same layer on the GE Discovery MI (e) is shown on the same grey scale.*

![Layer-centre planes of the four layers: truth, then simulation and both facilities for each scanner, on one water-normalised grey scale.](../_static/evidence/two_facility/cross_sections.png)

*Layer-centre planes of the four layers: truth, then simulation and both facilities for each scanner, on one water-normalised grey scale.*

## The phantom

![The 3D-printed 36-insert phantom in the virtual Discovery MI 5-ring.](../_static/evidence/two_facility/scanner_setup.png)

*The 3D-printed 36-insert phantom in the virtual Discovery MI 5-ring.*

![Insert design, four layers: porous cube and cylinder inserts with different fill fractions.](../_static/evidence/two_facility/phantom_design.png)

*Insert design, four layers: porous cube and cylinder inserts with different fill fractions.*

![Simulated PET of the cube and cylinder inserts, all four layers (frame 1, BSREM β 40, shared scale).](../_static/evidence/two_facility/cube_vs_cylinder_pet.png)

*Simulated PET of the cube and cylinder inserts, all four layers (frame 1, BSREM β 40, shared scale).*

## Agreement (central-plane VOIs, 27 designs per facility)

| | 5R (TOF) | 6R (non-TOF) |
|---|---|---|
| Mean absolute relative error, RCmean / RCmax / TBRmean / TBRmax | 3.9 / 4.1 / 6.7 / 8.3 % | 4.4 / 5.1 / 5.9 / 7.4 % |
| RCmean bias, Facility 1 / Facility 2 | −2.5 / −2.4 % | −2.9 / −2.2 % |
| RCmean 95 % limits of agreement | −12.0 to +7.0 % / −12.5 to +7.8 % | −13.7 to +7.9 % / −12.4 to +8.1 % |
| Spearman ρ, RCmean (95 % CI) | 0.98 (0.92–0.99) | 0.93 (0.83–0.97) |
| Equivalent by TOST at ±10 % | 188 / 288 | 189 / 288 |

At ±15 % and ±20 %, 473 (82 %) and 521 (90 %) of 576 comparisons were equivalent. The frame-to-frame variability
of the measurements themselves was 2.2–4.3 %.

![Simulated against measured value per insert (a, d), and Bland–Altman difference per scanner, pooled over both facilities (b, c, e, f)](../_static/evidence/two_facility/agreement.png)

*Simulated against measured value per insert (a, d), and Bland–Altman difference per scanner, pooled over both facilities (b, c, e, f). Filled: Facility 1; open: Facility 2. The table above gives the per-facility values.*

![Simulated/measured ratio with 90 % confidence interval for every insert, scanner and facility, sorted](../_static/evidence/two_facility/equivalence.png)

*Simulated/measured ratio with 90 % confidence interval for every insert, scanner and facility, sorted. Filled: equivalent at ±10 % by two one-sided tests (unadjusted); the grey band is ±10 %.*

![Porous-background texture: level, spatial COV, noise grain and structure index.](../_static/evidence/two_facility/texture.png)

*Porous-background texture: level, spatial COV, noise grain and structure index.*

![Per-design absolute error of the simulation against each facility, for the 25 cm (DMI) and 32 cm (Omni) scanners.](../_static/evidence/two_facility/per_design_error.png)

*Per-design absolute error of the simulation against each facility, for the 25 cm (DMI) and 32 cm (Omni) scanners.*

## Limitations

- Simulated recovery is slightly lower than measured, and simulated noise in uniform water is lower and
  finer-grained than in either measurement.
- Non-equivalence clusters in 10 mm targets with 7 or 10 mm pores.
- Five sequential frames are not independent preparations; the same simulated reference is used for all sessions.
- Endpoints are ratios and do not test absolute activity calibration.
