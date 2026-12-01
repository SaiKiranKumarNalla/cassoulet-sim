# NEMA micro-spheres: measurement, DUETTO and CASSOULET

Phantom and measured data: [10.1186/s40658-022-00496-6](https://doi.org/10.1186/s40658-022-00496-6).

**Question.** Does CASSOULET reproduce the sphere recovery of measured DMI 5-ring scans of a NEMA IEC body phantom
with a micro-sphere insert, and how does it compare with GE's DUETTO simulator on the same acquisitions?

![NEMA IEC body phantom, small spheres](../_static/evidence/r8/spheres_truth_exp_sim.png)

*NEMA IEC body phantom, small spheres. Rows: sphere-to-background contrast 8:1 to 2:1; columns: assigned truth, measured Discovery MI scan, CASSOULET simulation.*

**Object.** NEMA IEC body phantom, six spheres of 3.95, 4.95, 6.23, 7.86, 9.89 and 12.43 mm (1.2 mm glass walls),
sphere-to-background ratios (SBR) 2:1, 4:1, 6:1 and 8:1, background about 5 kBq/mL. Three frames per acquisition.

**Simulation.** DMI 5R model (positron range, non-collinearity, DOI, TOF 385 ps, TOF-SSS scatter, singles randoms),
count budget from each measured DICOM header, 3 × 10⁶ sampled LORs, BSREM with the relative-difference prior.
Measured images: GE Q.Clear. DUETTO values are the published simulation results of the same study.

![RCmean (top) and RCmax (bottom) against sphere diameter for the four contrasts](../_static/evidence/r8/recovery.png)

*RCmean (top) and RCmax (bottom) against sphere diameter for the four contrasts. Black: measured scans, with a ±10 % band (grey); blue: CASSOULET; grey squares: DUETTO. Error bars: SD over the three frames.*

**Result** (read from the figure; values approximate).
- At SBR 6:1, 4:1 and 2:1, CASSOULET RCmean lies inside or at the edge of the ±10 % band for 6–13 mm spheres,
  as does DUETTO.
- At SBR 8:1, both simulators recover more than the measurement for 6–13 mm spheres (CASSOULET about +8 to
  +17 %; DUETTO slightly less). The two simulators agree with each other more closely than either agrees with the
  measurement.
- The largest single deviation is the 4.95 mm sphere: CASSOULET RCmean about 0.42–0.52 against 0.34–0.41 measured
  at SBR 8:1, 4:1 and 2:1. DUETTO is closer there.
- RCmax agrees within the frame-to-frame spread for 6–13 mm spheres, except 4.95 mm.


**Limits.** Three frames per acquisition; the sub-6 mm spheres are dominated by partial-volume loss and voxel
sampling, where a single-voxel offset of the VOI changes RC by more than the band. These are relative endpoints
(ratio to background or to the known fill), so they do not test absolute calibration.

*Source: `cassoulet_sim/sessions/test_quentin/Study_12frames_v2_2026-10-15/analysis/`.*

## Noise

![Background coefficient of variation, measured vs CASSOULET (mean ± SD over frames F1–F3), per contrast.](../_static/evidence/r8/background_noise.png)

*Background coefficient of variation, measured vs CASSOULET (mean ± SD over frames F1–F3), per contrast.*

![Noise power spectra in three orthogonal planes from background regions, measured vs CASSOULET.](../_static/evidence/r8/nps_planes.png)

*Noise power spectra in three orthogonal planes from background regions, measured vs CASSOULET.*
