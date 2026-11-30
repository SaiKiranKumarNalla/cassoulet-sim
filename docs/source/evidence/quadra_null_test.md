# Siemens Biograph Vision Quadra: clinical image as input (null test)

**Question.** When a measured clinical PET image is used as the truth, how much does the simulation change it,
and does switching off the resolution model avoid double blurring?

**Data.** One healthy volunteer (QUADRA_HC_003, test scan) from the Vienna total-body [¹⁸F]FDG test/retest
dataset (Zenodo 16686025, CC BY 4.0): SUV image 440 × 440 × 531 at 1.65 × 1.65 × 2 mm, CT, MOOSE organ labels.
89 kg, 103.2 MBq, uptake 53.9 min (dataset demographics).

**Method.** CT → 511 keV attenuation; SUV → Bq/mL; 10 × 10⁶ lines of response, MRD 85; reconstruction on the
input grid, OSEM 4 iterations × 5 subsets (vendor protocol).

| Variant | Forward model | Reconstruction |
|---|---|---|
| full | all physics (positron range, non-collinearity, detector blur, DOI, scatter, randoms) | TOF OSEM with resolution model, 2 mm Gaussian |
| B | resolution effects off; scatter, randoms, attenuation, noise on | TOF OSEM, no resolution model, no filter |

Run: one A100, 6 min (full) and 5 min (B). Scripts: `scripts/quadra_null_test.py`, `scripts/quadra_null_edges.py`.

**Results.**

| | full | B |
|---|---|---|
| Total activity in body, sim / input | 0.991 | 0.985 |
| Brain, liver, bladder SUVmean ratio | 0.999, 0.996, 0.997 | liver 1.000 (others not computed in this run, see limits) |
| All 19 labelled structures, SUVmean ratio | 0.94–1.04, one small structure 1.15 | |
| Brain-surface edge FWHM (input 7.2 mm) | 8.6 mm | 6.6 mm |
| Extra blur over the input | **4.7 mm FWHM** | **none** |
| Liver noise, COV (input 0.142) | 0.113 | 0.223 |

**Reading.** Organ means are preserved within a few percent in both variants. With full physics the image is
blurred a second time: the brain edge widens by an extra 4.7 mm FWHM, about the scanner's own resolution, which is
the double blur. Switching the resolution effects off (B) adds no measurable blur, so an image used as the
background should be simulated as in B; inserted lesions, which are not already blurred, need full physics. The
liver noise differs from the measured image in both directions, so the count level (from an assumed 10 min scan
time, 30 % patient attenuation, 35 % scatter, 10 % randoms) is not yet matched to the real scan.

**Limits.** One volunteer. Edge width is measured at the brain surface only and calibrated on synthetic spheres
(within 0.4 mm for 4–9 mm FWHM). Count level assumed. In this run variant B left 1.8 % of voxels undefined (0/0, mainly outside the body), which blocked its organ table; fixed in the script since.
