# Scanner models

Status codes: **V** verified against a primary source; **D** derived from verified values; **C** consistent with a
source but not identical; **A** assumption.

## GE Discovery MI, 5 rings (`dmi_5r`)

| Parameter | Value | Status | Source |
|---|---|---|---|
| Crystals | 45 rows × 544, 3.95 × 5.3 × 25 mm | V | Hsu et al. J Nucl Med 2017; STIR |
| Axial FOV | 250 mm, 5 blocks of 47.84 mm, 2.8 mm gaps | C | public DMI header (Zenodo 18429509) |
| Face apothem / effective radius | 372.0 / 380.3 mm | C / D | PyTomography 380.56 mm; STIR 380.5 mm |
| Crystal μ at 511 keV | 0.087 mm⁻¹ | C | LYSO values; LBS composition not public |
| TOF | 29 bins × 169.26 ps, 385 ps FWHM | V / C | GE raw format (PyTomography `io/PET/ge.py`); Pan 2019: 381.7 ps |
| Energy window, resolution | 425–650 keV, 9.4 % | V / C | site DICOM headers; Hsu 2017 |
| Residual detector blur | 3.0 / 3.0 / 3.13 mm | D | fitted to NEMA NU 2 at 1 cm (Hsu 2017) |

## GE Omni Legend 32 (`omni_legend_32`)

| Parameter | Value | Status | Source |
|---|---|---|---|
| Crystals | 72 rows × 528, 4.1 × 4.1 × 30 mm BGO | V / D | Yamagishi et al. J Nucl Med 2023 |
| Axial FOV | 320 mm | V | Yamagishi 2023 |
| Face apothem | 362.7 mm | V | published face separation 725.4 mm |
| TOF | none; coincidence window 6.93 ns | V | |
| Energy window, resolution | 435–580 keV, 9.8 % | V / C | Yamagishi 2023; site DICOM |
| Residual blur | 3.35 / 3.53 / 3.22 mm (provisional) | D | published on-axis widths minus non-collinearity |
| Block and crystal gaps | 0 | A | not published |

## Validated reconstruction settings

| | DMI 5R | Omni Legend 32 |
|---|---|---|
| BSREM β (CASSOULET scale) | 40 | 17.5 |
| step0 | 0.8 | 0.4 |
| PSF FWHM (x, y, z) | 3.6125, 3.6125, 3.825 mm | 3.73, 3.89, 3.61 mm |
| Subsets, passes | 10, 5 + 35 | 10, 5 + 35 |

β is on the CASSOULET scale, $\beta_\text{eff} = \beta \times 1.5\times10^{-4} \times \overline{S}_\text{β mask}$. It is an
internal empirical scale and is not equivalent to any vendor β.

## Siemens Biograph Vision Quadra (`quadra`), provisional

Sources: Prenosil et al., J Nucl Med 2022;63:476 (NEMA NU 2-2018); Pommranz et al., EJNMMI Phys 2025;12:31
(digital twin). NEMA spatial resolution reproduced within 0.26 mm mean ([evidence](evidence/quadra_resolution.md)); compared with one measured volunteer image as input ([null test](evidence/quadra_null_test.md): organ means within a few percent; count level not yet matched).

| Parameter | Value | Status | Source |
|---|---|---|---|
| Crystals | LSO 3.2 × 3.2 × 20 mm; 5 × 5 per mini block | V | Prenosil Table 1 |
| Transaxial | 38 blocks per ring, 760 crystals per ring, 82 cm ring diameter | V | Prenosil Table 1; Pommranz |
| Axial | 4 segments × 80 crystal rows (320), one crystal width between segments, 106 cm AFOV | V | Pommranz; Prenosil |
| Axial pitch | 3.2875 mm (segment 263 mm) | D | Vision 600: 26.3 cm / 80 rows |
| Mini-block gap | 0.99 mm (fills the flat-module width) | A | not published |
| TOF | 228 ps FWHM | V | Prenosil (MRD 85, peak NECR) |
| TOF binning | 33 bins × 142.4 ps over the 4.7 ns window | A | vendor binning not published |
| Energy window, resolution | 435–585 keV, 9.8 % | V / C | Prenosil |
| Residual detector blur | 2.73 / 2.93 / 3.31 mm | D | NEMA 1 cm FWHM (3.27 / 3.44 / 3.77 mm) minus non-collinearity |
| Clinical acceptance | MRD 85 (`sample_lors(..., mode="2.5d", max_ring_difference=85)`) | V | Prenosil |
| Vendor reconstruction | PSF-TOF OSEM 4 × 5, 440 × 440 × 645 at 1.65 mm, 2 mm Gaussian | V | Prenosil (`cp.presets.vendor_osem("quadra")`) |
