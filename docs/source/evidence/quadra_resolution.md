# Siemens Biograph Vision Quadra: spatial resolution

**Question.** Does the provisional Quadra model, built only from published specifications, reproduce the
measured NEMA NU 2-2018 spatial resolution?

**Method.** A point source at the six NEMA positions (radial 1, 10, 20 cm; axial centre and 1/8 of the FOV),
simulated noise-free with the full acquisition model (positron range, non-collinearity, residual detector blur,
3 × 3 depth-of-interaction quadrature, TOF 228 ps), MRD 85, 2 × 10⁶ lines through the source. Reconstructed with
OSEM **without** a resolution model, 1 mm voxels; the iterate converges to the source convolved with the physical
blur (FWHM identical at 5, 10 and 20 iterations). FWHM from 1D profiles through the peak with linear interpolation
(NEMA). Script: `scripts/quadra_nema_resolution.py`. Run: Colab T4, about 2 min.

```{figure} ../_static/evidence/quadra/resolution.png
:width: 100%
```

| Position (axial, radial) | CASSOULET FWHM r / t / a (mm) | Measured, Prenosil 2022 | GATE digital twin, Pommranz 2025 |
|---|---|---|---|
| centre, 1 cm | 3.48 / 3.60 / 4.19 | 3.35 / 3.31 / 3.77 | 2.6 / 3.1 / 2.7 |
| centre, 10 cm | 4.03 / 3.60 / 4.21 | 4.38 / 3.53 / 3.90 | 4.3 / 3.1 / 3.7 |
| centre, 20 cm | 5.60 / 3.69 / 4.17 | 5.84 / 3.33 / 4.27 | 6.0 / 2.8 / 3.8 |
| 1/8 FOV, 1 cm | 3.47 / 3.62 / 4.22 | 3.19 / 3.58 / 3.78 | 2.6 / 3.1 / 3.4 |
| 1/8 FOV, 10 cm | 4.01 / 3.58 / 4.17 | 4.38 / 3.47 / 3.84 | 4.4 / 3.1 / 3.9 |
| 1/8 FOV, 20 cm | 5.65 / 3.71 / 4.16 | 5.82 / 3.12 / 4.21 | 6.1 / 2.9 / 3.9 |

**Result.** Mean absolute FWHM difference from measurement 0.26 mm (largest 0.59 mm, tangential at 20 cm);
FWTM 0.47 mm (largest 1.35 mm). The GATE digital twin differs from the same measurements by 0.37 mm on average.
No parameter was fitted to these values.

**Systematic trends.** Axial FWHM is 0.3–0.4 mm too wide near the centre; radial FWHM at 10–20 cm is 0.2–0.4 mm
too narrow (radial parallax slightly under-modelled); tangential is 0.1–0.6 mm too wide.

**Limits.** Different reconstructions: NEMA values used 3D TOF DIFT, ours OSEM without resolution model, the twin
the vendor reconstruction. The model uses the F-18 positron range in water; the measurement used a ²²Na source.
1 mm voxels here versus 1.65 mm in the measurement. Resolution only: sensitivity, count rates and scatter of the
Quadra model are not yet checked.
