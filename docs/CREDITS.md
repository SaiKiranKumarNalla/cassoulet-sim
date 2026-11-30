# Methods, citations and what is original

## Published methods this package implements

These algorithms are not ours. The package contains our own implementations of them.

| Component | Reference |
|---|---|
| Joseph ray-driven projector (via parallelproj) | Joseph, IEEE TMI 1(3):192, 1982; Schramm & Thielemans, Front. Nucl. Med. 3:1324562, 2024 |
| OSEM | Hudson & Larkin, IEEE TMI 13(4):601, 1994 |
| BSREM (block sequential regularised EM) | De Pierro & Yamagishi, IEEE TMI 20(4):280, 2001; Ahn & Fessler, IEEE TMI 22(5):613, 2003 |
| Relative difference prior | Nuyts et al., IEEE TNS 49(1):56, 2002 |
| Single-scatter simulation (and its TOF extension) | Watson, IEEE TNS 47(4):1587, 2000; Watson, IEEE NSS-MIC 2007 |
| Positron range model (F-18) | Levin & Hoffman, Phys. Med. Biol. 44:781, 1999 |
| Photon non-collinearity | Shibuya et al., Phys. Med. Biol. 52:5249, 2007 |
| Klein–Nishina cross-section | Klein & Nishina, Z. Phys. 52:853, 1929 |
| CT: fan-beam projection, spectra, attenuation | van Aarle et al., Opt. Express 24(22):25129, 2016 (ASTRA); Poludniowski et al., Med. Phys. 48:3630, 2021 (SpekPy); Schoonjans et al., Spectrochim. Acta B 66:776, 2011 (xraylib) |

## What is original to CASSOULET

- **The simulation design.** A sampled-LOR PET simulator that chains depth-of-interaction (3×3 sub-LORs),
  positron range, non-collinearity, TOF, TOF single scatter, singles-based randoms, count budgets matched
  to clinical prompts/delays/scatter fractions, and Poisson noise. It runs on GPU with NumPy, CuPy or PyTorch.
- **The scanner models.** The GE Discovery MI 5-ring and Omni Legend 32 parameter sets (`scanners/*.json`):
  geometry, detector response, DOI, timing and normalisation. These were derived and tuned by the authors
  against phantom measurements. They are not vendor data.
- **Our reconstruction implementation.** The BSREM update with an x/S preconditioner, the step schedule and
  OSEM warm-up, and the 26-neighbour RDP with a sensitivity-normalised axial pair weight q. The BSREM and
  RDP algorithms themselves are published (see above). No vendor (Q.Clear) parameter mapping is included.
- **The lesion tools.** These were ported from the authors' MATLAB "Simulator with CT":
  - sub-voxel partial-volume insertion;
  - mask-based homogeneous, necrotic, crescent and textured lesions;
  - analytic spheres, cores and crescents in diluted cubes.
- **The CT simulator.** A label-map to HU pipeline with material- and texture-aware tissue models,
  tube-current modulation and FBP/PWLS reconstruction.
- **The validation.** Phantom comparisons on both scanners (`VALIDATION.md`) and the exact reproduction
  test (`docs/reproduction.md`).

If you use CASSOULET, please cite the preprints listed in `README.md` and the methods above.
