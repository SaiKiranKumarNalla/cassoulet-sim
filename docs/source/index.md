# CASSOULET PET

CASSOULET PET (**C**ompositional **A**natomical **S**patial **S**ynthesizer for gr**OU**nd-truth **LE**sion
Expor**T**) generates PET data with a known ground truth: an activity map, a 511 keV attenuation map and a scanner
model go in; count-conditioned TOF sinogram data and BSREM/OSEM reconstructions come out. It was developed during a
PhD at IUCT Oncopole, Toulouse, and runs on GPU (CuPy or PyTorch) with a CPU fallback.

The scanner models (GE Discovery MI 5-ring, GE Omni Legend 32) are research models built from published
specifications, not vendor system matrices. Count totals are taken from measured acquisitions, so quantitation is
relative to the known activity.

| Evidence | Result |
|---|---|
| 1. [NEMA micro-sphere phantom vs measurement and DUETTO](evidence/r8_nema_duetto.md) | RC curves for 3.95–12.43 mm spheres at SBR 2:1–8:1 track the measured DMI scans and GE's DUETTO simulator; both simulators over-recover at SBR 8:1, CASSOULET most at 5 mm |
| 2. [36-cube phantom, two facilities](evidence/two_facility.md) | 20 measured volumes, 2 sites, 2 scanners: RCmean bias −2.2 to −2.9 %, 377 / 576 design comparisons equivalent at ±10 % (TOST) |
| [Abdominal phantom, proof of concept](evidence/abdominal.md) | Organ RCmean 0.95–1.01 on a CT-derived anatomical phantom; recovery of 11 inserted lesions |
| [Reproduction](evidence/reproduction.md) | The released package reproduces an archived validation scan bit for bit (counts SHA-256 identical) |

```{toctree}
:maxdepth: 1
:caption: Getting started
installation
cli
customize
data_model
scanners
ct_simulation
```

```{toctree}
:maxdepth: 1
:caption: Tutorials
tutorials/index
```

```{toctree}
:maxdepth: 1
:caption: Evidence
evidence/r8_nema_duetto
evidence/two_facility
evidence/abdominal
evidence/quadra_resolution
evidence/quadra_null_test
evidence/reproduction
```

```{toctree}
:maxdepth: 1
:caption: CASSOULET study harness with sandbox
harness
```

```{toctree}
:maxdepth: 1
:caption: Reference
api
credits
```
