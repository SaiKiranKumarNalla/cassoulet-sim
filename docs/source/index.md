# CASSOULET PET

CASSOULET PET (**C**ompositional **A**natomical **S**patial **S**ynthesizer for gr**OU**nd-truth **LE**sion
Expor**T**) generates PET data with a known ground truth: an activity map, a 511 keV attenuation map and a scanner
model go in; count-conditioned TOF sinogram data and BSREM/OSEM reconstructions come out. It was developed during a
PhD at IUCT Oncopole, Toulouse, and runs on GPU (CuPy or PyTorch) with a CPU fallback.

The scanner models (GE Discovery MI 5-ring, GE Omni Legend 32) are research models built from published
specifications, not vendor system matrices. Count totals are taken from measured acquisitions, so quantitation is
relative to the known activity.

## In plain terms

A PET scan shows where a radioactive tracer is in the body. To test a scanner setting, a reconstruction method or
an AI model, you need images where **the true answer is known**, and real patients never give you that.

CASSOULET makes such images. You describe an object (a phantom or a patient-like anatomy with lesions), it
simulates what a real GE scanner would record, reconstructs the image the way the clinic would, and measures how
far the result is from the truth. It is a **simulator with its own reconstruction and analysis**, not a scanner
reconstruction product and not a CAD tool.

It sits between fast image-based simulators and slow Monte Carlo ones: physics detailed enough to match measured
scans at two hospitals, fast enough (minutes on one GPU) to run hundreds of scenarios. A **study harness** can run whole studies hands-off: an AI agent designs, runs and reports a study, and the harness checks the result against hidden ground truth.

```{figure} _static/assets/where_cassoulet_sits.png
:width: 100%
```

| Evidence | Result |
|---|---|
| [NEMA micro-spheres vs measurement and DUETTO](evidence/r8_nema_duetto.md) | RC curves for 3.95–12.43 mm spheres at SBR 2:1–8:1 track the measured DMI scans and GE's DUETTO simulator; both simulators over-recover at SBR 8:1, CASSOULET most at 5 mm |
| [Two-facility porous phantom](evidence/two_facility.md) | 20 measured volumes, 2 sites, 2 scanners: RCmean bias −2.2 to −2.9 %, 377 / 576 design comparisons equivalent at ±10 % (TOST) |
| [Abdominal phantom, proof of concept](evidence/abdominal.md) | Organ RCmean 0.95–1.01 on a CT-derived anatomical phantom; recovery of 11 inserted lesions |
| [Reproduction](evidence/reproduction.md) | The released package reproduces an archived validation scan bit for bit (counts SHA-256 identical) |

```{toctree}
:maxdepth: 1
:caption: Getting started
installation
data_model
scanners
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
evidence/reproduction
```

```{toctree}
:maxdepth: 1
:caption: Study harness
harness
```

```{toctree}
:maxdepth: 1
:caption: Reference
api
credits
```
