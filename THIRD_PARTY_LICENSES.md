# Third-party software

CASSOULET PET is released under the Apache License 2.0 (see `LICENSE`). It does not copy code from the
libraries below; it imports them at run time. Their licences apply to those libraries.

| Library | Used for | Licence | Required? |
|---|---|---|---|
| [NumPy](https://numpy.org) | arrays (CPU) | BSD-3-Clause | yes |
| [SciPy](https://scipy.org) | ndimage filters, special functions | BSD-3-Clause | yes |
| [nibabel](https://nipy.org/nibabel) | NIfTI input/output | MIT | yes |
| [parallelproj](https://github.com/gschramm/parallelproj) | Joseph forward/back projectors (CPU/CUDA) | MIT | yes (conda-forge) |
| [CuPy](https://cupy.dev) | GPU arrays, reference backend | MIT | `[gpu]` extra |
| [PyTorch](https://pytorch.org) | alternative array backend | BSD-3-Clause style | `[torch]` extra |
| [ASTRA Toolbox](https://astra-toolbox.com) | CT fan-beam projection | **GPL-3.0** | `[ct]` extra |
| [SpekPy](https://bitbucket.org/spekpy/spekpy_release) | X-ray tube spectra | see project (check before redistribution) | `[ct]` extra |
| [xraylib](https://github.com/tschoonj/xraylib) | attenuation coefficients | BSD-3-Clause | `[ct]` extra |

**Note on the CT extra.** ASTRA is GPL-3.0. CASSOULET only imports it, and only in `cassoulet_pet.ct`;
the PET simulator never loads it. If you redistribute a bundle (e.g. a container) that includes ASTRA,
the GPL terms apply to that bundle.
