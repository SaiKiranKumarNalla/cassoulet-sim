# CT simulation

CASSOULET includes a CT simulator (`cassoulet_pet.ct`) that turns a labelled phantom into a synthetic CT. The
synthetic CT gives the 511 keV attenuation map for the PET simulation and a CT image for PET/CT fusion. It was used
for the [abdominal phantom](evidence/abdominal.md), built from the ColonVessels 2026 dataset
([10.5281/zenodo.17407158](https://doi.org/10.5281/zenodo.17407158),
[10.1038/s41597-026-07303-2](https://doi.org/10.1038/s41597-026-07303-2)).

**Model** (GE Discovery MI-like CT, GPU):

| | |
|---|---|
| Geometry | Fan beam, slice by slice: source-isocentre 541 mm, source-detector 949 mm, 888 channels over a 500 mm FOV, 984 views per rotation (assumed layout) |
| Spectrum | SpekPy 120 kVp, 12° anode, Al filtration matched to a target half-value layer; body bowtie (assumed shape) |
| Materials | Prescribed HU per label, or material mode: each label names a reference tissue and CT numbers follow from composition, density and spectrum |
| Physics | Polychromatic Beer–Lambert per energy bin, energy-integrating detector, quantum noise from the per-slice tube current, electronic noise, channel blur, optional tissue texture |
| Lesions | Optional spherical lesions inserted in the projections, with energy-resolved contrast |
| Reconstruction | Water beam-hardening correction, FBP (ASTRA), optional iterative (ASiR-like) blend; HU = 1000 (μ/μ_water − 1) |

**Not modelled:** scatter and the vendor reconstruction kernel.

**Install and run** (needs a CUDA GPU):

```bash
pip install -e ".[ct]"                 # CuPy, SpekPy, xraylib
conda install -c conda-forge astra-toolbox
python examples/09_ct_simulation.py --labels labels.nii.gz --cortex cortex.nii.gz --names names.json --out out_ct
```

`--names` maps each label value to a tissue name; `--ma` sets a constant tube current (default 200 mA).
