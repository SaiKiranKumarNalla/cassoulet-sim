# Proof of concept: anatomical abdominal phantom

**Object.** A CT-derived abdominal phantom built from case `pat_016` of the ColonVessels 2026 ([10.5281/zenodo.17407158](https://doi.org/10.5281/zenodo.17407158); data descriptor: *A Dataset of Abdominal CT with Artery and Vein Segmentations for Colorectal Cancer Surgical Planning*, Scientific Data 2026, [10.1038/s41597-026-07303-2](https://doi.org/10.1038/s41597-026-07303-2)), CC BY 4.0, with TotalSegmentator
organ labels and refined musculature. Organ FDG activity was assigned per label, and 11 lesions (6–22 mm, liver,
lung, nodes; solid, necrotic, spiculated, matted and infiltrative) were inserted. A synthetic CT of the same phantom, simulated with the
CASSOULET CT module ([CT simulation](../ct_simulation.md)), gives the attenuation map. Multi-bed static PET on the DMI 5R model.

![Coronal plane through liver and kidneys (lesion run, radiological orientation): assigned truth and the three reconstructions on one grey scale.](../_static/evidence/abdominal/abdominal_coronal.png)

*Coronal plane through liver and kidneys (lesion run, radiological orientation): assigned truth and the three reconstructions on one grey scale.*

## The voxel phantom

![Segmented anatomy used as the phantom: organs, vessels, bones and muscle.](../_static/evidence/abdominal/anatomy.png)

*Segmented anatomy used as the phantom: organs, vessels, bones and muscle.*

![Native CT and the organ segmentation at four levels.](../_static/evidence/abdominal/ct_segmentation.png)

*Native CT and the organ segmentation at four levels.*

![Static PET: assigned activity, OSEM and BSREM reconstructions.](../_static/evidence/abdominal/static_pet.png)

*Static PET: assigned activity, OSEM and BSREM reconstructions.*

![Lesion-centred PET: truth, OSEM and BSREM for the synthetic lesions.](../_static/evidence/abdominal/lesion_pet.png)

*Lesion-centred PET: truth, OSEM and BSREM for the synthetic lesions.*

## Organ recovery (RCmean = reconstructed mean / assigned activity)

| Organ | OSEM + 5 mm filter | BSREM β 150 | BSREM β 250 |
|---|---|---|---|
| Liver | 0.996 (COV 13.9 %) | 0.996 (10.2 %) | 0.992 (8.2 %) |
| Spleen | 0.993 (14.6 %) | 1.001 (12.1 %) | 0.991 (10.1 %) |
| Heart | 1.005 (13.8 %) | 1.009 (11.5 %) | 1.004 (8.8 %) |
| Kidneys | 0.956 | 0.971 | 0.950 |
| Muscle | 0.996 | 0.999 | 0.997 |

## Lesion recovery (RCmean)

| Lesion | OSEM + 5 mm | BSREM β 150 | BSREM β 250 |
|---|---|---|---|
| Liver 20 mm | 0.76 | 0.77 | 0.72 |
| Liver 15 mm | 0.71 | 0.66 | 0.59 |
| Liver 10 mm | 0.52 | 0.46 | 0.36 |
| Liver 8 mm | 0.40 | 0.32 | 0.29 |
| Liver 6 mm | 0.26 | 0.19 | 0.17 |
| Lung 8 mm | 0.41 | 0.69 | 0.60 |
| Lung spiculated 12 mm | 0.59 | 0.83 | 0.78 |
| Node 10 mm | 0.52 | 0.61 | 0.50 |
| Liver necrotic 22 mm | 0.73 | 0.79 | 0.74 |
| Node matted 20 mm | 0.63 | 0.65 | 0.54 |
| Liver infiltrative cluster | 0.39 | 0.25 | 0.21 |

![Lesion RCmean from the table above, by reconstruction](../_static/evidence/abdominal/abdominal_lesions.png)

*Lesion RCmean from the table above, by reconstruction. The dashed line is full recovery.*

**What this shows.** The full chain (segmentation → activity and μ maps → count-conditioned acquisition →
reconstruction) runs on an anatomical object, and organ means are recovered within 5 % of the assigned activity.
Lesion recovery falls with size as partial-volume theory predicts.

**What it does not show.** There is no measured scan of this object, so these are internal consistency results, not
validation. The β values are on the unweighted-prior scale used in October 2026 and are not comparable with the
validation β of the phantom studies. Kidney COV (about 56 %) reflects the heterogeneous cortex/medulla assignment,
not noise alone.

## Result images

![Coronal maximum-intensity projection: assigned activity, OSEM and BSREM.](../_static/evidence/abdominal/coronal_mip.png)

*Coronal maximum-intensity projection: assigned activity, OSEM and BSREM.*

![Simulated PET fused on the simulated CT.](../_static/evidence/abdominal/pet_ct_fusion.png)

*Simulated PET fused on the simulated CT.*

![Whole-VOI organ metrics, OSEM vs BSREM β 250.](../_static/evidence/abdominal/organ_metrics.png)

*Whole-VOI organ metrics, OSEM vs BSREM β 250.*
