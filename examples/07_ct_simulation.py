"""CT simulation from a label map (needs the [ct] extra: CuPy, ASTRA, SpekPy, xraylib).

python examples/07_ct_simulation.py --labels labels.nii.gz --cortex cortex.nii.gz --out out_ct
"""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from cassoulet_pet.ct import label_table_from_names, simulate_ct

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--labels", required=True, help="integer label map (NIfTI)")
ap.add_argument("--cortex", required=True, help="cortical bone mask (NIfTI)")
ap.add_argument("--names", required=True, help="JSON {label_value: tissue_name}")
ap.add_argument("--ma", type=float, default=200, help="constant tube current (mA)")
ap.add_argument("--out", default="out_ct")
args = ap.parse_args()
lab, ctx = nib.load(args.labels), nib.load(args.cortex)
z = lab.affine[2, 3] + lab.affine[2, 2] * np.arange(lab.shape[2])
acq = {
    "per_slice": [{"z": float(zz), "mA": args.ma} for zz in z]
}  # use the scan's mA modulation if known
table = label_table_from_names(json.loads(Path(args.names).read_text()))
sim, truth, report = simulate_ct(
    lab.get_fdata().astype("i2"),
    ctx.get_fdata() > 0,
    lab.affine,
    table,
    acq,
)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
nib.save(nib.Nifti1Image(sim.astype("f4"), lab.affine), out / "ct_simulated_hu.nii.gz")
nib.save(nib.Nifti1Image(truth.astype("f4"), lab.affine), out / "ct_truth_hu.nii.gz")
(out / "report.json").write_text(json.dumps(report, indent=2, default=float))
