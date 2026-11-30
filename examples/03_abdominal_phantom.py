"""Abdominal phantom (proof of concept): one bed of a CT-derived anatomical phantom with six inserted lesions.

Phantom: ColonVessels pat_016 (CC BY 4.0), TotalSegmentator organs, FDG activity per organ, lesions 6-20 mm in
liver and lung. DMI 5R, 120 s bed, count budget from a clinical abdominal acquisition. There is no measured scan of
this object: recovery is against the assigned truth, which shows the chain works, not that it is validated.

    python examples/03_abdominal_phantom.py --data ~/cassoulet-data/abdominal_pat016_bed3 --out out/03
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import cassoulet_pet as cp

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--device", default="auto")
ap.add_argument("--out", default="out/03_abdominal")
a = ap.parse_args()
data, out = Path(a.data).expanduser(), Path(a.out)
out.mkdir(parents=True, exist_ok=True)
t0 = time.time()

case = json.loads((data / "manifest.json").read_text())
with np.load(data / "inputs.npz") as d:
    truth, mu, origin, voxel, lab = d["truth"], d["mu"], d["origin_mm"], d["voxel_mm"].tolist(), d["lesion_labels"]

scanner = "dmi_5r"
grid = cp.ImageGrid(truth.shape, voxel, origin)
system = cp.SystemMatrix(scanner, grid, lor_codes=np.load(data / "lor_codes.npy"), device=a.device)
budget = cp.CountBudget(case["prompts"], case["delays"], case["scatter_fraction"])
scan = system.simulate(cp.Object(truth, mu), budget, seed=case["noise_seed"])
recon = cp.BSREM(system, prior=cp.RDP(cp.presets.beta(scanner)), beta_mask=truth > 0.1, **cp.presets.recon(scanner))
x, info = recon(scan, passes=35, warmup_passes=5)
bq = case["bg_activity_bqml"]
img = x * bq
cp.save_nifti(out / "abdominal_bed3_bsrem_beta40_Bq_mL.nii.gz", img, origin, voxel)
cp.save_nifti(out / "abdominal_bed3_truth_Bq_mL.nii.gz", truth.astype(np.float32) * bq, origin, voxel)

rows = []
for les in case["lesions"]:
    m = lab == les["label"]
    true = float(truth[m].mean() * bq)
    rows.append(dict(name=les["name"], diameter_mm=les["diameter_mm"], voxels=int(m.sum()), true_bqml=true,
                     RCmean=float(img[m].mean() / true), RCmax=float(img[m].max() / true)))
liver = (np.abs(truth * bq - 2500) < 1) & (lab == 0)
res = dict(lesions=rows, liver_RCmean=float(img[liver].mean() / 2500), liver_COV_pct=float(100 * img[liver].std() / img[liver].mean()),
           realised_prompts=scan.qc["realized_prompts"], expected_prompts=case["prompts"],
           counts_sha256=scan.qc["counts_sha256"], beta_eff=info["beta_effective"], seconds=round(time.time() - t0, 1), device=system.backend.name)
(out / "result.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

k = int(np.argmax([(lab == r["label"]).sum() for r in case["lesions"]]))
z = int(np.round(np.argwhere(lab == case["lesions"][k]["label"])[:, 2].mean()))
vmax = 1.2 * max(r["true_bqml"] for r in rows) / 1000
fig, ax = plt.subplots(1, 3, figsize=(11, 3.8))
for a_, im, t in ((ax[0], truth[:, :, z] * bq, "assigned truth"), (ax[1], img[:, :, z], "BSREM β 40")):
    a_.imshow(im.T / 1000, cmap="gray_r", vmin=0, vmax=vmax); a_.set_title(t); a_.axis("off")
d = [r["diameter_mm"] for r in rows]
ax[2].plot(d, [r["RCmean"] for r in rows], "o", label="RCmean")
ax[2].plot(d, [r["RCmax"] for r in rows], "s", mfc="none", label="RCmax")
for r in rows:
    ax[2].annotate(r["name"].split("_")[1], (r["diameter_mm"], r["RCmean"]), fontsize=7, xytext=(3, -8), textcoords="offset points")
ax[2].axhline(1, color="0.6", lw=0.8); ax[2].set_xlabel("lesion diameter (mm)"); ax[2].set_ylabel("recovery vs truth"); ax[2].legend(frameon=False)
fig.suptitle(f"Abdominal phantom pat_016, bed 3, axial plane z = {z} (kBq/mL)")
fig.tight_layout(); fig.savefig(out / "abdominal_lesions.png", dpi=150)
