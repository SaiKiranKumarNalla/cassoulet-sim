"""NEMA IEC micro-sphere phantom, SBR 8:1, DMI 5R frame F1: simulate one frame and compare with measurement.

Inputs (from the data archive, not in git): inputs.npz (normalised activity, 511 keV mu, sphere masks),
lor_codes.npy (3e6 sampled crystal pairs), manifest.json (count budget from the measured DICOM header, seed,
archived counts SHA-256). Measured statistics (no images): examples/data/nema_r8_f1_measured.csv.

Checks: (1) simulated counts are bit-identical to the archived simulation (CuPy backend);
(2) RCmean/RCmax per sphere at the validated DMI settings (beta 40 CASSOULET scale) against the measured frame.
The archived study reconstructed with an earlier prior, so images are compared with measurement, not the archive.

    python examples/01_nema_r8_replication.py --data ~/cassoulet-data/nema_r8_f1 --out out/01
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

import cassoulet_pet as cp

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--device", default="auto")
ap.add_argument("--out", default="out/01_nema_r8")
a = ap.parse_args()
data, out = Path(a.data).expanduser(), Path(a.out)
out.mkdir(parents=True, exist_ok=True)
t0 = time.time()

case = json.loads((data / "manifest.json").read_text())
with np.load(data / "inputs.npz") as d:
    truth, mu, origin, voxel = d["truth"], d["mu"], d["origin_mm"], d["voxel_mm"].tolist()
    spheres = d["sphere_masks"].astype(bool)

scanner = "dmi_5r"
grid = cp.ImageGrid(truth.shape, voxel, origin)
system = cp.SystemMatrix(scanner, grid, lor_codes=np.load(data / "lor_codes.npy"), device=a.device)
budget = cp.CountBudget(case["prompts"], case["delays"], case["scatter_fraction"])
scan = system.simulate(cp.Object(truth, mu), budget, seed=case["noise_seed"])
sha = scan.qc["counts_sha256"]  # same hash the archive recorded

recon = cp.BSREM(system, prior=cp.RDP(cp.presets.beta(scanner)), beta_mask=truth > 0.1, **cp.presets.recon(scanner))
x, info = recon(scan, passes=35, warmup_passes=5)
img = x * case["bg_activity_bqml"]
cp.save_nifti(out / "nema_r8_f1_bsrem_beta40_Bq_mL.nii.gz", img, origin, voxel)

true_sphere = case["sphere_activity_bqml"]
measured = list(csv.DictReader(open(Path(__file__).parent / "data" / "nema_r8_f1_measured.csv")))
rows = []
for k, (d_mm, m) in enumerate(zip(case["sphere_diameters_mm"], measured)):
    v = img[spheres[k]]
    rows.append(dict(sphere_mm=d_mm, RCmean_sim=float(v.mean() / true_sphere), RCmean_measured=float(m["RCmean"]),
                     RCmax_sim=float(v.max() / true_sphere), RCmax_measured=float(m["RCmax"])))
res = dict(counts_sha256=sha, archived_counts_sha256=case["archived_counts_sha256"],
           counts_identical=sha == case["archived_counts_sha256"], realised_prompts=scan.qc["realized_prompts"],
           expected_prompts=case["prompts"], beta_eff=info["beta_effective"], spheres=rows,
           seconds=round(time.time() - t0, 1), device=system.backend.name)
(out / "result.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

dm = [r["sphere_mm"] for r in rows]
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for a_, key, lab in ((ax[0], "RCmean", "RCmean"), (ax[1], "RCmax", "RCmax")):
    meas = np.array([r[f"{key}_measured"] for r in rows])
    a_.fill_between(dm, 0.9 * meas, 1.1 * meas, color="0.85", label="measured ±10 %")
    a_.plot(dm, meas, "k-o", label="measured (Q.Clear)")
    a_.plot(dm, [r[f"{key}_sim"] for r in rows], "--s", color="C3", label="CASSOULET β 40")
    a_.set_xlabel("sphere diameter (mm)"); a_.set_ylabel(lab)
ax[0].legend(frameon=False, fontsize=8)
fig.suptitle("NEMA IEC micro-spheres, SBR 8:1, DMI 5R frame F1")
fig.tight_layout(); fig.savefig(out / "rc_vs_measured.png", dpi=150)
