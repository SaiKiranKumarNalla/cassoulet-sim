"""Re-run one archived reference scan with the packaged code and compare with the archived result.

The archive folder must contain the original study inputs and outputs:
  <ref>/template_inputs.npz   truth_normalized, mu (reconstruction), origin_mm, voxel_mm
  <ref>/mu_truth.npy          attenuation used for data generation
  <ref>/lor_codes.npy         sampled crystal-pair codes
  <ref>/recon_plan.json       n_lors, subsets, passes, reconstruction PSF
  <ref>/cases/<frame>/manifest.json   count budget, activity, Poisson seed
  <ref>/metric_vois.npz/.json VOIs for recovery comparison
  <results>/summary.json, sss_qc.json and the reconstructed NIfTI of the archived run

All simulation and reconstruction settings are read from the archive; nothing is hard-coded here.
A CUDA GPU is required for a bit-identical comparison (the archived run used CuPy on a T4).

Example:
  python scripts/reproduce_reference_scan.py --ref <study>/execution/dmi \
      --results <study>/execution/downloaded/results/dmi/F1 --frame F1 --scanner dmi_5r --out repro_F1
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import cassoulet_pet as cp3


def region_means(img, vois, meta):
    flat = img.ravel()
    out = []
    for j, m in enumerate(meta):
        v, w = flat[vois[f"i{j}"]], vois[f"w{j}"]
        out.append(
            dict(kind=m["kind"], mean=float(np.sum(v * w) / w.sum()), max=float(v[w >= 0.5].max()))
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--frame", default="F1")
    ap.add_argument("--scanner", default="dmi_5r")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="repro_out")
    ap.add_argument(
        "--seed", type=int, default=0, help="override the Poisson seed (noise-floor runs)"
    )
    args = ap.parse_args()
    ref, res, out = Path(args.ref), Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    plan = json.loads((ref / "recon_plan.json").read_text())
    case = json.loads((ref / "cases" / args.frame / "manifest.json").read_text())
    summary = json.loads((res / "summary.json").read_text())
    sss_qc = json.loads((res / "sss_qc.json").read_text())
    ((tag, run),) = summary["betas"].items()
    with np.load(ref / "template_inputs.npz") as d:
        truth, mu = d["truth_normalized"], d["mu"]
        origin, voxel = d["origin_mm"], d["voxel_mm"].tolist()
    mu_truth = np.load(ref / "mu_truth.npy")

    bk = cp3.get_backend(args.device)
    sc = cp3.load_scanner(args.scanner)
    a, b = cp3.lors_from_codes(sc, np.load(ref / "lor_codes.npy")[: plan["n_lors"]])
    system = cp3.PETSystem(bk, sc, a, b, origin, voxel, truth.shape, chunk=plan["chunk_lors"])
    adj = system.adjoint_check()
    budget = cp3.CountBudget(case["prompts"], case["delays"], case["scatter_fraction"])
    seed = args.seed or case["noise_seed"]
    scan = cp3.simulate_scan(system, truth, mu_truth, mu, budget, seed=seed)
    bk.synchronize()
    t_sim = time.time() - t0

    psf = [f * run["psf_gain"] for f in plan["psf_fwhm_mm"]]
    x, info = cp3.bsrem(
        system,
        scan,
        beta=run["beta"],
        beta_scale="cassoulet",
        psf_fwhm_mm=psf,
        subsets=plan["subsets"],
        warmup_passes=plan["warmup_passes"],
        passes=plan["max_passes"],
        step0=0.8,
        axial_prior=True,
        beta_mask=bk.xp.asarray(truth > 0.1),
    )
    img = (bk.asnumpy(x) * case["bg_activity_bqml"]).astype(np.float32)
    cp3.save_nifti(out / f"reproduced_{args.frame}_Bq_mL.nii.gz", img, origin, voxel)
    t_all = time.time() - t0

    import nibabel as nib

    ref_img = np.asarray(nib.load(res / run["image"]).dataobj, dtype=np.float32)
    support = ref_img > 0.01 * ref_img.max()
    rel = np.abs(img - ref_img)[support] / np.maximum(np.abs(ref_img[support]), 1e-6)
    vois = np.load(ref / "metric_vois.npz")
    meta = json.loads((ref / "metric_vois.json").read_text())
    r_new, r_ref = region_means(img, vois, meta), region_means(ref_img, vois, meta)
    d_mean = [abs(p["mean"] - q["mean"]) / q["mean"] for p, q in zip(r_new, r_ref)]
    report = dict(
        frame=args.frame,
        device=bk.name,
        seed=seed,
        adjoint_relative_error=adj,
        background_sum=float(bk.xp.sum(scan.background, dtype="f8")),
        weights_sum=float(bk.xp.sum(scan.weights, dtype="f8")),
        counts_sha256=scan.qc["counts_sha256"],
        reference_counts_sha256=sss_qc["counts_sha256"],
        counts_identical=scan.qc["counts_sha256"] == sss_qc["counts_sha256"],
        realized_prompts=scan.qc["realized_prompts"],
        reference_realized_prompts=sss_qc["realized_prompts"],
        image_max_relative_difference=float(rel.max()),
        image_mean_relative_difference=float(rel.mean()),
        voi_mean_max_relative_difference=float(max(d_mean)),
        n_vois=len(d_mean),
        seconds_simulation=t_sim,
        seconds_total=t_all,
        recon_info=info,
        reference_beta_effective=run["beta_eff"],
    )
    report["reproduced"] = bool(
        report["counts_identical"] and report["voi_mean_max_relative_difference"] < 1e-3
    )
    (out / "reproduction_report.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main()
