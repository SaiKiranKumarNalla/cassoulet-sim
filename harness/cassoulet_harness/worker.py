"""GPU worker: simulate and reconstruct one job directory (spec.json + inputs.npz) -> results/.

Run as ``python -m cassoulet_harness.worker JOB_DIR [--device auto]``. Writes results/status.json as it
progresses so a remote backend can poll it.
"""

import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np


def _status(res, **kw):
    (res / "status.json").write_text(json.dumps(dict(kw, time=time.time())))


def _save_scan(res, scan, bk, name="scan"):
    """Keep the raw simulated data (counts, additive background, weights) so recon can be re-run without re-simulating."""
    np.savez_compressed(res / f"{name}.npz", counts=bk.asnumpy(scan.counts),
                        background=bk.asnumpy(scan.background), weights=bk.asnumpy(scan.weights))


def run_replication(job, spec, res, device):
    """Re-simulate an archived scan from its archived inputs (reference dir given by CPH_REFERENCE_DIR)."""
    import os

    import cassoulet_pet as cp

    ref = Path(os.environ["CPH_REFERENCE_DIR"])
    case = json.loads((ref / "cases" / spec["frame"] / "manifest.json").read_text())
    with np.load(ref / "template_inputs.npz") as d:
        truth, mu = d["truth_normalized"], d["mu"]
        origin, voxel = d["origin_mm"], d["voxel_mm"].tolist()
    mu_truth = np.load(ref / "mu_truth.npy")
    t0 = time.time()
    _status(res, state="running", step="system")
    bk = cp.get_backend(device)
    sc = cp.load_scanner(spec["scanner"])
    a, b = cp.lors_from_codes(sc, np.load(ref / "lor_codes.npy")[: int(spec["n_lors"])])
    system = cp.PETSystem(bk, sc, a, b, origin, voxel, truth.shape, chunk=50000)
    adj = system.adjoint_check()
    budget = cp.CountBudget(case["prompts"], case["delays"], case["scatter_fraction"])
    _status(res, state="running", step="simulate")
    scan = cp.simulate_scan(system, truth, mu_truth, mu, budget, seed=int(spec["noise_seed"]))
    t_sim = time.time() - t0
    _save_scan(res, scan, bk)
    B = spec["bsrem"]
    _status(res, state="running", step="bsrem")
    x, info = cp.bsrem(
        system, scan, beta=float(B["beta"]), beta_scale=B["beta_scale"], psf_fwhm_mm=list(B["psf_fwhm_mm"]),
        subsets=int(B["subsets"]), warmup_passes=int(B["warmup_passes"]), passes=int(B["passes"]),
        step0=float(B["step0"]), axial_prior=True, beta_mask=bk.xp.asarray(truth > 0.1),
    )
    img = (bk.asnumpy(x) * case["bg_activity_bqml"]).astype("f4")
    np.savez_compressed(res / "images.npz", **{"replication__r0": img})
    qc = dict(
        backend=bk.name, adjoint_relative_error=float(adj), realisations=[dict(scan.qc, seed=int(spec["noise_seed"]))],
        recon_info=info, simulate_s=t_sim, total_s=time.time() - t0, origin_mm=list(map(float, origin)), voxel_mm=voxel,
    )
    qc["realisations"][0].pop("tof_sign", None)
    (res / "qc.json").write_text(json.dumps(qc, indent=1, default=float))
    _status(res, state="done")


def run(job, device="auto"):
    import cassoulet_pet as cp

    job = Path(job)
    res = job / "results"
    res.mkdir(exist_ok=True)
    spec = json.loads((job / "spec.json").read_text())
    if spec["kind"] == "replication":
        return run_replication(job, spec, res, device)
    z = np.load(job / "inputs.npz")
    act, mu = z["activity"], z["mu"]
    voxel, origin = [float(v) for v in z["voxel_mm"]], [float(v) for v in z["origin_mm"]]
    a = spec["acquisition"]
    t0 = time.time()
    _status(res, state="running", step="system")
    setup = cp.build_system(
        spec["scanner"],
        act.shape,
        voxel,
        origin_mm=origin,
        n_lors=int(a["n_lors"]),
        mode=a.get("mode", "3d"),
        max_ring_difference=a.get("max_ring_difference"),
        device=device,
        seed=int(a.get("lor_seed", 0)),
    )
    qc = dict(
        backend=str(setup.system.bk.name) if hasattr(setup.system.bk, "name") else device,
        adjoint_relative_error=float(setup.system.adjoint_check()),
        shape=list(act.shape),
        voxel_mm=voxel,
        realisations=[],
        recon={},
    )
    budget = cp.CountBudget(float(a["prompts"]), float(a["delays"]), float(a["scatter_fraction"]))
    images = {}
    for r in range(int(a.get("realisations", 1))):
        seed = int(a.get("seed", 1)) + r
        _status(res, state="running", step=f"simulate r{r}")
        ts = time.time()
        scan = cp.simulate_scan(setup.system, act, mu, mu, budget, seed=seed)
        q = dict(scan.qc, seed=seed, simulate_s=time.time() - ts)
        q.pop("tof_sign", None)
        qc["realisations"].append(q)
        _save_scan(res, scan, setup.system.bk, f"scan__r{r}")
        for rs in spec["reconstruction"]:
            _status(res, state="running", step=f"recon {rs['tag']} r{r}")
            tr = time.time()
            kw = {}
            if rs["method"] == "bsrem":
                kw = dict(beta=float(rs["beta"]), step0=float(rs.get("step0", 0.8)))
            img = cp.reconstruct(
                setup,
                scan,
                method=rs["method"],
                psf_fwhm_mm=tuple(rs["psf_fwhm_mm"]),
                subsets=int(rs.get("subsets", 10)),
                iterations=int(rs["iterations"]),
                **kw,
            )
            images[f"{rs['tag']}__r{r}"] = img.astype("f4")
            qc["recon"].setdefault(rs["tag"], []).append(dict(seconds=time.time() - tr, min=float(img.min())))
        del scan
    np.savez_compressed(res / "images.npz", **images)
    qc["total_s"] = time.time() - t0
    (res / "qc.json").write_text(json.dumps(qc, indent=1))
    _status(res, state="done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    res = Path(args.job) / "results"
    res.mkdir(parents=True, exist_ok=True)
    try:
        run(args.job, args.device)
    except Exception:
        (res / "error.txt").write_text(traceback.format_exc())
        _status(res, state="failed")
        raise


if __name__ == "__main__":
    main()
