"""Command line: ``cassoulet-pet info``, ``simulate``, ``scan`` (your own NIfTI maps) and ``reconstruct``.

Examples:
  cassoulet-pet info
  cassoulet-pet simulate --phantom iec --scanner dmi_5r --mode 3d --recon bsrem --beta 20 --device torch
  cassoulet-pet scan --activity activity.nii.gz --mu mu_511.nii.gz --scanner dmi_5r --save-scan --out run1
  cassoulet-pet reconstruct --run run1 --recon osem --iterations 4
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .. import __version__
from ..api import Object
from ..io import load_nifti, save_nifti
from ..phantoms import cylinder, iec_like, recovery
from ..pipeline import build_system, reconstruct
from ..scanner import AVAILABLE, load_scanner
from ..simulation import CountBudget, ScanData, simulate_scan


def _info(args):
    from ..backends import get_backend

    print(f"cassoulet-pet {__version__}")
    for name in AVAILABLE:
        sc = load_scanner(name)
        g = sc.geometry
        print(
            f"  {name:16s} {g['crystal_rows']} rows x {g['crystals_per_row']} crystals, "
            f"AFOV {g['nominal_afov_mm']:.0f} mm, TOF {'yes' if sc.tof else 'no'}"
        )
    for dev in ("cuda", "torch", "cpu"):
        try:
            bk = get_backend(dev)
            print(f"  backend {dev:6s} available ({bk.name})")
        except Exception as e:  # noqa: BLE001
            print(f"  backend {dev:6s} unavailable: {str(e).splitlines()[0]}")


def _grid_dict(shape, vox, origin):
    return dict(shape=list(shape), voxel_mm=list(vox), origin_mm=list(origin))


def _build_setup(
    scanner, shape, vox, origin, lors, mode, max_ring_difference, device, seed, slices=None
):
    """Sample LORs and build the projection system; a single-slice 2D study uses the middle crystal row."""
    rows = None
    if mode == "2d" and (slices if slices is not None else shape[2]) == 1:
        rows = [load_scanner(scanner).geometry["crystal_rows"] // 2]
    return build_system(
        scanner,
        shape,
        vox,
        origin,
        n_lors=lors,
        mode=mode,
        max_ring_difference=max_ring_difference,
        rows=rows,
        device=device,
        seed=seed,
    )


def _budget(args):
    if args.duration:
        return CountBudget.from_rates(
            args.prompts / 60.0, args.duration, args.randoms_fraction, args.scatter_fraction
        )
    return CountBudget(
        args.prompts, args.prompts * args.randoms_fraction, args.scatter_fraction
    )


def _recon_kwargs(a):
    return dict(
        method=a.recon, psf_fwhm_mm=a.psf, beta=a.beta, subsets=a.subsets, iterations=a.iterations
    )


def _save_scan(path, scan, bk):
    """Persist a simulated scan (counts, background, weights) as NumPy arrays."""
    np.savez_compressed(
        str(path),
        counts=bk.asnumpy(scan.counts),
        background=bk.asnumpy(scan.background),
        weights=bk.asnumpy(scan.weights),
    )


def _load_scan(path, bk):
    """Load a scan saved with ``--save-scan`` onto backend ``bk``."""
    with np.load(str(path)) as d:
        xp = bk.xp
        return ScanData(
            xp.asarray(d["counts"]), xp.asarray(d["background"]), xp.asarray(d["weights"]), {}
        )


def _write_report(out, args, scan, t0, grid, extra=None):
    report = dict(args=vars(args), grid=grid, qc=scan.qc, seconds=time.time() - t0)
    if extra:
        report.update(extra)
    (Path(out) / "report.json").write_text(json.dumps(report, indent=2, default=float))
    return report


def _simulate(args):
    t0 = time.time()
    shape = (args.matrix, args.matrix, args.slices)
    vox = (args.voxel, args.voxel, args.voxel)
    if args.phantom == "iec":
        act, mu, origin, spheres = iec_like(shape, vox, sphere_to_background=args.contrast)
    else:
        act, mu, origin = cylinder(shape, vox)
        spheres = []
    setup = _build_setup(
        args.scanner, shape, vox, origin, args.lors, args.mode, args.max_ring_difference,
        args.device, args.seed, slices=args.slices,
    )
    print(
        f"[{time.time() - t0:6.1f}s] {args.scanner}, {args.mode}, {args.lors:,} LORs, grid {shape}, "
        f"{setup.system.bk.name}"
    )
    scan = simulate_scan(setup.system, act, mu, mu, _budget(args), seed=args.seed)
    print(f"[{time.time() - t0:6.1f}s] simulated {scan.qc['realized_prompts']:,.0f} prompts")
    img = reconstruct(setup, scan, **_recon_kwargs(args))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_nifti(out / "truth.nii.gz", act, origin, vox)
    save_nifti(out / f"{args.recon}.nii.gz", img, origin, vox)
    if args.save_scan:
        _save_scan(out / "scan.npz", scan, setup.system.bk)
    extra = {}
    if spheres:
        bg = float(img[act == 1].mean()) if (act == 1).any() else 1.0
        extra["recovery"] = recovery(img / bg, spheres, vox, args.contrast)
        for r in extra["recovery"]:
            print(f"    sphere {r['diameter_mm']:>2} mm  RC {r['recovery']:.2f}")
    _write_report(out, args, scan, t0, _grid_dict(shape, vox, origin), extra)
    print(f"[{time.time() - t0:6.1f}s] saved {out}/{args.recon}.nii.gz")


def _scan(args):
    """Simulate and reconstruct user NIfTI maps; the NIfTI grid is the image grid."""
    t0 = time.time()
    obj = Object.from_nifti(args.activity, args.mu, args.labels)
    if obj.mu.shape != obj.activity.shape:
        raise SystemExit(
            f"--mu shape {obj.mu.shape} does not match --activity shape {obj.activity.shape}"
        )
    if args.mu_recon:
        mu_recon, _, _ = load_nifti(args.mu_recon)
        if mu_recon.shape != obj.activity.shape:
            raise SystemExit(
                f"--mu-recon shape {mu_recon.shape} does not match --activity shape {obj.activity.shape}"
            )
        obj.mu_recon = mu_recon.astype("f4")
    act, origin, vox = load_nifti(args.activity)
    setup = _build_setup(
        args.scanner, act.shape, vox, origin, args.lors, args.mode, args.max_ring_difference,
        args.device, args.seed,
    )
    print(
        f"[{time.time() - t0:6.1f}s] {args.scanner}, {args.mode}, {args.lors:,} LORs, grid {act.shape}, "
        f"{setup.system.bk.name}"
    )
    mu_r = obj.mu if obj.mu_recon is None else obj.mu_recon
    scan = simulate_scan(setup.system, obj.activity, obj.mu, mu_r, _budget(args), seed=args.seed)
    print(f"[{time.time() - t0:6.1f}s] simulated {scan.qc['realized_prompts']:,.0f} prompts")
    img = reconstruct(setup, scan, **_recon_kwargs(args))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_nifti(out / "activity.nii.gz", obj.activity, origin, vox)
    save_nifti(out / "mu.nii.gz", obj.mu, origin, vox)
    if obj.labels is not None:
        save_nifti(out / "labels.nii.gz", obj.labels, origin, vox)
    save_nifti(out / f"{args.recon}.nii.gz", img, origin, vox)
    if args.save_scan:
        _save_scan(out / "scan.npz", scan, setup.system.bk)
    _write_report(out, args, scan, t0, _grid_dict(act.shape, vox, origin))
    print(f"[{time.time() - t0:6.1f}s] saved {out}/{args.recon}.nii.gz")


def _reconstruct(args):
    """Reconstruct a scan saved by ``simulate --save-scan`` / ``scan --save-scan``, with new recon settings."""
    t0 = time.time()
    run = Path(args.run)
    for f in ("report.json", "scan.npz"):
        if not (run / f).exists():
            raise SystemExit(f"{run / f} not found (run the simulation with --save-scan)")
    report = json.loads((run / "report.json").read_text())
    saved, grid = report["args"], report.get("grid")
    if grid is None:  # runs saved before the grid was recorded in the report
        shape = (saved["matrix"], saved["matrix"], saved["slices"])
        vox = (saved["voxel"],) * 3
        grid = _grid_dict(shape, vox, [-(n - 1) / 2 * v for n, v in zip(shape, vox)])
    shape, vox, origin = tuple(grid["shape"]), tuple(grid["voxel_mm"]), tuple(grid["origin_mm"])
    setup = _build_setup(
        saved["scanner"], shape, vox, origin, saved["lors"], saved["mode"],
        saved["max_ring_difference"], args.device, saved["seed"], slices=shape[2],
    )
    print(
        f"[{time.time() - t0:6.1f}s] {saved['scanner']}, {saved['lors']:,} LORs, grid {shape}, "
        f"{setup.system.bk.name}"
    )
    scan = _load_scan(run / "scan.npz", setup.system.bk)
    kw = dict(
        method=args.recon or saved["recon"],
        psf_fwhm_mm=args.psf if args.psf is not None else saved["psf"],
        beta=args.beta if args.beta is not None else saved["beta"],
        subsets=args.subsets if args.subsets is not None else saved["subsets"],
        iterations=args.iterations if args.iterations is not None else saved["iterations"],
    )
    img = reconstruct(setup, scan, **kw)
    out = Path(args.out or run)
    out.mkdir(parents=True, exist_ok=True)
    save_nifti(out / f"{kw['method']}.nii.gz", img, origin, vox)
    print(f"[{time.time() - t0:6.1f}s] saved {out}/{kw['method']}.nii.gz")


def _add_system_args(p):
    p.add_argument("--scanner", choices=AVAILABLE, default="dmi_5r")
    p.add_argument("--mode", choices=["2d", "2.5d", "3d"], default="3d")
    p.add_argument("--max-ring-difference", type=int, default=None)
    p.add_argument("--lors", type=int, default=1_000_000)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default="cassoulet_out")


def _add_budget_args(p):
    p.add_argument(
        "--prompts",
        type=float,
        default=1.0e8,
        help="prompts (or prompts per minute with --duration)",
    )
    p.add_argument(
        "--duration", type=float, default=0, help="frame duration in s (counts scale with time)"
    )
    p.add_argument("--randoms-fraction", type=float, default=0.2)
    p.add_argument("--scatter-fraction", type=float, default=0.3)
    p.add_argument(
        "--save-scan",
        action="store_true",
        help="save the simulated counts (scan.npz) for 'cassoulet-pet reconstruct'",
    )


def _add_recon_args(p):
    p.add_argument("--recon", choices=["osem", "bsrem"], default="bsrem")
    p.add_argument(
        "--iterations", type=int, default=10, help="OSEM iterations or BSREM penalised passes"
    )
    p.add_argument("--subsets", type=int, default=10)
    p.add_argument(
        "--beta", type=float, default=20.0,
        help="BSREM beta, CASSOULET scale (validation: DMI 40, OMNI 17.5)",
    )
    p.add_argument("--psf", type=float, default=4.5, help="reconstruction PSF FWHM (mm)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cassoulet-pet", description="Physics-based 3D PET simulator")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info", help="scanners and available backends")
    s = sub.add_parser("simulate", help="simulate and reconstruct an analytic phantom")
    s.add_argument("--phantom", choices=["iec", "cylinder"], default="iec")
    _add_system_args(s)
    s.add_argument("--matrix", type=int, default=128)
    s.add_argument("--slices", type=int, default=60)
    s.add_argument("--voxel", type=float, default=4.0)
    _add_budget_args(s)
    s.add_argument("--contrast", type=float, default=4.0)
    _add_recon_args(s)
    n = sub.add_parser("scan", help="simulate and reconstruct your own NIfTI activity/mu maps")
    n.add_argument("--activity", required=True, help="activity NIfTI (any unit)")
    n.add_argument("--mu", required=True, help="511 keV attenuation NIfTI (1/mm) on the same grid")
    n.add_argument("--mu-recon", default=None, help="attenuation used for correction (default: --mu)")
    n.add_argument("--labels", default=None, help="optional integer label map on the same grid")
    _add_system_args(n)
    _add_budget_args(n)
    _add_recon_args(n)
    r = sub.add_parser(
        "reconstruct", help="reconstruct a scan saved with --save-scan, with new recon settings"
    )
    r.add_argument("--run", required=True, help="run directory with report.json and scan.npz")
    r.add_argument("--device", default="auto")
    r.add_argument("--out", default=None, help="output directory (default: the run directory)")
    r.add_argument("--recon", choices=["osem", "bsrem"], default=None, help="default: the run's setting")
    r.add_argument("--iterations", type=int, default=None)
    r.add_argument("--subsets", type=int, default=None)
    r.add_argument("--beta", type=float, default=None)
    r.add_argument("--psf", type=float, default=None)
    args = ap.parse_args(argv)
    {"info": _info, "simulate": _simulate, "scan": _scan, "reconstruct": _reconstruct}[args.cmd](args)


if __name__ == "__main__":
    main()
