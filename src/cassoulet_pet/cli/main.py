"""Command line: ``cassoulet-pet info`` and ``cassoulet-pet simulate``.

Example:
  cassoulet-pet simulate --phantom iec --scanner dmi_5r --mode 3d --recon bsrem --beta 20 --device torch
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .. import __version__
from ..io import save_nifti
from ..phantoms import cylinder, iec_like, recovery
from ..pipeline import build_system, reconstruct
from ..scanner import AVAILABLE, load_scanner
from ..simulation import CountBudget, simulate_scan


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


def _simulate(args):
    t0 = time.time()
    shape = (args.matrix, args.matrix, args.slices)
    vox = (args.voxel, args.voxel, args.voxel)
    if args.phantom == "iec":
        act, mu, origin, spheres = iec_like(shape, vox, sphere_to_background=args.contrast)
    else:
        act, mu, origin = cylinder(shape, vox)
        spheres = []
    rows = None
    if args.mode == "2d" and args.slices == 1:
        rows = [load_scanner(args.scanner).geometry["crystal_rows"] // 2]
    setup = build_system(
        args.scanner,
        shape,
        vox,
        origin,
        n_lors=args.lors,
        mode=args.mode,
        max_ring_difference=args.max_ring_difference,
        rows=rows,
        device=args.device,
        seed=args.seed,
    )
    print(
        f"[{time.time() - t0:6.1f}s] {args.scanner}, {args.mode}, {args.lors:,} LORs, grid {shape}, "
        f"{setup.system.bk.name}"
    )
    if args.duration:
        budget = CountBudget.from_rates(
            args.prompts / 60.0, args.duration, args.randoms_fraction, args.scatter_fraction
        )
    else:
        budget = CountBudget(
            args.prompts, args.prompts * args.randoms_fraction, args.scatter_fraction
        )
    scan = simulate_scan(setup.system, act, mu, mu, budget, seed=args.seed)
    print(f"[{time.time() - t0:6.1f}s] simulated {scan.qc['realized_prompts']:,.0f} prompts")
    img = reconstruct(
        setup,
        scan,
        method=args.recon,
        psf_fwhm_mm=args.psf,
        beta=args.beta,
        subsets=args.subsets,
        iterations=args.iterations,
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_nifti(out / "truth.nii.gz", act, origin, vox)
    save_nifti(out / f"{args.recon}.nii.gz", img, origin, vox)
    report = dict(args=vars(args), qc=scan.qc, seconds=time.time() - t0)
    if spheres:
        bg = float(img[act == 1].mean()) if (act == 1).any() else 1.0
        report["recovery"] = recovery(img / bg, spheres, vox, args.contrast)
        for r in report["recovery"]:
            print(f"    sphere {r['diameter_mm']:>2} mm  RC {r['recovery']:.2f}")
    (out / "report.json").write_text(json.dumps(report, indent=2, default=float))
    print(f"[{time.time() - t0:6.1f}s] saved {out}/{args.recon}.nii.gz")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cassoulet-pet", description="Physics-based 3D PET simulator")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info", help="scanners and available backends")
    s = sub.add_parser("simulate", help="simulate and reconstruct an analytic phantom")
    s.add_argument("--phantom", choices=["iec", "cylinder"], default="iec")
    s.add_argument("--scanner", choices=AVAILABLE, default="dmi_5r")
    s.add_argument("--mode", choices=["2d", "2.5d", "3d"], default="3d")
    s.add_argument("--max-ring-difference", type=int, default=None)
    s.add_argument("--recon", choices=["osem", "bsrem"], default="bsrem")
    s.add_argument(
        "--iterations", type=int, default=10, help="OSEM iterations or BSREM penalised passes"
    )
    s.add_argument("--subsets", type=int, default=10)
    s.add_argument("--beta", type=float, default=20.0, help="BSREM beta, CASSOULET scale (validation: DMI 40, OMNI 17.5)")
    s.add_argument("--psf", type=float, default=4.5, help="reconstruction PSF FWHM (mm)")
    s.add_argument("--device", default="auto")
    s.add_argument("--matrix", type=int, default=128)
    s.add_argument("--slices", type=int, default=60)
    s.add_argument("--voxel", type=float, default=4.0)
    s.add_argument("--lors", type=int, default=1_000_000)
    s.add_argument(
        "--prompts",
        type=float,
        default=1.0e8,
        help="prompts (or prompts per minute with --duration)",
    )
    s.add_argument(
        "--duration", type=float, default=0, help="frame duration in s (counts scale with time)"
    )
    s.add_argument("--randoms-fraction", type=float, default=0.2)
    s.add_argument("--scatter-fraction", type=float, default=0.3)
    s.add_argument("--contrast", type=float, default=4.0)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--out", default="cassoulet_out")
    args = ap.parse_args(argv)
    {"info": _info, "simulate": _simulate}[args.cmd](args)


if __name__ == "__main__":
    main()
