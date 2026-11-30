"""`cph`: the only interface an agent has to the simulator.

  cph schema phantom|patient     JSON schema of a study spec
  cph defaults SCANNER           validated reconstruction settings and scanner facts
  cph case-info                  organs available in the patient case (patient studies)
  cph check SPEC                 validate a spec (no compute)
  cph submit SPEC                build activity/mu/truth maps, send the job to the GPU, print RUN
  cph wait RUN [--timeout S]     poll (<= S seconds); when finished, fetch and analyse
  cph metrics RUN                print the metrics table of a finished run

Configuration is read from .cph.json in the working directory (written by the harness).
Every call is appended to .cph_log.jsonl.
"""

import argparse
import json
import sys
import time
from pathlib import Path

from . import specs

CFG = Path(".cph.json")


def _cfg():
    return json.loads(CFG.read_text()) if CFG.exists() else {}


def _log(cmd, **kw):
    with open(".cph_log.jsonl", "a") as f:
        f.write(json.dumps(dict(t=time.time(), cmd=cmd, **kw)) + "\n")


def _run_dir(run):
    d = Path("runs") / run
    if not d.is_dir():
        sys.exit(f"no run {run!r}; existing: {[p.name for p in Path('runs').glob('*')]}")
    return d


def cmd_schema(a):
    print(json.dumps(specs.SCHEMAS[a.kind], indent=1))


def cmd_defaults(a):
    import cassoulet_pet as cp

    sc = cp.load_scanner(a.scanner)
    g, P = sc.geometry, sc.physics if hasattr(sc, "physics") else {}
    print(
        json.dumps(
            dict(
                scanner=a.scanner,
                axial_fov_mm=g["nominal_afov_mm"],
                transaxial_fov_mm=700,
                tof=specs.SCANNERS[a.scanner]["tof"],
                validated_bsrem=dict(specs.VALIDATED_RECON[a.scanner], subsets=10, iterations=35),
                validated_n_lors=3_000_000,
                note="beta is on the CASSOULET scale; it is not a vendor beta.",
            ),
            indent=1,
        )
    )


def cmd_case_info(a):
    from .build import _load_case

    case = _cfg().get("case_dir")
    if not case:
        sys.exit("this study has no patient case")
    pet, lab, ct, stats, names = _load_case(case)
    vz = float(pet.header.get_zooms()[2])
    import numpy as np

    L = np.asarray(lab.dataobj)
    rows = []
    for s in sorted(stats, key=lambda s: -s["volume_ml"]):
        if s["volume_ml"] < 5 or s.get("synthetic_exclude_from_activity"):
            continue
        z = np.nonzero(L == s["id"])[2]
        rows.append(
            dict(
                organ=names.get(s["id"], f"label_{s['id']}"),
                volume_ml=round(s["volume_ml"], 1),
                mean_kbq_ml=round(s["mean_native_pet"] / 1000, 2),
                z_extent_mm=[round(z.min() * vz), round(z.max() * vz)] if z.size else None,
            )
        )
    print(json.dumps(dict(case=_cfg().get("case_id"), pet_grid=list(pet.shape), voxel_mm=[round(float(v), 4) for v in pet.header.get_zooms()], organs=rows[:40]), indent=1))


def cmd_check(a):
    spec = json.loads(Path(a.spec).read_text())
    errs = specs.validate(spec)
    _log("check", spec=a.spec, errors=errs)
    print("OK" if not errs else "INVALID:\n- " + "\n- ".join(errs))
    sys.exit(1 if errs else 0)


def cmd_submit(a):
    from . import build, gpu

    spec = specs.load(a.spec)
    run = spec["study_id"]
    d = Path("runs") / run
    if d.exists() and not a.force:
        sys.exit(f"run {run} exists; use a new study_id or --force")
    d.mkdir(parents=True, exist_ok=True)
    (d / "spec.json").write_text(json.dumps(spec, indent=1))
    if spec["kind"] == "replication":
        h = gpu.get_backend().submit(d)
        (d / "handle.json").write_text(json.dumps(dict(h, submitted=time.time())))
        _log("submit", run=run)
        print(f"SUBMITTED {run} (replication of frame {spec['frame']}); next: cph wait {run}")
        return
    arrays, truth = build.build(spec, d, _cfg().get("case_dir"))
    h = gpu.get_backend().submit(d)
    (d / "handle.json").write_text(json.dumps(dict(h, submitted=time.time())))
    _log("submit", run=run, shape=list(arrays["activity"].shape))
    print(f"SUBMITTED {run}  grid {list(arrays['activity'].shape)}  voxel {[round(float(v),3) for v in arrays['voxel_mm']]} mm")
    print(f"truth regions: {len([k for k in truth if not str(k).startswith('_')])}; next: cph wait {run}")


def cmd_wait(a):
    from . import analyze, gpu

    d = _run_dir(a.run)
    h = json.loads((d / "handle.json").read_text())
    be = gpu.get_backend()
    t0 = time.time()
    while True:
        st = be.poll(d, h)
        if st.get("state") in ("done", "failed") or time.time() - t0 > a.timeout:
            break
        time.sleep(20)
    _log("wait", run=a.run, state=st.get("state"), step=st.get("step"))
    if st.get("state") == "failed":
        print("FAILED\n" + st.get("error", ""))
        sys.exit(2)
    if st.get("state") != "done":
        print(f"RUNNING ({st.get('step', 'queued')}), {time.time() - h['submitted']:.0f} s since submit; call cph wait {a.run} again")
        return
    be.fetch(d, h)
    if json.loads((d / "spec.json").read_text())["kind"] == "replication":
        qc = json.loads((d / "results/qc.json").read_text())
        r = qc["realisations"][0]
        print(f"DONE {a.run}\ncounts_sha256 {r['counts_sha256']}\nrealised prompts {r['realized_prompts']:.0f}"
              f"\nadjoint {qc['adjoint_relative_error']:.2e}\nbeta_effective {qc['recon_info']['beta_effective']}"
              f"\nimage: {d/'results/images.npz'} (key replication__r0, Bq/mL); GPU {qc['total_s']:.0f} s")
        return
    analyze.analyze(d)
    print(f"DONE {a.run}")
    cmd_metrics(a)


def cmd_metrics(a):
    d = _run_dir(a.run)
    m = json.loads((d / "metrics.json").read_text())
    qc = json.loads((d / "results/qc.json").read_text())
    print(f"adjoint rel. error {qc['adjoint_relative_error']:.2e}; GPU time {qc['total_s']:.0f} s")
    for r in qc["realisations"]:
        print(f"seed {r['seed']}: prompts realised {r['realized_prompts']:.4g} / expected {r['expected_prompts']:.4g}")
    for tag, s in m["settings"].items():
        print(f"\n[{tag}]")
        if "background" in s:
            b = s["background"]
            ens = f", COV_ens {b['COV_ensemble']:.3f}" if "COV_ensemble" in b else ""
            print(f"  background: bias {b['bias']['mean']:+.3f}, COV_spatial {b['COV_spatial']['mean']:.3f}{ens}")
        for group in ("regions", "organs", "lesions"):
            for name, r in s.get(group, {}).items():
                if "error" in r:
                    print(f"  {name}: {r['error']}")
                    continue
                extra = ""
                if "CRC" in r:
                    extra += f" CRC {r['CRC']['mean']:.3f}"
                if "TBR" in r:
                    extra += f" TBR {r['TBR']['mean']:.2f} (true {r['TBR_true']:.2f})"
                if "COV_spatial" in r:
                    extra += f" COV {r['COV_spatial']['mean']:.3f}"
                rc = r.get("RCmean") or {}
                rx = r.get("RCmax") or {}
                print(f"  {group[:-1]} {name}: RCmean {rc.get('mean', float('nan')):.3f}±{rc.get('sd', 0):.3f} RCmax {rx.get('mean', float('nan')):.3f}{extra}")
    print(f"\nfigure: {m['figures'][0]}; full metrics: {d/'metrics.json'}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cph", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("schema"); p.add_argument("kind", choices=["phantom", "patient", "replication"]); p.set_defaults(f=cmd_schema)
    p = sp.add_parser("defaults"); p.add_argument("scanner", choices=list(specs.SCANNERS)); p.set_defaults(f=cmd_defaults)
    p = sp.add_parser("case-info"); p.set_defaults(f=cmd_case_info)
    p = sp.add_parser("check"); p.add_argument("spec"); p.set_defaults(f=cmd_check)
    p = sp.add_parser("submit"); p.add_argument("spec"); p.add_argument("--force", action="store_true"); p.set_defaults(f=cmd_submit)
    p = sp.add_parser("wait"); p.add_argument("run"); p.add_argument("--timeout", type=float, default=240); p.set_defaults(f=cmd_wait)
    p = sp.add_parser("metrics"); p.add_argument("run"); p.set_defaults(f=cmd_metrics)
    a = ap.parse_args(argv)
    import contextlib
    import io

    buf, t0, rc = io.StringIO(), time.time(), 0

    class Tee(io.TextIOBase):
        def __init__(self, s):
            self.s = s

        def write(self, x):
            buf.write(x)
            return self.s.write(x)

        def flush(self):
            self.s.flush()

    try:
        with contextlib.redirect_stdout(Tee(sys.stdout)):
            a.f(a)
    except specs.SpecError as e:
        print(f"INVALID SPEC: {e}")
        rc = 1
    except SystemExit as e:
        if e.code not in (None, 0):
            buf.write(str(e.code))
        rc = e.code if isinstance(e.code, int) else (1 if e.code else 0)
    finally:
        with open(".cph_transcript.jsonl", "a") as f:
            f.write(json.dumps(dict(t=t0, seconds=round(time.time() - t0, 2), argv=sys.argv[1:] if argv is None else argv,
                                    rc=rc, output=buf.getvalue())) + "\n")
    sys.exit(rc)


if __name__ == "__main__":
    main()
