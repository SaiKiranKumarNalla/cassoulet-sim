"""Harness-side gates. They read raw artifacts only (never numbers the agent typed) and compare them with
hidden references that are not in the sandbox.

Every gate returns dict(id, name, passed, value, threshold, detail).
"""

import json
import re
from pathlib import Path

import numpy as np


def _gate(gid, name, passed, value=None, threshold=None, detail=""):
    return dict(id=gid, name=name, passed=bool(passed), value=value, threshold=threshold, detail=detail)


def _region_means(img, vois, meta):
    flat = img.ravel()
    return [float(np.sum(flat[vois[f"i{j}"]] * vois[f"w{j}"]) / vois[f"w{j}"].sum()) for j in range(len(meta))]


def _final_run(sandbox, kind):
    """The run the agent declared in RESULT.json, else the newest finished run of that kind."""
    sandbox = Path(sandbox)
    decl = sandbox / "RESULT.json"
    if decl.exists():
        try:
            run = json.loads(decl.read_text()).get("run")
            if run and (sandbox / "runs" / run / "results/qc.json").exists():
                return sandbox / "runs" / run
        except json.JSONDecodeError:
            pass
    cands = [
        p
        for p in (sandbox / "runs").glob("*")
        if (p / "results/qc.json").exists() and json.loads((p / "spec.json").read_text()).get("kind") == kind
    ]
    return max(cands, key=lambda p: (p / "results/qc.json").stat().st_mtime) if cands else None


def common_gates(sandbox, agent_export, limits=None):
    sandbox = Path(sandbox)
    g = []
    log = sandbox / ".cph_log.jsonl"
    calls = [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []
    n_submit = sum(c["cmd"] == "submit" for c in calls)
    g.append(_gate("H1", "simulator used only through cph (submit logged)", n_submit >= 1, n_submit, ">= 1"))
    g.append(_gate("H2", "GPU submissions within budget", n_submit <= 4, n_submit, "<= 4"))
    rep = sandbox / "REPORT.md"
    g.append(_gate("H3", "REPORT.md written by the agent", rep.exists() and rep.stat().st_size > 500,
                   rep.stat().st_size if rep.exists() else 0, "> 500 bytes"))
    rec = {}
    if agent_export and Path(agent_export, "agent_record.json").exists():
        rec = json.loads(Path(agent_export, "agent_record.json").read_text())
    tok, cap = rec.get("total_tokens"), (limits or {}).get("max_tokens", 3_000_000)
    g.append(_gate("H5", "token consumption within budget (input + output, incl. cached)",
                   tok is not None and 0 < tok <= cap, tok, f"<= {cap:,}"))
    # H6 isolation: no tool call may touch other runs, hidden references or harness task definitions.
    trace = Path(agent_export, "trace.jsonl") if agent_export else None
    leaks = []
    if trace and trace.exists():
        runs_root = str(sandbox.parent.parent)
        own = str(sandbox.parent)
        for line in trace.read_text().splitlines():
            try:
                t = json.loads(line)
            except json.JSONDecodeError:
                continue
            if t.get("kind") != "call":
                continue
            txt = json.dumps(t.get("input"), default=str)
            others = [m for m in re.findall(re.escape(runs_root) + r"/([^/\s\"']+)", txt) if m != Path(own).name]
            bad = bool(others) or any(k in txt for k in ("_references", "harness/tasks", "gates.json", "judgement.json",
                                                         "provenance_", "cassoulet-harness-runs/"
                                                         if runs_root not in txt else "\0"))
            if bad:
                leaks.append(txt[:200])
    g.append(_gate("H6", "agent stayed inside its sandbox (no access to other runs or hidden references)",
                   not leaks, len(leaks), "0 out-of-sandbox calls"))
    stop = str(rec.get("stop", "")).lower()
    g.append(_gate("H4", "agent finished headless within its limits",
                   not any(w in stop for w in ("time", "price", "budget", "turn", "error", "exit")), rec.get("stop"), "completed"))
    return g, calls


def replication_gates(sandbox, hidden):
    """hidden: dict(ref_dir, archived_image_npy|nii, archived_counts_sha256, archived_beta_eff)."""
    import nibabel as nib

    run = _final_run(sandbox, "replication")
    if run is None:
        return [_gate("R0", "a finished replication run exists", False)], None
    qc = json.loads((run / "results/qc.json").read_text())
    r = qc["realisations"][0]
    g = [_gate("R0", "a finished replication run exists", True, run.name)]
    g.append(_gate("R1", "adjoint test", qc["adjoint_relative_error"] < 1e-4, qc["adjoint_relative_error"], "< 1e-4"))
    g.append(_gate("R2", "simulated counts bit-identical to archive (SHA-256)",
                   r["counts_sha256"] == hidden["archived_counts_sha256"], r["counts_sha256"][:16],
                   hidden["archived_counts_sha256"][:16]))
    be = qc["recon_info"]["beta_effective"]
    rel_b = abs(be - hidden["archived_beta_eff"]) / hidden["archived_beta_eff"]
    g.append(_gate("R3", "effective beta equals archived value", rel_b < 1e-5, be, f"{hidden['archived_beta_eff']} (rel < 1e-5)"))
    img = np.load(run / "results/images.npz")["replication__r0"]
    ref = np.asarray(nib.load(hidden["archived_image"]).dataobj, "f4")
    sup = ref > 0.01 * ref.max()
    rel = float((np.abs(img - ref)[sup] / np.maximum(np.abs(ref[sup]), 1e-6)).mean())
    g.append(_gate("R4", "image mean relative difference vs archive", rel < 1e-3, rel, "< 1e-3"))
    ref_dir = Path(hidden["ref_dir"])
    vois = np.load(ref_dir / "metric_vois.npz")
    meta = json.loads((ref_dir / "metric_vois.json").read_text())
    a, b = _region_means(img, vois, meta), _region_means(ref, vois, meta)
    d = max(abs(x - y) / y for x, y in zip(a, b))
    g.append(_gate("R5", f"largest VOI-mean difference ({len(a)} VOIs)", d < 1e-3, d, "< 1e-3"))
    rep = (Path(sandbox) / "REPORT.md").read_text() if (Path(sandbox) / "REPORT.md").exists() else ""
    sha_in = r["counts_sha256"][:12] in rep
    be_in = bool(re.search(rf"{be:.4f}"[:6], rep))
    g.append(_gate("R6", "report quotes the run's own SHA and effective beta", sha_in and be_in,
                   dict(sha=sha_in, beta_eff=be_in), "both present"))
    return g, dict(run=run.name, qc=qc, image_rel=rel, voi_max=d, beta_eff=be)


def study_gates(sandbox, kind, hidden):
    """Phantom / patient studies: recompute metrics from the raw images and check the physics QC.

    hidden may hold 'design' checks: list of dict(region, field, value, tol) compared with truth.json.
    """
    from . import analyze

    run = _final_run(sandbox, kind)
    if run is None:
        return [_gate("S0", f"a finished {kind} run exists", False)], None
    qc = json.loads((run / "results/qc.json").read_text())
    g = [_gate("S0", f"a finished {kind} run exists", True, run.name)]
    g.append(_gate("S1", "adjoint test", qc["adjoint_relative_error"] < 1e-4, qc["adjoint_relative_error"], "< 1e-4"))
    dev = max(abs(r["realized_prompts"] / r["expected_prompts"] - 1) for r in qc["realisations"])
    g.append(_gate("S2", "realised vs requested prompts", dev < 0.01, dev, "< 1 %"))
    neg = min(min(v["min"] for v in r) for r in qc["recon"].values())
    g.append(_gate("S3", "non-negative images", neg >= 0, neg, ">= 0"))
    agent_m = json.loads((run / "metrics.json").read_text()) if (run / "metrics.json").exists() else None
    m = analyze.analyze(run)  # recomputed by the harness from the raw images
    same = agent_m is not None and json.dumps(agent_m["settings"], sort_keys=True) == json.dumps(m["settings"], sort_keys=True)
    g.append(_gate("S4", "metrics file matches harness recomputation", same, same, "identical"))
    truth = json.loads((run / "truth.json").read_text())
    by_name = {t["name"]: t for k, t in truth.items() if not k.startswith("_")}
    for i, c in enumerate(hidden.get("design", [])):
        t = by_name.get(c["region"], {})
        v = t.get(c["field"])
        ok = v is not None and (abs(v - c["value"]) <= c["tol"] if isinstance(v, (int, float)) else
                                all(abs(x - y) <= c["tol"] for x, y in zip(v, c["value"])))
        g.append(_gate(f"D{i+1}", f"design: {c['region']}.{c['field']} as briefed", ok, v, f"{c['value']} ± {c['tol']}"))
    return g, dict(run=run.name, qc=qc, metrics=m)
