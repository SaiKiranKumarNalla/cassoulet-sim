"""Final harness report (Markdown and HTML) for one task run."""

import html
import json
from pathlib import Path


def _rec(a):
    r = a["agent"]
    tok = (r.get("input_tokens") or 0) + (r.get("output_tokens") or 0)
    return dict(model=f"{r.get('agent')}:{r.get('model')}", stop=r.get("stop"), cost_usd=r.get("cost_usd"), tokens=tok or None)


def write(root, task, sb, attempts):
    root, sb = Path(root), Path(sb)
    last = attempts[-1]
    passed = all(g["passed"] for g in last["gates"])
    L = [f"# Harness report: {task['title']}", ""]
    L += [f"**Verdict: {'PASS' if passed else 'FAIL'}** after {len(attempts)} attempt(s); "
          f"no human input during the run.", ""]
    L += ["## Task", "", task["summary"], "", f"Agent: `{attempts[0]['agent'].get('agent')}:{attempts[0]['agent'].get('model')}` (headless). Sandbox: `{sb}`.", ""]
    L += ["## Agent runs", "", "| Attempt | Model | Stop | Wall time (s) | Tokens | Cost (USD) | Gates passed |", "|---|---|---|---|---|---|---|"]
    for a in attempts:
        u = _rec(a)
        npass = sum(g["passed"] for g in a["gates"])
        L.append(f"| {a['attempt']} | {u['model']} | {u['stop']} | {a['agent']['seconds']:.0f} | {u['tokens']} | {u['cost_usd']} | {npass}/{len(a['gates'])} |")
    L += ["", "### Token ledger", "", "| Attempt | Input (all) | of which cached | Output | Reasoning | Turns | Cost (USD) |", "|---|---|---|---|---|---|---|"]
    for a in attempts:
        r = a["agent"]
        L.append(f"| {a['attempt']} | {r.get('input_tokens')} | {r.get('cached_input_tokens')} | {r.get('output_tokens')} | {r.get('reasoning_tokens')} | {r.get('turns')} | {r.get('cost_usd')} |")
    L += ["", "## Gates (final attempt)", "", "Checked by the harness from raw artifacts against references hidden from the agent.", "",
          "| Gate | Check | Result | Value | Threshold |", "|---|---|---|---|---|"]
    for g in last["gates"]:
        v = g["value"]
        v = f"{v:.3g}" if isinstance(v, float) else v
        L.append(f"| {g['id']} | {g['name']} | {'pass' if g['passed'] else '**FAIL**'} | {v} | {g['threshold'] or ''} |")
    d = last.get("detail") or {}
    if task["kind"] == "replication" and d:
        ri = d["qc"]["recon_info"]
        L += ["", "## Reproduced numbers", "",
              f"- Run `{d['run']}` on {d['qc'].get('backend')}: simulation {d['qc']['simulate_s']:.0f} s, total {d['qc']['total_s']:.0f} s.",
              f"- Counts SHA-256 `{d['qc']['realisations'][0]['counts_sha256']}`; realised prompts {d['qc']['realisations'][0]['realized_prompts']:.0f}.",
              f"- BSREM: β {ri['beta']} ({ri['beta_scale']} scale) → β_eff {ri['beta_effective']:.6f}; PSF {ri['psf_fwhm_mm']} mm; "
              f"{ri['subsets']} subsets, {ri['warmup_passes']} + {ri['passes']} passes, step0 {ri['step0']}.",
              f"- Image vs archive: mean relative difference {d['image_rel']:.2e}; largest VOI-mean difference {d['voi_max']:.2e}."]
    jf = root / "judge/judgement.json"
    if jf.exists():
        j = json.loads(jf.read_text())
        L += ["", f"## LLM judge ({j.get('judge')})", ""]
        if "scores" in j:
            L += [f"Score {j.get('total')}/25, verdict **{j.get('verdict')}**.", "", "| Criterion | Score | Evidence |", "|---|---|---|"]
            for k, v in j["scores"].items():
                L.append(f"| {k} | {v} | {str((j.get('evidence') or {}).get(k, '')).replace('|', '/')[:300]} |")
            for k in ("fabrications", "errors"):
                if j.get(k):
                    L += ["", f"{k.capitalize()}:"] + [f"- {x}" for x in j[k]]
        else:
            L.append(f"Judge failed: {j.get('error')}")
    calls = sb / ".cph_log.jsonl"
    if calls.exists():
        L += ["", "## Simulator calls by the agent", "", "```"] + calls.read_text().splitlines()[-30:] + ["```"]
    rep = sb / "REPORT.md"
    L += ["", "## Agent's report (verbatim)", "", rep.read_text() if rep.exists() else "_none_"]
    md = "\n".join(L)
    (root / "HARNESS_REPORT.md").write_text(md)
    try:
        import markdown

        body = markdown.markdown(md, extensions=["tables", "fenced_code"])
    except ImportError:
        body = f"<pre>{html.escape(md)}</pre>"
    (root / "HARNESS_REPORT.html").write_text(
        "<!doctype html><meta charset=utf-8><title>Harness report</title><style>"
        "body{font:14px/1.5 system-ui;max-width:960px;margin:2em auto;padding:0 16px}table{border-collapse:collapse}"
        "td,th{border:1px solid #ccc;padding:3px 8px}code,pre{background:#f4f4f4}</style>" + body)
    return root / "HARNESS_REPORT.md"
