"""Benchmark: run one task across several agents (sequentially; one GPU) and build a leaderboard.

  python -m cassoulet_harness.bench TASK_DIR --agents vibe claude:sonnet opencode:opencode/deepseek-v4.1-flash-free
  python -m cassoulet_harness.bench --leaderboard [--task replication_dmi_F1]
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

RUNS = Path("~/Projects/cassoulet-harness-runs").expanduser()


def leaderboard(task=None):
    rows = []
    for s in sorted(RUNS.glob("*/summary.json")):
        d = json.loads(s.read_text())
        if task and d["task"] != task:
            continue
        att = json.loads((s.parent / "gates.json").read_text())
        cost = sum((a["agent"].get("cost_usd") or 0) for a in att)
        tok = sum((a["agent"].get("input_tokens") or 0) + (a["agent"].get("output_tokens") or 0) for a in att)
        tout = sum(a["agent"].get("output_tokens") or 0 for a in att)
        sec = sum(a["agent"]["seconds"] for a in att)
        gpu = (d.get("detail") or {}).get("qc", {}) if False else None
        rows.append(dict(run=s.parent.name, agent=d["agent"], passed=d["passed"], attempts=d["attempts"],
                         gates=f"{sum(d['gates'].values())}/{len(d['gates'])}", cost_usd=round(cost, 4), tokens=tok, out_tokens=tout,
                         wall_s=round(sec), sha=(d.get("counts_sha256") or "")[:16], judge=(d.get("judge") or {}).get("total"), beta_eff=(d.get("detail") or {}).get("beta_eff")))
    shas = {r["sha"] for r in rows if r["passed"]}
    L = ["| Agent | Pass | Attempts | Gates | Cost (USD) | Tokens in+out | Output tokens | Agent wall time (s) | Counts SHA-256 | β_eff | Judge /25 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['agent']} | {'yes' if r['passed'] else 'no'} | {r['attempts']} | {r['gates']} | {r['cost_usd']} | {r['tokens']:,} | {r['out_tokens']:,} | {r['wall_s']} | `{r['sha']}` | {r['beta_eff']} | {r['judge']} |")
    L.append("")
    L.append(f"Passing agents produced {len(shas)} distinct counts hash(es): " + (", ".join(f"`{x}`" for x in shas) or "none") + ".")
    md = "\n".join(L)
    (RUNS / "LEADERBOARD.md").write_text(md + "\n")
    (RUNS / "leaderboard.json").write_text(json.dumps(rows, indent=1))
    print(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task_dir", nargs="?")
    ap.add_argument("--agents", nargs="*", default=[])
    ap.add_argument("--attempts", type=int, default=2)
    ap.add_argument("--leaderboard", action="store_true")
    ap.add_argument("--task")
    a = ap.parse_args()
    if a.leaderboard:
        return leaderboard(a.task)
    for ag in a.agents:
        print(f"=== {ag}", flush=True)
        subprocess.run([sys.executable, "-m", "cassoulet_harness.orchestrate", a.task_dir, "--agent", ag, "--attempts", str(a.attempts)])
    leaderboard(json.loads((Path(a.task_dir) / "task.json").read_text())["id"])


if __name__ == "__main__":
    main()
