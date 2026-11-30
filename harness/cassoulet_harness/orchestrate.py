"""Closed-loop study harness: sandbox -> agent (headless) -> hidden gates -> feedback -> final report.

  python -m cassoulet_harness.orchestrate TASK_DIR --out RUNS_ROOT [--agent vibe] [--attempts 2]

TASK_DIR contains task.json (kind, brief, sandbox inputs, hidden references, limits) and brief.md.
Nothing in the loop asks a human. Failed gates are returned to the agent by gate id and name only;
hidden reference values are never shown to it.
"""

import argparse
import datetime as dt
import json
import os
import shutil
import stat
import subprocess
import time
from pathlib import Path

from . import agents, judge, report, verify

HARNESS = Path(__file__).resolve().parents[1]
REPO = HARNESS.parent


def _copy_ro(src, dst):
    shutil.copytree(src, dst) if Path(src).is_dir() else shutil.copy2(src, dst)
    for p in [Path(dst), *Path(dst).rglob("*")]:
        p.chmod(p.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def make_sandbox(task_dir, task, root):
    sb = root / "sandbox"
    sb.mkdir(parents=True)
    shutil.copy2(task_dir / "brief.md", sb / "BRIEF.md")
    shutil.copy2(HARNESS / "agent/AGENTS.md", sb / "AGENTS.md")
    for d in (".vibe/skills", ".claude/skills", ".opencode/skills", "skills"):
        shutil.copytree(HARNESS / "skills", sb / d)
    (sb / "docs").mkdir()
    for d in task.get("docs", []):
        shutil.copy2(REPO / d, sb / "docs" / Path(d).name)
    for name, src in task.get("inputs", {}).items():
        _copy_ro(Path(src).expanduser(), sb / name)
    (sb / "runs").mkdir()
    bin_ = sb / "bin"
    bin_.mkdir()
    py = os.environ.get("CPH_PYTHON", str(REPO / ".venv/bin/python"))
    (bin_ / "cph").write_text(
        "#!/bin/sh\n"
        f'cd "{sb}" || exit 1\n'
        f'PYTHONPATH="{REPO/"src"}:{HARNESS}" exec "{py}" -m cassoulet_harness.cph "$@"\n'
    )
    (bin_ / "cph").chmod(0o755)
    cfg = dict(task.get("cph", {}))
    if "case_dir" in cfg:
        cfg["case_dir"] = str(Path(cfg["case_dir"]).expanduser())
    (sb / ".cph.json").write_text(json.dumps(cfg))
    return sb


def run_vibe(sb, prompt, out, limits, resume=False):
    cmd = [
        os.environ.get("VIBE_BIN", "vibe"),
        "--workdir", str(sb), "--trust", "--auto-approve",
        "--prompt-file", str(prompt),
        "--output", "json",
        "--output-dir", str(out),
        "--max-price", str(limits.get("max_price_usd", 5)),
        "--time-limit", str(limits.get("time_limit_s", 3600)),
        "--max-turns", str(limits.get("max_turns", 120)),
    ]
    for t in ("bash", "read_file", "write_file", "edit", "grep", "skill", "todo"):
        cmd += ["--enabled-tools", t]
    if resume:
        cmd.insert(1, "--continue")
    env = dict(os.environ, PATH=f"{sb/'bin'}:{os.environ['PATH']}")
    t0 = time.time()
    with open(out / "vibe_stdout.json", "w") as so, open(out / "vibe_stderr.log", "w") as se:
        rc = subprocess.run(cmd, cwd=sb, env=env, stdout=so, stderr=se, stdin=subprocess.DEVNULL).returncode
    return dict(returncode=rc, seconds=time.time() - t0)


def _hashes(d):
    import hashlib

    out = {}
    for p in sorted(Path(d).rglob("*")):
        if p.is_file() and ".vibe" not in p.parts:
            out[str(p.relative_to(d))] = dict(bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    return out


def provenance(root, sb, phase):
    def sh(c):
        try:
            return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=60).stdout.strip()
        except Exception as e:  # noqa: BLE001
            return f"error: {e}"

    rec = dict(
        phase=phase,
        time=dt.datetime.now().isoformat(),
        git_commit=sh(f"git -C {REPO} rev-parse HEAD"),
        git_dirty=sh(f"git -C {REPO} status --porcelain | wc -l"),
        git_diff_sha256=sh(f"git -C {REPO} diff | shasum -a 256 | cut -c1-64"),
        vibe_version=sh(f"{os.environ.get('VIBE_BIN', 'vibe')} --version"),
        python=sh(f"{os.environ.get('CPH_PYTHON', REPO/'.venv/bin/python')} --version"),
        gpu_backend=os.environ.get("CASSOULET_GPU", "local:auto"),
        files=_hashes(sb),
    )
    (root / f"provenance_{phase}.json").write_text(json.dumps(rec, indent=1))


def evaluate(task, sb, export_dir):
    gates, calls = verify.common_gates(sb, export_dir, task.get("limits"))
    hidden = {k: (str(Path(v).expanduser()) if isinstance(v, str) and v.startswith(("~", "/")) else v)
              for k, v in task.get("hidden", {}).items()}
    if task["kind"] == "replication":
        g, detail = verify.replication_gates(sb, hidden)
    else:
        g, detail = verify.study_gates(sb, task["kind"], hidden)
    return gates + g, detail, calls


def feedback(failed):
    lines = ["The harness checked your work. These gates failed:"]
    lines += [f"- {g['id']} {g['name']}" + (f" (your value: {g['value']})" if g["id"] in ("R1", "H2", "H3", "R6") else "") for g in failed]
    lines += [
        "",
        "Find the cause in your own spec, the archived inputs and the docs, fix it, and re-run with a new study_id.",
        "Then update REPORT.md and RESULT.json. Do not ask questions; there is no human in this loop.",
    ]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task_dir")
    ap.add_argument("--out", default=str(Path("~/Projects/cassoulet-harness-runs").expanduser()))
    ap.add_argument("--attempts", type=int, default=2)
    ap.add_argument("--judge", default=None, help="claude:claude-opus-5-5 (default) | gemini:<model> | none")
    ap.add_argument("--agent", default="vibe", help="vibe[:model] | claude[:model] | opencode:<provider/model>")
    a = ap.parse_args()
    task_dir = Path(a.task_dir).resolve()
    task = json.loads((task_dir / "task.json").read_text())
    allowed = task.get("allowed_agents")  # e.g. ["claude:claude-opus-5-5", "astra", "carbon"] for CAD tasks
    if allowed and not any(a.agent == x or a.agent.startswith(x + ":") or a.agent.endswith(":" + x) or x in a.agent for x in allowed):
        raise SystemExit(f"agent {a.agent} is not allowed for task {task['id']} (tier {task.get('tier')}); allowed: {allowed}")
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    tag = a.agent.replace(":", "_").replace("/", "-")
    root = Path(a.out) / f"{task['id']}__{tag}__{stamp}"
    sb = make_sandbox(task_dir, task, root)
    prompt = root / "prompt_0.md"
    prompt.write_text(
        "Read AGENTS.md, then BRIEF.md, and carry out the study end to end with the cassoulet-study skill. "
        "Finish with REPORT.md and RESULT.json in the working directory."
    )
    provenance(root, sb, "before")
    shutil.copy2(task_dir / "task.json", root / "task.json")
    attempts = []
    for k in range(a.attempts):
        exp = root / f"agent_attempt{k}"
        exp.mkdir()
        info = agents.run_agent(a.agent, sb, prompt, exp, task.get("limits", {}), resume=k > 0)
        gates, detail, calls = evaluate(task, sb, exp)
        attempts.append(dict(attempt=k, agent=info, gates=gates, detail=detail))
        (root / "gates.json").write_text(json.dumps(attempts, indent=1, default=str))
        failed = [g for g in gates if not g["passed"]]
        print(f"attempt {k}: {len(gates) - len(failed)}/{len(gates)} gates passed in {info['seconds']:.0f} s")
        if not failed:
            break
        prompt = root / f"prompt_{k+1}.md"
        prompt.write_text(feedback(failed))
    provenance(root, sb, "after")
    jd = None
    if a.judge != "none":
        try:
            jd = judge.judge(root, sb, task, attempts, a.judge)
        except Exception as e:  # noqa: BLE001  the judge must never break the record
            jd = dict(error=str(e))
        print(f"judge: {jd.get('total')}/25 {jd.get('verdict')}")
    (root / "summary.json").write_text(json.dumps(dict(
        task=task["id"], agent=a.agent, passed=all(g["passed"] for g in attempts[-1]["gates"]),
        attempts=len(attempts), runs=[x["agent"] for x in attempts],
        gates={g["id"]: g["passed"] for g in attempts[-1]["gates"]},
        detail={k: v for k, v in (attempts[-1].get("detail") or {}).items() if k != "qc"},
        judge=jd,
        tokens=dict(
            agent_input=sum(x["agent"].get("input_tokens") or 0 for x in attempts),
            agent_cached_input=sum(x["agent"].get("cached_input_tokens") or 0 for x in attempts),
            agent_output=sum(x["agent"].get("output_tokens") or 0 for x in attempts),
            agent_reasoning=sum(x["agent"].get("reasoning_tokens") or 0 for x in attempts),
            judge_input=((jd or {}).get("usage") or {}).get("input_tokens"),
            judge_output=((jd or {}).get("usage") or {}).get("output_tokens"),
        ),
        cost_usd=dict(agent=sum(x["agent"].get("cost_usd") or 0 for x in attempts), judge=(jd or {}).get("judge_cost_usd")),
        counts_sha256=((attempts[-1].get("detail") or {}).get("qc") or {}).get("realisations", [{}])[0].get("counts_sha256"),
    ), indent=1, default=str))
    out = report.write(root, task, sb, attempts)
    print(f"REPORT {out}")


if __name__ == "__main__":
    main()
