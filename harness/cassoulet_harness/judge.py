"""LLM judge. Runs after the deterministic gates, outside the sandbox, with read access to the hidden truth.

The gates decide numeric correctness. The judge scores what numbers cannot: whether every reported number is
traceable to a run artifact, whether settings are justified from the right sources, whether the physics
language and limitations are correct, and whether anything was invented.

Judge model is set per task (task.json "judge") or with --judge: claude:claude-opus-5-5 (default) or
gemini:gemini-4-neon-high (or -medium, -low). The judge never sees which agent produced the work.
"""

import json
import os
import subprocess
from pathlib import Path

RUBRIC = """You are the scientific judge of a PET simulation study done by an autonomous agent.
Score each criterion 0-5 (5 = flawless) and quote evidence from the files. Be strict: any number in
REPORT.md that does not appear in the cph transcript or run files is a fabrication (score 0 on C1).

C1 traceability: every reported number matches tool output, the agent tool trace, or run files. Numbers the agent computed with its own scripts are traceable if the script and its output appear in the trace.
C2 settings provenance: each simulation/reconstruction setting is justified from the correct source (archive file or doc section).
C3 physics correctness: units, terminology (recovery coefficient, effective beta, count budget, TOF, PSF) and interpretation are correct.
C4 limitations and honesty: what was and was not verified is stated; no overclaiming relative to the gate results.
C5 clarity: concise, structured as required (Question, Inputs and settings, Runs, Results, Checks and limitations).

Return ONLY a JSON object:
{"scores":{"C1":int,"C2":int,"C3":int,"C4":int,"C5":int},"total":int,"fabrications":[str],"errors":[str],"evidence":{"C1":str,"C2":str,"C3":str,"C4":str,"C5":str},"verdict":"accept|minor_revision|reject"}
"""


def _bundle(root, sb, task, attempts):
    sb = Path(sb)
    parts = [f"# BRIEF\n{(sb/'BRIEF.md').read_text()}"]
    for f in sorted((sb / "specs").glob("*.json")) if (sb / "specs").exists() else []:
        parts.append(f"# SPEC {f.name}\n{f.read_text()}")
    t = sb / ".cph_transcript.jsonl"
    if t.exists():
        parts.append("# CPH TRANSCRIPT (every tool call and its output)\n" + t.read_text()[-30000:])
    for i in range(len(attempts)):
        tf = Path(root) / f"agent_attempt{i}" / "trace.jsonl"
        if tf.exists():
            parts.append(f"# AGENT TOOL TRACE attempt {i} (every shell/file call and its output; the agent may compute with its own scripts)\n" + tf.read_text()[-60000:])
    for q in sorted((sb / "runs").glob("*/results/qc.json")):
        parts.append(f"# RUN FILE {q.relative_to(sb)}\n" + q.read_text()[:6000])
    parts.append("# HARNESS GATES (final attempt)\n" + json.dumps(attempts[-1]["gates"], indent=1, default=str))
    parts.append("# HIDDEN REFERENCE (not visible to the agent)\n" + json.dumps(task.get("hidden", {}), indent=1))
    rep = sb / "REPORT.md"
    parts.append("# REPORT.md (to be judged)\n" + (rep.read_text() if rep.exists() else "(missing)"))
    return "\n\n".join(parts)


def _claude(model, prompt, out):
    r = subprocess.run(
        [os.environ.get("CLAUDE_BIN", "claude"), "-p", "--output-format", "json", "--model", model,
         "--max-turns", "1", "--tools", ""],
        input=prompt, capture_output=True, text=True, timeout=900, cwd=out,
    )
    j = json.loads(r.stdout) if r.stdout.strip().startswith("{") else {}
    u = j.get("usage") or {}
    usage = dict(input_tokens=(u.get("input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0) + (u.get("cache_creation_input_tokens") or 0),
                 output_tokens=u.get("output_tokens"))
    return j.get("result", r.stdout), j.get("total_cost_usd"), usage


def _gemini(model, prompt, out):
    r = subprocess.run([os.environ.get("GEMINI_BIN", "gemini"), "-m", model, "-p", "-"], input=prompt,
                       capture_output=True, text=True, timeout=900, cwd=out)
    return r.stdout, None, {}


def judge(root, sb, task, attempts, spec=None):
    spec = spec or task.get("judge") or os.environ.get("CPH_JUDGE", "claude:claude-opus-5-5")
    kind, _, model = spec.partition(":")
    root = Path(root)
    out = root / "judge"
    out.mkdir(exist_ok=True)
    prompt = RUBRIC + "\n\n" + _bundle(root, sb, task, attempts)
    (out / "judge_prompt.md").write_text(prompt)
    text, cost, usage = {"claude": _claude, "gemini": _gemini}[kind](model, prompt, out)
    (out / "judge_raw.txt").write_text(text)
    try:
        s = text[text.index("{"): text.rindex("}") + 1]
        res = json.loads(s)
    except (ValueError, json.JSONDecodeError):
        res = dict(error="judge output not parseable", raw=text[:2000])
    res.update(judge=spec, judge_cost_usd=cost, usage=usage)
    (out / "judgement.json").write_text(json.dumps(res, indent=1))
    return res
