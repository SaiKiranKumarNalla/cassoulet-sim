"""Agent adapters. Each runs one headless agent turn in the sandbox and returns a uniform record.

Spec strings:  vibe[:model]   claude[:model]   opencode:<provider/model>   (e.g. opencode:opencode/deepseek-v4.1-flash-free,
opencode:ollama/qwen2.5-coder:7b for a local model served by Ollama).
Every adapter gets the same prompt, the same tools (shell + file read/write in the sandbox only), the same
limits, and writes its raw output to the attempt directory.
"""

import json
import os
import subprocess
import time
from pathlib import Path


def _env(sb):
    return dict(os.environ, PATH=f"{Path(sb)/'bin'}:{os.environ['PATH']}")


HARNESS_DIR = Path(__file__).resolve().parents[1]


def _isolate(cmd, sb):
    """macOS: run the agent under sandbox-exec so it cannot READ other runs, hidden references or task files.

    Everything else (its own install, network, the sandbox) stays allowed. Children (cph, shells) inherit it.
    Disable with CPH_NO_FS_SANDBOX=1 (recorded in the run's command.json).
    """
    import sys

    if sys.platform != "darwin" or os.environ.get("CPH_NO_FS_SANDBOX"):
        return cmd
    runs_root = Path(sb).resolve().parents[1]
    own = Path(sb).resolve().parent
    profile = (
        "(version 1)(allow default)"
        f'(deny file-read* file-write* (subpath "{runs_root}"))'
        f'(allow file-read* file-write* (subpath "{own}"))'
        f'(deny file-read* (subpath "{own / "judge"}"))'
        f'(deny file-read* (literal "{own / "task.json"}") (literal "{own / "gates.json"}") (regex #"^{own}/provenance_"))'
        f'(deny file-read* (subpath "{HARNESS_DIR / "tasks"}"))'
    )
    return ["sandbox-exec", "-p", profile, *cmd]


def _run(cmd, sb, out, timeout, stdin_text=None):
    t0 = time.time()
    cmd = _isolate(cmd, sb)
    (out / "command.json").write_text(json.dumps(cmd))
    with open(out / "agent_stdout.txt", "w") as so, open(out / "agent_stderr.log", "w") as se:
        try:
            rc = subprocess.run(cmd, cwd=sb, env=_env(sb), stdout=so, stderr=se, timeout=timeout,
                                input=stdin_text, text=True if stdin_text else None,
                                stdin=None if stdin_text else subprocess.DEVNULL).returncode
            stop = "completed" if rc == 0 else f"exit_{rc}"
        except subprocess.TimeoutExpired:
            rc, stop = -9, "time_limit"
    return dict(returncode=rc, seconds=time.time() - t0, stop=stop)


# ---------------------------------------------------------------- Mistral Vibe
def vibe(sb, prompt, out, limits, model=None, resume=False):
    cmd = [os.environ.get("VIBE_BIN", "vibe"), "--workdir", str(sb), "--trust", "--auto-approve",
           "--prompt-file", str(prompt), "--output", "json", "--output-dir", str(out),
           "--max-price", str(limits.get("max_price_usd", 5)), "--time-limit", str(limits.get("time_limit_s", 3600)),
           "--max-turns", str(limits.get("max_turns", 150)), "--max-tokens", str(limits.get("max_tokens", 3_000_000))]
    for t in ("bash", "read_file", "write_file", "edit", "skill", "todo"):
        cmd += ["--enabled-tools", t]
    if model:
        cmd += ["--model", model]
    if resume:
        cmd.insert(1, "--continue")
    r = _run(cmd, sb, out, limits.get("time_limit_s", 3600) + 120)
    e = json.loads((out / "export.json").read_text()) if (out / "export.json").exists() else {}
    _write_trace(out, _vibe_trace(out / "session"))
    r.update(model=model or (e.get("config") or {}).get("active_model"), raw_export=e, **_vibe_usage(e))
    if e.get("stop_reason"):
        r["stop"] = e["stop_reason"]
    return r


def _write_trace(out, trace):
    """Normalised record of every tool call and its output (judge evidence)."""
    with open(out / "trace.jsonl", "w") as f:
        for t in trace:
            f.write(json.dumps(t, default=str) + "\n")


def _vibe_trace(sess):
    """Every tool call and its result from a Vibe session journal (journal/*.jsonl), in order."""
    calls, results, order = {}, {}, []

    def walk(o):
        if isinstance(o, dict):
            t = o.get("type")
            if t == "tool_call" and o.get("id") and o["id"] not in calls:
                try:
                    args = json.loads(o.get("arguments_json") or "{}")
                except json.JSONDecodeError:
                    args = o.get("arguments_json")
                calls[o["id"]] = dict(kind="call", id=o["id"], tool=o.get("name"), input=args)
                order.append(o["id"])
            elif t in ("tool_succeeded", "tool_failed") and o.get("call_id"):
                r = o.get("result") or {}
                body = r.get("structured_content") or r.get("content") or o.get("error")
                results[o["call_id"]] = dict(kind="result" if t == "tool_succeeded" else "error", id=o["call_id"],
                                             output=json.dumps(body, default=str)[:6000])
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    for f in sorted(Path(sess).glob("journal/*.jsonl")) if Path(sess).exists() else []:
        for line in f.read_text().splitlines():
            try:
                walk(json.loads(line))
            except json.JSONDecodeError:
                pass
    trace = []
    for cid in order:
        trace.append(calls[cid])
        if cid in results:
            trace.append(results[cid])
    return trace


def _find(d, *keys):
    """First numeric value under any of ``keys`` anywhere in a nested dict."""
    if isinstance(d, dict):
        for k, v in d.items():
            if k in keys and isinstance(v, (int, float)):
                return v
        for v in d.values():
            x = _find(v, *keys)
            if x is not None:
                return x
    elif isinstance(d, list):
        for v in d:
            x = _find(v, *keys)
            if x is not None:
                return x
    return None


def _vibe_usage(e):
    return dict(cost_usd=_find(e, "cost", "total_cost", "cost_usd", "price"),
                input_tokens=_find(e, "prompt_tokens", "input_tokens"),
                cached_input_tokens=_find(e, "cached_input_tokens", "cached_tokens", "cache_read_tokens"),
                output_tokens=_find(e, "completion_tokens", "output_tokens"),
                reasoning_tokens=_find(e, "reasoning_tokens"))


# ---------------------------------------------------------------- Claude Code
def claude(sb, prompt, out, limits, model=None, resume=False):
    cmd = [os.environ.get("CLAUDE_BIN", "claude"), "-p", "--output-format", "stream-json", "--verbose",
           "--max-budget-usd", str(limits.get("max_price_usd", 5)), "--max-turns", str(limits.get("max_turns", 150)),
           "--permission-mode", "acceptEdits", "--setting-sources", "project",
           "--allowedTools", "Bash", "Read", "Write", "Edit", "Glob", "Grep", "Skill",
           "--disallowedTools", "WebFetch", "WebSearch", "Agent"]
    if model:
        cmd += ["--model", model]
    if resume:
        cmd.append("--continue")
    r = _run(cmd, sb, out, limits.get("time_limit_s", 3600), stdin_text=Path(prompt).read_text())
    j, trace = {}, []
    for line in (out / "agent_stdout.txt").read_text().splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "result":
            j = ev
        for c in ((ev.get("message") or {}).get("content") or []) if isinstance((ev.get("message") or {}).get("content"), list) else []:
            if c.get("type") == "tool_use":
                trace.append(dict(kind="call", tool=c.get("name"), input=c.get("input")))
            elif c.get("type") == "tool_result":
                body = c.get("content")
                body = body if isinstance(body, str) else json.dumps(body)
                trace.append(dict(kind="result", output=body[:4000]))
    _write_trace(out, trace)
    u = j.get("usage") or {}
    r.update(model=model or next(iter(j.get("modelUsage") or {}), None), cost_usd=j.get("total_cost_usd"),
             input_tokens=(u.get("input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0) + (u.get("cache_creation_input_tokens") or 0),
             uncached_input_tokens=u.get("input_tokens"), cached_input_tokens=u.get("cache_read_input_tokens"),
             cache_write_tokens=u.get("cache_creation_input_tokens"),
             output_tokens=u.get("output_tokens"), turns=j.get("num_turns"), per_model=j.get("modelUsage"), raw_export=j)
    if j.get("subtype") and j["subtype"] != "success":
        r["stop"] = j["subtype"]
    return r


# ---------------------------------------------------------------- OpenCode (any provider, incl. free and local)
OPENCODE_CFG = {
    "$schema": "https://opencode.ai/config.json",
    "permission": {"edit": "allow", "bash": "allow", "webfetch": "deny", "external_directory": "deny"},
    "provider": {"ollama": {"npm": "@ai-sdk/openai-compatible", "name": "Ollama (local)",
                            "options": {"baseURL": "http://localhost:11434/v1"}, "models": {}}},
}


def opencode(sb, prompt, out, limits, model=None, resume=False):
    cfg = json.loads(json.dumps(OPENCODE_CFG))
    if model and model.startswith("ollama/"):
        cfg["provider"]["ollama"]["models"][model.split("/", 1)[1]] = {"name": model}
    (Path(sb) / "opencode.json").write_text(json.dumps(cfg, indent=1))
    cmd = [os.environ.get("OPENCODE_BIN", "opencode"), "run", "--format", "json", "--dir", str(sb), "-m", model]
    if resume:
        cmd.append("--continue")
    cmd.append(Path(prompt).read_text())
    r = _run(cmd, sb, out, limits.get("time_limit_s", 3600))
    trace = []
    cost = tin = tout = tcache = treason = 0.0
    steps = 0
    per_step = []
    for line in (out / "agent_stdout.txt").read_text().splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        part = ev.get("part") or {}
        if part.get("type") == "tool":
            st = part.get("state") or {}
            trace.append(dict(kind="call", tool=part.get("tool"), input=st.get("input")))
            trace.append(dict(kind="result", output=str(st.get("output", ""))[:4000]))
        if part.get("type") == "step-finish" or ev.get("type") == "step_finish":
            steps += 1
            cost += part.get("cost") or 0
            t = part.get("tokens") or {}
            c = (t.get("cache") or {}).get("read") or 0
            tin += (t.get("input") or 0) + c
            tcache += c
            tout += t.get("output") or 0
            treason += t.get("reasoning") or 0
            per_step.append(dict(input=t.get("input"), cache_read=c, output=t.get("output"), reasoning=t.get("reasoning"), cost=part.get("cost")))
    (out / "token_steps.json").write_text(json.dumps(per_step))
    _write_trace(out, trace)
    r.update(model=model, cost_usd=cost, input_tokens=int(tin), cached_input_tokens=int(tcache), output_tokens=int(tout),
             reasoning_tokens=int(treason), turns=steps)
    return r


ADAPTERS = dict(vibe=vibe, claude=claude, opencode=opencode)


def parse(spec):
    kind, _, model = spec.partition(":")
    if kind not in ADAPTERS:
        raise ValueError(f"agent must be one of {list(ADAPTERS)}")
    return kind, (model or None)


def run_agent(spec, sb, prompt, out, limits, resume=False):
    kind, model = parse(spec)
    r = ADAPTERS[kind](sb, prompt, out, limits, model=model, resume=resume)
    r["agent"] = kind
    r.pop("raw_export", None)
    r["total_tokens"] = (r.get("input_tokens") or 0) + (r.get("output_tokens") or 0)
    if r["total_tokens"] == 0:
        r["token_accounting"] = "not reported by agent CLI"
    (out / "agent_record.json").write_text(json.dumps(r, indent=1, default=str))
    return r
