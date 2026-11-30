# Study harness

`harness/` runs a simulation study end to end with an autonomous coding agent and grades it without a human in the
loop. The harness owns the task, the tools, the limits and the verdict; the agent is interchangeable.

| Part | Owner |
|---|---|
| Brief, sandbox, read-only inputs and docs | harness |
| `cph`: the only path to the simulator and GPU (`schema`, `defaults`, `check`, `submit`, `wait`, `metrics`) | harness |
| Limits: GPU submissions, cost, wall time, turns, tokens | harness |
| Planning, spec, runs, analysis, `REPORT.md` | agent |
| Gates against hidden references, computed from raw GPU outputs | harness |
| Feedback on failed gates (gate id and name only), up to N attempts | harness |
| LLM judge of the report (Claude Opus 5.5 by default, Gemini optional) | harness |

## Agents

`--agent vibe[:model]`, `claude[:model]`, `opencode:<provider/model>` (including free and local Ollama models).
Each gets the same prompt, tools and limits.

## GPU

`CASSOULET_GPU=local:cuda` or `colab:<session>`. Another provider needs three functions: submit, poll, fetch.

## Tasks

| Kind | What the agent must do | Hidden truth |
|---|---|---|
| `replication` | recover archived settings from inputs and docs, reproduce the scan | counts SHA-256, β_eff, archived image and VOIs |
| `phantom` | turn a prose brief into a phantom and acquisition, run, report | intended design, recomputed metrics |
| `patient` | build activity and μ maps from a segmented case, insert lesions, run, report | assigned activities, lesion placement, recomputed metrics |

## Record

Every run folder keeps every prompt, the agent session journal and a normalised tool trace, every `cph` call with
its output, token ledger (input, cached, output, reasoning) and cost, GPU worker logs, specs, images, metrics,
SHA-256 of every sandbox file before and after, the git commit and tool versions, gate results per attempt, the
judge prompt and verdict, and `HARNESS_REPORT.md/.html`.

```bash
python -m cassoulet_harness.orchestrate harness/tasks/replication_dmi_F1 --agent vibe --attempts 2
python -m cassoulet_harness.bench harness/tasks/replication_dmi_F1 --agents vibe claude:sonnet opencode:opencode/deepseek-v4.1-flash-free
python -m cassoulet_harness.bench --leaderboard
```

Hidden references and run folders live outside the repository (default `~/Projects/cassoulet-harness-runs`).
Patient data never enter the repository.
