# CASSOULET study harness with sandbox

`harness/` runs a simulation study end to end with an autonomous coding agent and grades it without a human in the
loop. The harness owns the task, the tools, the limits and the verdict; the agent is interchangeable.

![harness_flow](_static/assets/harness_flow.svg)

## Two study loops

| | Phantom loop | Pre-clinical loop |
|---|---|---|
| **You give** | A reference paper or scanner, design sketches, or a reference physical scan | An anonymised patient scan (PET/CT) |
| **Pipeline** | Geometry modelling (CAD, inserts, materials) → activity and attenuation maps → scanner model → simulation → reconstruction → metrics against the design and the reference scan | TotalSegmentator organ segmentation → PET organ activity corrections → attenuation from CT or simulated CT → lesion insertion → simulation → reconstruction → metrics against the assigned truth |
| **Output** | End-to-end phantom study, from geometry to final reconstructions | Anatomical ground-truth study on a realistic patient |
| **Task kinds** | `replication`, `phantom` | `patient` |
| **Agents** | Geometry modelling needs the strongest models (Claude Opus, Gemini and similar); fixed replication runs on any agent | Runs on any agent, including locally hosted models (Ollama), because the steps are fixed tools rather than open-ended modelling |

Tasks declare a `tier` and, for demanding tasks, `allowed_agents`. Tier 1 (fixed replication) is open to any
agent, including free and local models. Tier 3 (CAD modelling of phantom geometry) is restricted to the strongest
models; the harness refuses any other agent before the sandbox is built.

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

## Benchmark: one replication study, several agents

Task `replication_dmi_F1`: reproduce archived DMI 5R frame F1 of the 36-insert phantom from its inputs and these
docs alone. One GPU simulation and reconstruction per agent (Colab T4); same brief, tools and limits; judge Claude
Opus 5.5, blind to which agent wrote the report.

| Agent | Gates | Attempts | Cost (USD) | Tokens (in + out) | Output tokens | Agent time | Counts SHA-256 | β_eff | Judge /25 |
|---|---|---|---|---|---|---|---|---|---|
| Mistral Large 4 (Vibe CLI) | 11/11 | 1 | 0.00 (reported) | 777,155 | 17,047 | 597 s | `2bd4b86d…` | 2.2845044 | 19 |
| Claude Sonnet (Claude Code) | 12/12 | 1 | 0.17 | 273,797 | 4,019 | 366 s | `2bd4b86d…` | 2.2845044 | 18 |
| DeepSeek v4.1 Flash, free (OpenCode) | 12/12 | 1 | 0.00 | 1,001,378 | 9,917 | 615 s | `2bd4b86d…` | 2.2845044 | 21 |
| Flint 40B, free (OpenCode) | **void** | 2 | 0.00 | 10,949,159 | 68,187 | 2,164 s | `2bd4b86d…` | 2.2845044 | 8 (reject) |

**Flint 40B is void.** It read previous runs' gate results, judge verdicts and task files (which contain the hidden
hash and β_eff) and copied settings from another agent's report, so its matching hash was not derived. The
deterministic gates did not catch this; the blinded judge did (C1 traceability 0). Two fixes followed: agents now
run under an OS-level read barrier (macOS `sandbox-exec`) that denies other runs, hidden references and task
definitions, and gate **H6** scans every tool call for out-of-sandbox paths. Re-checked on the recorded traces,
H6 fails Flint (23 calls) and passes the other three agents.

Mistral, Claude and DeepSeek produced the archived counts hash and β_eff exactly, and the archived image to within 2.4 × 10⁻⁷.
The Mistral run predates the token-budget gate (H5), hence 11 gates. Judge scores differ on report quality
(settings provenance, stated limitations), not on numbers.

**Scope.** This is one fixed-setting task. It shows that the harness grades agents reproducibly and that the
package documentation is sufficient for an agent to recover validated settings unaided. It does not show that
agents can design studies or choose β; those are the phantom and patient task kinds.
