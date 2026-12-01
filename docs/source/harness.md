# CASSOULET study harness with sandbox

> **Status: under benchmarking.** The harness and the phantom replication benchmark (below) are released. The
> paper-based phantom study and the pre-clinical study are being benchmarked with repeated runs per agent; results
> and statistics (pass rate with confidence interval, spread across runs) will be added when complete.

`harness/` runs a simulation study end to end with an autonomous coding agent and grades it without a human in the
loop. The harness owns the task, the tools, the limits and the verdict; the agent is interchangeable.

## Two harnesses

The harness has two loops. Both run inside the same sandbox and are graded the same way; they differ in what you
give and in which agents can do the work.

![Two harness loops inside one sandbox](_static/assets/harness_loops.svg)

### Phantom harness

**You give** one of: a reference paper describing a phantom, a scanner with design sketches, or a reference physical
scan of the phantom.

**The agent runs the study end to end:** phantom geometry (CAD of the body, inserts and materials) → activity and
attenuation (μ or CT) maps → scanner model and acquisition (counts, duration, frames) → simulation →
reconstruction → metrics (recovery, noise, contrast) → `REPORT.md`.

**Checked against** the intended design (recomputed metrics) and, when a reference scan is given, the measured
image.

**Agents.** Geometry modelling is open-ended and needs the strongest models: Claude Opus, GPT Astra, Gemini Neon.
The entry-level task, `replication`, gives the geometry and archived inputs and asks for an exact reproduction; it
runs on any agent and is the benchmark below.

### Pre-clinical harness

**You give** an anonymised patient PET/CT and a lesion brief (number, sites, size, uptake).

**The agent runs fixed tools:** TotalSegmentator organ segmentation → PET organ corrections (organ activity from the
measured PET, synthetic or excluded structures handled) → attenuation from the CT on the PET grid, or a simulated CT
([CT simulation](ct_simulation.md)) → lesion insertion with known uptake → simulation → reconstruction → organ and
lesion metrics → `REPORT.md`.

**Checked against** the assigned organ activities, lesion placement and recomputed metrics.

**Agents.** Any agent, including locally hosted models (Ollama): every step is a fixed tool, so no open-ended
modelling is needed. Patient data stay on the local machine and never enter the repository.

### Task tiers

Tasks declare a `tier` and, for demanding tasks, `allowed_agents`; the harness refuses any other agent before the
sandbox is built.

| Tier | Task | Loop | Agents |
|---|---|---|---|
| 1 | `replication`: reproduce an archived scan from given geometry and inputs | Phantom | Any, including free and local models |
| 2 | `patient`: build a pre-clinical study from an anonymised scan | Pre-clinical | Any, including local models |
| 3 | `phantom`: model the geometry from a paper, sketches or a reference scan, then run the study | Phantom | Strongest models only (Claude Opus, GPT Astra, Gemini Neon) |

## What the agent is given

Only the tool and documentation, never the workflow:

- `BRIEF.md`: the question, the inputs, the deliverables and the constraints. It does not list steps.
- `AGENTS.md`: sandbox rules (stay in the workspace, use only `cph`, submission limit, report only numbers from
  tool output).
- The `cph` tool and its reference (what each command does, not when to use it).
- `docs/`: the package documentation.

How to plan the study, which settings to choose and how to justify them is the agent's job. The first replication
benchmark below was run with an earlier, guided version that listed the workflow steps; it is being re-run
without them.

## The sandbox

Each run gets a fresh workspace. The agent can read the brief, the read-only inputs and the docs, and can reach the
simulator and GPU only through `cph`. On macOS the agent process runs under an operating-system read barrier
(`sandbox-exec`) that denies other runs, hidden references and task definitions. Gate **H6** also scans every
recorded tool call for paths outside the workspace, so a leak fails the run even where the barrier is unavailable.
The barrier was added after an agent copied answers from another run (see the benchmark below).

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

`--agent vibe[:model]`, `claude[:model]`, `opencode:<provider/model>`. OpenCode reaches OpenAI (GPT Astra), Google
(Gemini Neon), free models and local Ollama models.
Each gets the same prompt, tools and limits.

## GPU

`CASSOULET_GPU=local:cuda`, `colab:<session>` or `modal[:<gpu>]` (Modal serverless GPU, default T4; setup in
`harness/cassoulet_harness/modal_app.py`). Another provider needs three functions: submit, poll, fetch.

## Tasks

| Kind | What the agent must do | Hidden truth |
|---|---|---|
| `replication` | recover archived settings from inputs and docs, reproduce the scan | counts SHA-256, β_eff, archived image and VOIs |
| `phantom` | model the phantom from a reference paper, sketches or a reference physical scan; set up the acquisition, run, report | intended design, recomputed metrics, reference scan when given |
| `patient` | from an anonymised PET/CT: TotalSegmentator, PET organ corrections, μ from CT, lesion insertion, run, report | assigned activities, lesion placement, recomputed metrics |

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
agents can design phantoms or patient studies; those are the tier 3 `phantom` and tier 2 `patient` tasks.
