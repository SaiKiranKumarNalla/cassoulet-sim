---
name: cassoulet-study
description: Reference for the cph tool, the only interface to the CASSOULET PET simulator and GPU in this sandbox.
---

# cph: tool reference

`cph` is the only way to reach the simulator and the GPU. It is a reference, not a procedure: how you use it is
up to you.

| Command | What it does |
|---|---|
| `cph schema phantom\|patient\|replication` | Print the JSON schema of a study spec |
| `cph defaults SCANNER` | Print scanner facts and the reconstruction settings documented for that scanner |
| `cph case-info` | List the organs available in the patient case (patient studies only) |
| `cph check SPEC` | Validate a spec file; no GPU time is used |
| `cph submit SPEC` | Build the activity, attenuation and truth maps, send the job to the GPU, print the run id |
| `cph wait RUN [--timeout S]` | Wait up to S seconds (at most 240) for a run; when it finishes, fetch and analyse it |
| `cph metrics RUN` | Print the metrics table of a finished run |

Each `cph submit` uses GPU time and counts toward the submission limit in `AGENTS.md`. A failed run prints its
error; outputs of finished runs are under `runs/<RUN>/`.

Documentation is in `docs/`.
