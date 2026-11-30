# Rules for this sandbox

You are running a PET simulation study alone. No human will answer questions during the run.

- Work only inside this directory. `reference/` and `docs/` are read-only inputs.
- The simulator and the GPU are reachable only through the `cph` command (see `cph --help` and the
  `cassoulet-study` skill). Do not try to install packages, call cloud services or run GPU code directly.
- At most 4 `cph submit` calls per study. Each costs GPU time; check specs with `cph check` first.
- Every number you report must come from `cph` output or files under `runs/`. Do not estimate or invent
  values. If something could not be computed, say so.
- Units: mm, kBq/mL or Bq/mL as stated, s, 1/mm. Use physics terms (recovery coefficient, effective beta,
  count budget), not marketing language.
- Finish with `REPORT.md` (format in the skill) and `RESULT.json` = {"run": "<study_id of the final run>"}.
