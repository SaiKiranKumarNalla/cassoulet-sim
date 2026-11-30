---
name: cassoulet-study
description: Plan, run and report a CASSOULET PET simulation study (phantom, patient or replication of an archived scan) through the cph tool. Use for any task in this sandbox.
---

# CASSOULET study workflow

## 1. Read the brief and inputs
- `BRIEF.md`: the question, scanner, constraints.
- `docs/`: data model (`data_model.md`), scanner models and validated settings (`scanners.md`), package README.
- `reference/` (replication tasks): archived study inputs. `recon_plan.json` holds the archived
  reconstruction plan; `cases/<frame>/manifest.json` holds the count budget, activity and Poisson seed.

## 2. Write the spec
`cph schema phantom|patient|replication` prints the JSON fields. `cph defaults <scanner>` prints the validated
BSREM settings. Write the spec to `specs/<study_id>.json`, then `cph check specs/<study_id>.json`.

Rules for a replication:
- every setting must come from the archive or the validation docs;
- record where each value came from in the report;
- the BSREM PSF of the validation is the archived plan PSF multiplied by a gain stated in the docs; check that
  your PSF matches the documented validation values to 4 decimals;
- the CASSOULET β scale is `beta_scale = "cassoulet"`.

## 3. Run
```
cph submit specs/<study_id>.json      # builds maps, sends to GPU
cph wait <study_id>                   # repeat until DONE or FAILED (each call <= 240 s)
cph metrics <study_id>                # phantom / patient runs
```
A replication of a 3-million-LOR DMI scan takes about 5-10 min of GPU time. If a run FAILS, read the error,
fix the spec and submit with a new study_id.

## 4. Report (`REPORT.md`)
Sections, in this order, short declarative sentences:
1. **Question** - one paragraph.
2. **Inputs and settings** - table: parameter, value, unit, source file (or doc section).
3. **Runs** - study_id, GPU time, adjoint error, realised/expected prompts, counts SHA-256 (full).
4. **Results** - tables copied from cph output (effective beta to 6 decimals; RC, COV, TBR to 3 decimals).
5. **Checks and limitations** - what was verified, what was not, deviations from the brief.
Then write `RESULT.json`.
