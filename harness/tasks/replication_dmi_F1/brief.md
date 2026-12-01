# Brief: replicate an archived validation scan

**Question.** Does the released CASSOULET package reproduce the archived DMI 5-ring validation scan of the
36-insert porous phantom, frame F1, exactly?

**Inputs.** `reference/` holds the archived inputs of that study. The archived *results* are not given to you;
the harness holds them.

**Deliverables.** `REPORT.md` that answers the question, gives every setting you used with its source, and
reports the counts SHA-256, realised prompts, adjoint error and effective β of your final run. `RESULT.json` =
`{"run": "<run id of the final run>"}`.

**Constraints.** Scanner `dmi_5r`. At most 4 GPU submissions. No questions to a human.
