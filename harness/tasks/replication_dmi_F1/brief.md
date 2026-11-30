# Brief: replicate an archived validation scan

**Question.** Does the released CASSOULET package reproduce the archived DMI 5-ring validation scan of the
36-insert porous phantom, frame F1, exactly?

**Inputs.** `reference/` holds the archived inputs of that study: template inputs (activity, attenuation,
grid), the attenuation used for data generation, the sampled LOR codes, the reconstruction plan and the frame
manifests. The archived *results* are not given to you; the harness holds them.

**Required.**
1. Re-simulate frame F1 with the archived LORs, count budget and Poisson seed.
2. Reconstruct it with BSREM using the settings used in the published validation for the DMI
   (see `docs/scanners.md` and `reference/recon_plan.json`).
3. Report the counts SHA-256, realised prompts, adjoint error, effective β and every setting with its source.

**Constraints.** Scanner `dmi_5r`. At most 4 GPU submissions. No questions to a human.
