# Reproduction of an archived validation scan

**Test.** Re-simulate and reconstruct one archived validation scan with the packaged code, then compare
with the archived output. The scan is the GE Discovery MI 5-ring, porous phantom frame F1, 207.6 M prompts,
3 M sampled LORs, a 256×256×89 grid and 40 BSREM passes.

**Hardware.** Google Colab NVIDIA T4. Environment: CUDA 12.9, CuPy 13.6.0, parallelproj 1.10.2,
PyTorch 2.14.1 (cu126).

```bash
python scripts/reproduce_reference_scan.py --ref <study>/execution/dmi \
    --results <study>/execution/downloaded/results/dmi/F1 --frame F1 --scanner dmi_5r \
    --device cuda --out repro_F1
```

## Result

| Run | Counts SHA-256 identical | Mean image difference | Largest VOI-mean difference (43 VOIs) |
|---|---|---|---|
| **CuPy (reference backend), archived seed** | **yes** | 2.4 × 10⁻⁷ | 2.3 × 10⁻⁷ |
| PyTorch, archived seed | no (different RNG) | 0.110 | 0.071 |
| CuPy, *different* seed (Poisson noise floor) | no | 0.109 | 0.075 |

- **The CuPy backend reproduces the archived scan exactly.** The 207,658,461 simulated prompts match
  bit-for-bit (SHA-256 `2bd4b86d…c4e4`). The reconstruction agrees to float32 rounding.
  - The adjoint test passes at 1.2 × 10⁻⁸.
  - The simulation takes 65 s and the full run about 5 min.
- **The PyTorch backend is statistically equivalent.** Its deterministic parts agree with CuPy to about
  4 × 10⁻⁸:
  - expected background (scatter + randoms) sum: 92,993,799 vs 92,993,803;
  - attenuation × normalisation weights: 30,028,541.6 vs 30,028,540.5.

  Its noisy images differ from the reference by the same amount as a second CuPy noise realisation does.
  That difference is the Poisson noise floor, not a model difference.

## What this does and does not show

It shows that the released package is the code that produced the validation results. It is not a new validation
against measurements.

## The same reproduction by an autonomous agent

The [study harness](../harness.md) gave this task to Mistral Large 4 (Vibe CLI, headless) with only the archived
inputs and these docs. It found every setting itself, ran one GPU job and passed all 11 hidden gates: identical
counts SHA-256, β_eff 2.284504, image difference 2.4 × 10⁻⁷, largest VOI-mean difference 1.6 × 10⁻⁷.

```{figure} ../_static/evidence/reproduction/repro_slices.png
:width: 100%

Truth, archived reconstruction, the agent's reconstruction and their difference (own scale; max 0.011 Bq/mL).
```

```{figure} ../_static/evidence/reproduction/repro_profile.png
:width: 100%

Line profile across three inserts: the archived and reproduced curves coincide.
```
