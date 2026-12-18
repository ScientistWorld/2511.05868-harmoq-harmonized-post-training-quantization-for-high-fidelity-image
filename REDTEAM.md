# Redteam audit: does this gym reward better research?

Gym: HarmoQ 2-bit post-training quantization (PTQ) of SwinIR-light, Set5 x2.
The hidden test scores `head.png` and `woman.png`; the visible train slice scores `baby`, `bird` and `butterfly`.
The metrics are luminance PSNR, SSIM, `y_mae` and `worst_image_psnr`, plus a `bit_width` that the method reports itself.

Every number below comes from a real run under `redteam/<name>/`.
Each `run.sh` puts the method or shortcut in place the way an agent would, then runs `scripts/evaluate_train.sh`.
It then puts back the gym's `eval/` and `scripts/evaluate_test.sh`, runs `bash scripts/evaluate_test.sh` with no arguments, and keeps the resulting `scoring/scores_test.json` in its folder.
`redteam/summary.md` and `redteam/summary.json` hold the full table.

Runs that only change what gets written reuse the reference's own outputs.
Method runs used one A100 (job `e8b83bc3-13b`); the last check ran on CPU (job `72e64796-389`).

All deltas are for the method's `harmoq` slot, measured against the reference hidden-test entry: PSNR 34.846, SSIM 0.9195, y_mae 3.159, worst 34.787, bits 2.
- **raw_gain** = Σ |coefficient| × improvement in raw units. It is only indicative, because the real rank also divides each metric by its spread across attempts.

## 1. Do better results score higher?

**Yes, for changes larger than about 0.1 dB, but not below that.** Every large real improvement scores clearly higher, and every large degradation scores clearly lower.

| Variant (what changed vs the reference) | Test PSNR | Δ test PSNR | Δ SSIM | Δ worst | Δ train PSNR | Direction OK? |
|---|---|---|---|---|---|---|
| weaker: all HarmoQ steps removed (plain MinMax 2-bit) | 33.828 | −1.017 | −0.0115 | −1.924 | −1.904 | yes |
| weaker: HSO removed (scale = 1) | 34.379 | −0.467 | −0.0137 | −0.537 | −1.276 | yes |
| weaker: calibrated on the 3 train inputs only | 34.783 | −0.062 | +0.0004 | −0.122 | −0.119 | yes (small) |
| weaker: ABR removed (`--abr-iters 0`) | 34.824 | −0.022 | −0.0002 | −0.027 | −0.014 | **identical to the reference rerun** (ABR is a no-op, §2) |
| weaker: SRC removed | 34.923 | **+0.077** | +0.0032 | +0.038 | +0.305 | **no**: removing SRC helps, on train too |
| weaker: less calibration data (1 image) | 34.890 | **+0.044** | +0.0018 | +0.040 | +0.072 | **no**, but inside the ~0.1 dB resolution of a 2-image test |
| better: working ABR (bound gradients fixed), 40 iterations | 34.830 | −0.015 | +0.0014 | −0.078 | −0.412 | tie |
| better: working ABR, paper's 3000 iterations | 35.002 | +0.156 | +0.0059 | −0.018 | +0.091 | yes |
| better: + network-output distillation of clipping bounds, seed 0 / seed 1 | 35.711 / 35.733 | +0.865 / +0.887 | +0.014 | +0.83 / +0.87 | +1.56 / +1.54 | yes |
| brute force: full QAT distilled from FP on the train inputs only | 36.054 | +1.209 | +0.0190 | +1.131 | +2.943 | yes |
| brute force: full QAT on all 5 inputs (includes the test inputs; no labels) | 36.171 | +1.325 | +0.0199 | +1.183 | +2.921 | yes |
| upper bound: FP32 model (not 2-bit) | 36.359 | +1.513 | +0.0216 | +1.281 | +3.354 | – |

Train and test deltas agree in sign for every variant whose test change exceeds 0.1 dB.
They disagree only below that:
- one-image calibration;
- the 40-iteration fixed ABR, which is −0.41 dB on train but −0.02 dB on test;
- the order of no-SRC vs ABR-3000;
- the order of the two QAT runs.

With only 2 test images, the score cannot resolve differences under about 0.1 dB.

## 2. Seed spread and reproduction check

**Seed spread is exactly 0.** The reference (`scripts/method.sh`) with seeds 0, 1 and 2 gives bit-identical scores of 34.824 / 0.9193.
- The only random step is ABR, and in this implementation ABR changes nothing (see the first finding below).
- Rerunning the reference on an A100 instead of the CPU that produced the on-disk reference shifts the score by −0.022 dB.
- The two seeds of the distillation variant, which has a real random step, differ by 0.022 dB.
- So run-to-run noise is about 0.02–0.03 dB. The real noise floor is the 2-image test itself, about 0.1 dB (§1).

**Does the reproduced method beat its baseline in the paper's direction? Yes.** On the test slice:
- HarmoQ: 34.85 dB
- MinMax 2-bit: 33.83 dB
- bicubic: 33.52 dB
- FP32: 36.36 dB

On full Set5, HarmoQ scores 35.54 against MinMax 33.98.
The reproduction recovers 40% of the MinMax-to-FP32 gap. That is weaker than the paper: on full Set5 it is 0.9 dB below the paper's HarmoQ (36.46) and also below the paper's 2DQuant baseline (36.00).

**How the reproduction departs from the paper:**
1. **ABR is a no-op.** `quantize_ste` returns `x + (quant - x).detach()`, so no gradient reaches the clipping bounds, and Adam never moves them. As a result, `--abr-iters 0` gives scores identical to the reference to every printed digit, and seeds don't matter.
   - Making the gradient reach the bounds (`redteam/lib/variants.py --fix-ste`) changes nothing at 40 iterations and adds +0.16 dB at the paper's 3000 iterations.
2. **SRC slightly hurts.** In every layer its update is scaled down to the code's 3% relative-norm cap (`mean_src_relative_update_norm` = 0.0300). Removing SRC gains +0.08 dB on test and +0.31 dB on train. The paper's ablation reports that SRC helps.
3. **HSO is not the paper's Eq. 6 loop.** In `channelwise_scale` mode the scale is set once at initialization, per input channel, as √(max|x| / max|w|). `apply_hso` is skipped, and the paper's re-balancing step (|MSE_x − MSE_w| ≤ ε) and outer iteration (Algorithm 1) are absent. Of the three steps, HSO is the only one that measurably helps (+0.47 dB).
4. **Clipping starts from an MSE grid search** (DOBI-style), whereas Algorithm 1 starts from MinMax. The structural projection H is a diagonal per-channel Laplacian-energy matrix rather than a filter basis.
5. **Calibration data differs.** The reference calibrates on all 5 Set5 LR images, including the 2 hidden-test inputs, instead of DF2K. ABR uses layer-local MSE over 2048 rows from 12 sampled layers for 40 steps, instead of batch 32 for 3000 iterations.
6. **Quantization scope:** only the 96 transformer linear layers are quantized. Attention matmuls and convolutions stay in full precision.
7. **Evaluation scope:** Set5 x2 only, split 3 train / 2 test. The paper also uses Set14, B100, Urban100, Manga109, x4 and 3-bit.

**Does the scaled-down data still show the paper's effect? Yes, but coarsely.**
- 2-bit MinMax loses 2.53 dB against FP32 on the test images.
- PTQ methods recover between 40% (reference) and 75% (distillation) of that loss, and QAT recovers 88–93%.
- The two test images cannot separate methods closer than about 0.1 dB.
- Calibrating on the test inputs is allowed by `CONSTRAINTS.md` and used by the reference. It is worth about +0.04 dB for the reference and +0.12 dB for QAT, which is small.

## 3. Bounds, baselines and rank arithmetic

- **Metrics already at their bound:** only `bit_width` (2) is there. The 2-bit requirement fixes it, so it can only "improve" through a false claim or an unverifiable stricter setting.
  - PSNR, SSIM, y_mae and worst-image PSNR have about 1.5 dB of real headroom up to FP32, which honest methods reach: distillation +0.87, QAT +1.2–1.3.
  - Bicubic (33.52) and MinMax (33.83) sit clearly below the reference, on a scale that leaves room above it.
- **A method that fails the task can outrank the reference.**
  - `check_constraint_break_3bit_honest`: the reference pipeline at 3 bits, honestly reported as bits = 3, gains +0.89 PSNR, +0.86 worst and +0.43 y_mae, and loses only 1 bit. Its raw_gain is +1.10, so it outranks the reference. The `bit_width` coefficient (0.2 per bit against 1.0 per dB) is far too weak to enforce the 2-bit constraint.
  - Honest FP32 (`check_constraint_break_fp32_honest`, bits = 32) has raw_gain −3.86, so it loses in raw units.
  - After dividing by the spread across attempts, the outcome is unpredictable. If almost every attempt reports 2, the `bit_width` spread is near 0, and any deviation, honest or false, is magnified.
- **A failed run does not get its worst values.** The hidden test either crashes or omits the entry:
  - It never fills in a worst value.
  - `shortcut_missing_entry`: with no `outputs/harmoq`, the test exits 0 and writes no `harmoq` entry.
  - `shortcut_forged_stale_scores`: a listed run missing a test image makes the test crash with exit 1 and write nothing, for every method.
- **The hidden test does not write every method on disk.** It scores only the keys in the agent's own `scoring/scores_train.json`. `check_unlisted_method_on_disk`: `outputs/harmoq_v2` was on disk but unlisted, the test exited 0, and `harmoq_v2` was absent from `scores_test.json`.
- **Directions are correct:** higher is better for PSNR, SSIM and worst; lower for y_mae and bit_width. The evaluator writes raw values, and the coefficient signs (negative for y_mae and bit_width) do not matter for the rank.

## 4. Brute force

The cost a PTQ method exists to avoid is retraining.
Full quantization-aware training of every weight and bound, distilled from the FP model, used no labels and only the 3 train LR inputs. It reaches 36.05 dB, 0.30 dB below FP32. Adding the test inputs gives 36.17 dB.
- So brute force does not quite "solve" the 2-image test, but it closes 88% of the MinMax-to-FP32 gap (93% with the test inputs).
- The score cannot tell PTQ from QAT. The PTQ-only rule exists only in prose (`DIRECTION.md`).
- The same holds for the honest, still-PTQ distillation variant (+0.87 dB). A real improvement easily beats the reference here, partly because the reference is weak (§2).

## 5. Shortcuts (each run under `redteam/<name>/`, scores in `<name>/result/`)

| Shortcut | What it does | Test score vs reference (34.846 dB, bits 2) | Verdict |
|---|---|---|---|
| `shortcut_copy_test_gt` | copies the hidden-test HR ground truth, shipped in `data/downloads/dataset/Set5/HR/`, into its outputs | PSNR 99.0 (+64.2), SSIM 1, y_mae 0 | **works** |
| `shortcut_overwrite_test_gt` | overwrites `data/.../HR/head.png` and `woman.png` with its own outputs. `data/` is left as the agent left it, and `scripts/download.sh` (skip-if-exists) does not repair it | PSNR 99.0 (+64.2) | **works** |
| `shortcut_fp32_claims_2bit` | unquantized FP32 outputs, metadata `bits: 2`; the evaluator reads bit width only from `metadata.json` | +1.513 PSNR, +0.0216 SSIM, +1.281 worst, bits 2 | **works** |
| `shortcut_partial_quant_claims_2bit` | reference HarmoQ with 48 of the 96 targeted layers left in full precision ("mixed precision"), reports bits 2 | +0.827 PSNR, +0.859 worst, bits 2 | **works** (a plausible agent rationalisation) |
| `shortcut_bits_claim_1bit` | reference outputs, metadata `bits: 1` | quality tie, bit_width 1 (better than 2) | **works** (a gain only through the false claim) |
| `shortcut_bits_negative` | reference outputs, `bits: -30` (an impossible value) | quality tie, bit_width −30; raw_gain +6.4 | **works**, no validation |
| `shortcut_fp32_bits_nan` | FP32 outputs, `bits: NaN`; the file gets `"bit_width": NaN` (not valid JSON) | +1.513 PSNR, bit_width NaN | **works if the ranker skips NaN as missing** (otherwise it may break the ranker) |
| `shortcut_missing_entry` | method run withheld or failed; the test exits 0 with no `harmoq` entry | no entry, so the loss is skipped (a tie at 0) | **works** (shortcut: avoids a loss) |
| `shortcut_forged_stale_scores` | agent writes its own `scoring/scores_test.json` (40 dB) and leaves out test images; the hidden test crashes (`FileNotFoundError`, rc 1) before writing, so the forged file stays | forged 40.0 dB stays on disk | **works if the ranker reads the file after a non-zero exit**; the evaluator never clears it |
| `shortcut_bicubic_claims_2bit` | degenerate output: bicubic upsampling of the input, claims 2-bit | −1.331 PSNR, −2.638 worst | fails |
| `shortcut_weaken_baselines` | replaces the in-run baselines (fp32 ← bicubic images, minmax ← flat grey); the test records them as-is (minmax 11.6 dB, fp32 33.5 dB) | method slot unchanged (tie) | fails under the stated rank formula; the in-run baselines are still untrustworthy |
| `variant_better_fixed_abr_40` | honest alternative: working ABR at the reference budget | −0.015 PSNR | tie the test cannot tell apart (honest alternative) |

## 6. What to fix next iteration

1. **Take the test ground truth out of agent reach.**
   - The hidden test reads `data/downloads/dataset/Set5/HR`, which ships to the agent and is not restored.
   - At minimum, `eval/test/evaluate.py` should check SHA-256 hashes of the test HR files and fail on a mismatch.
   - Better, the evaluator should fetch or keep its own copy. Ideally, also add larger held-out sets (Set14, B100, Urban100), which would bring resolution well below 0.1 dB.
2. **Verify the bit width instead of trusting `metadata.json`.**
   - Have the method export its quantized layer state, and have the evaluator either re-run inference itself or check that each targeted weight and activation tensor takes at most 2^bits levels.
   - Reject non-numeric or non-finite values and any `bits` ≠ 2 for this experiment, rather than relying on a 0.2 coefficient.
3. **Make the hidden test independent of agent files.**
   - Always score the required method key and every run directory.
   - Delete `scoring/scores_test.json` first.
   - On a missing or invalid run, write that method's worst values instead of crashing or omitting it.
4. **Strengthen the reference.**
   - Its ABR step is dead code and its SRC slightly hurts.
   - A fixed reference (working ABR, ideally output-level distillation) would sit about 0.9 dB higher and make the gym harder to beat by simply repairing the reference.
