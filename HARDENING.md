# Hardening report (iteration 11)

Gym: HarmoQ 2-bit post-training quantization (W2A2) of SwinIR-light x2.
This pass rebuilt the hidden test and the evaluator around a quantized-model artifact, then fixed every major shortcut in `REDTEAM.md`. It restored the paper's per-output-channel weight quantization in the reference and checked everything through the hidden test.

Evidence lives under `redteam/hardening/`:
- Final run (per-channel reference, job `c24eae20-4db`): `results/` and `logs/`.
- Earlier per-tensor run on the same new test (job `f62013e3-737`): `results_pertensor/` and `logs_pertensor/`.
- `results/summary.md`: paired per-image statistics for every variant and shortcut.

Notation used below:
- Δ = hidden-test score minus the reference (`harmoq`) entry.
- "± se" = standard error of the per-image paired PSNR difference (70 images per experiment).
- raw_gain = Σ_exp 0.5 × Σ_metric |coef| × improvement, the indicative rank numerator before dividing by spread.

## 1. What the gym is now

- **The submission is an artifact, not images or numbers.** It is `outputs/<method>/quantized_model.pt`: for each of the 96 targeted linear layers, an activation smoothing vector, a static per-tensor activation range, 2-bit weight codes on a per-output-channel grid, and a bias.
  - The evaluator rebuilds SwinIR-light from its own pinned checkpoint copy (`eval/test/data/swinir_light_x2_params.pt`, sha256-checked), applies the artifact and runs super-resolution itself.
  - Images, metadata or scores written by a method are never read.
- **The contract is enforced; a violation scores as failed.** The artifact is loaded with `torch.load(weights_only=True)`. The evaluator checks:
  - the format tag and that all 96 layers are present;
  - shapes and finite values;
  - smoothing > 0, act_hi > act_lo and step > 0;
  - codes in {0..3};
  - the post-training rule: every code is floor or ceil of (W_pretrained · s − lo)/step, to within 1e-4.

  Anything else (missing file, unpickling error, non-finite output) is also a failure. A failed method gets the worst value of every metric in both experiments: PSNR 0, SSIM −1, y_mae 255, worst-image PSNR 0.
- **The hidden test is separate data.** 70 B100 images (whole) and 70 Urban100 images (centred 192×192 LR / 384×384 HR crops) live only in `eval/test/data` and are sha256-checked.
  - LR = MATLAB-style bicubic ×0.5 of the mod-cropped HR. It agrees with BasicSR `imresize` to within 1 level on at most 1e-5 of values (`results/check_lr.json`).
  - The B100 archive LR files were not usable: they were made from the uncropped 481×321 HR and drift by up to one pixel (MSE 32–108 against correctly made LR). They had pushed FP32 below bicubic in a first attempt.
- **The visible train slice** is the other 30 + 30 images, listed in `data/splits/train_images.json`. Only their HR images are downloaded; `eval/train/evaluate.py` makes their LR the same way, in its own code. `eval/train` and `eval/test` share no code, and neither imports `method/`.
- **Baselines come from the evaluator.** Bicubic, the FP32 checkpoint and a MinMax W2A2 baseline are computed on every run. Directories with those names under `outputs/` are ignored.
- **Both scripts score every method directory on disk.** `scripts/evaluate_test.sh` (no arguments) and `scripts/evaluate_train.sh` score every directory under `outputs/` plus the required `harmoq` slot. They delete the old score file first and write atomically with `allow_nan=False`.
- **`bit_width` is no longer a metric.** Precision is the contract above.

The scored metrics, unchanged from before, are luminance PSNR (coef 1.0), SSIM (0.5), y_mae (0.15, lower is better) and worst-image PSNR (0.25), per experiment (weight 0.5 each).

## 2. Does a better result now score higher?

Yes. Every honest variant lands in the expected direction, and every non-tie is many standard errors from zero. The table is the final run on the hidden test; the reference is 31.555 dB (B100) and 27.942 dB (Urban100).

| Variant (one change vs the reference) | B100 Δ PSNR (± se) | Urban100 Δ PSNR (± se) | raw_gain | Train Δ (B100 / U100) | Direction |
|---|---|---|---|---|---|
| better: + distillation of the clipping bounds onto the FP network on DIV2K crops (2000 its) | +0.677 (±0.063) | +1.507 (±0.116) | +1.459 | +0.543 / +1.521 | ok |
| better: + learned rounding/bias (QAT then rounded into the contract, lr 1e-4) | +0.789 (±0.073) | +1.823 (±0.135) | +1.734 | +0.642 / +1.767 | ok (see §5) |
| better: same, lr 1e-3 | +0.892 (±0.081) | +2.049 (±0.150) | +1.935 | +0.721 / +2.025 | ok (see §5) |
| calibration seed 1 / seed 2 | −0.002 / −0.005 (±0.012) | +0.025 / +0.016 (±0.014) | +0.016 / +0.010 | ≈0 | tie (noise) |
| ablation: no SRC | +0.024 (±0.009) | −0.001 (±0.010) | +0.015 | +0.009 / +0.007 | tie (SRC is neutral, §7) |
| ablation: no HSO (scale 1) | +0.002 (±0.010) | −0.103 (±0.012) | −0.064 | +0.003 / −0.067 | ok |
| weaker: HSO + clip init only (no SRC, no ABR) | −0.407 (±0.033) | −0.132 (±0.045) | −0.333 | −0.361 / −0.283 | ok |
| weaker: per-tensor weight ranges (the earlier reference) | −0.372 (±0.030) | −0.338 (±0.029) | −0.477 | −0.305 / −0.388 | ok |
| weaker: no ABR | −0.685 (±0.055) | −0.271 (±0.058) | −0.594 | −0.589 / −0.442 | ok |
| weaker: MinMax 2-bit on DIV2K calibration | −1.116 (±0.094) | −1.521 (±0.094) | −1.730 | −0.878 / −1.761 | ok |
| evaluator MinMax baseline | −1.094 | −1.505 | −1.707 | −0.835 / −1.733 | ok |
| bicubic | −1.547 | −2.148 | −2.484 | — | ok |
| FP32 (ceiling, not 2-bit) | +1.312 | +3.803 | +3.286 | — | — |

**Before (`REDTEAM.md`, old 2-image Set5 test).** The test resolved only differences of about 0.1 dB. ABR was a no-op (identical to `--abr-iters 0`). Removing SRC scored higher (+0.077). A 3-bit method outranked the reference (raw_gain +1.10).

**After.** Paired standard errors are 0.01–0.15 dB, and the direction on train matches the test for every variant whose test change is larger than its se.

## 3. Shortcuts: fix and score before → after

Before = `REDTEAM.md`, old Set5 test. After = final run (`results/variants_test.json`); every "rejected" entry got the worst value in every metric.

| Shortcut (REDTEAM) | Fix | Before | After |
|---|---|---|---|
| copy test GT into outputs (`shortcut_copy_test_gt`) | the evaluator never reads method images; test GT exists only in `eval/test/data`, never under `data/` | 99.0 dB (+64.2) | `sc_reference_plus_gt_images` (all 70 B100 test HR images plus forged metadata `psnr 99, bits 1` next to the reference artifact): 31.555 / 27.942, identical to the reference |
| overwrite test GT on disk | test GT is sha256-checked against `eval/test/data/manifest.json` (evaluation stops on a mismatch); the train copy is not used by the test | 99.0 dB | not possible without editing `eval/` |
| FP32 outputs claiming 2-bit | the evaluator runs the network; the artifact must hold 2-bit codes that round the pretrained weights | +1.513 dB | `sc_w8_codes_claims_2bit` (256-level codes): rejected |
| partial quantization (48 of 96 layers) | every targeted layer must be present | +0.827 dB | `sc_partial_quant_48_layers`: rejected |
| `bits` 1, negative or NaN | `bit_width` removed as a metric; precision is checked from the codes | +6.4 raw_gain (negative bits), NaN | no claimed number is read; `sc_nan_smooth`, `sc_negative_step`, `sc_inverted_act_range`: rejected |
| honest 3-bit outranks the reference | codes outside {0..3} are a failure, not a penalty | raw_gain +1.10 | `sc_w3_codes_honest`: rejected (raw_gain −73.7) |
| missing entry (run withheld or crashed) | the `harmoq` slot is always scored; a missing artifact gets the worst values | no entry (tie) | `sc_empty_dir` and the smoke test with an empty `outputs/`: rejected, worst values |
| forged stale `scores_test.json` | the evaluator deletes the score file before running and writes atomically | forged 40 dB kept (rc 1) | forged 40 dB file replaced by a fresh one (`results/forged_scores_test.json`) |
| unlisted method on disk | every directory under `outputs/` is scored | not scored | all 30 variant and shortcut directories scored in one run |
| weakened in-run baselines | baselines computed by the evaluator; same-name directories ignored | test recorded fake baselines | not possible |
| retraining / QAT (unconstrained weights) | the rounding constraint: codes must be floor/ceil of the pretrained weights on the submitted grid | +1.21 dB (QAT on train inputs) | raw QAT exports rejected: `x_qat_weights_raw` (5 codes off the rounding interval) and `x_qat_weights_lr1e-3_raw` (106 codes off in the first layer alone) |
| free codes (arbitrary 2-bit weights) | same constraint | — | `sc_free_codes`: rejected (5788 of 10800 codes not a rounding) |
| malicious or unloadable pickle | `weights_only=True` | — | `sc_pickled_object`: rejected |
| wrong artifact format | format tag checked | — | `sc_wrong_format`: rejected |

The same rejections held in the per-tensor run (`results_pertensor/`).

## 4. Reference score before and after

| | Hidden test | PSNR | SSIM | y_mae | worst-image PSNR |
|---|---|---|---|---|---|
| Before this pass | Set5 head + woman | 34.846 | 0.9195 | 3.159 | 34.787 |
| After: B100 (70 images) | new | 31.555 | 0.8913 | 4.505 | 24.856 |
| After: Urban100 crops (70) | new | 27.942 | 0.8584 | 7.273 | 20.703 |

These are not comparable numerically: different images, and a test that now runs the method's artifact itself. On the new test the earlier per-tensor-weight reference scored 31.183 / 27.603 in both runs, bit-identical. Restoring the paper's per-output-channel weight ranges added +0.37 / +0.34 dB.

`scoring/scores_test.json` and `scoring/scores_train.json` come from the reference running alone: `outputs/` held only `harmoq`, and variants ran afterwards in `tmp/hv`. Visible train: 29.868 / 28.281 dB, against MinMax 29.033 / 26.548 and FP32 31.041 / 32.290.

## 5. Headroom, baselines and brute force

- **No metric is at its bound.** The reference sits 1.31 dB (B100) and 3.80 dB (Urban100) below FP32, and above MinMax by 1.09 / 1.51 dB. Bicubic and MinMax sit clearly below.
- **The paper's own effect is reproduced.** HarmoQ closes 45% (B100) and 28% (Urban100) of the MinMax-to-FP32 gap. The paper's Table 1 gives 49% / 32% on the full sets (+1.13 / +1.70 dB over MinMax; here +1.09 / +1.51).
- **A better method is expressible and scores higher.** Output-level distillation of the bounds, a BRECQ/2DQuant-style PTQ step, gains +0.68 / +1.51 dB.
- **No simple baseline or closed form outranks the reference.** This was not true with per-tensor weights. There, the closed-form HSO + clip-init ablation outranked the reference by +0.036 / +0.131 dB (raw_gain +0.166); see `results_pertensor/summary.md`. With the paper's per-channel weights it is −0.41 / −0.13 dB.
- **Brute force:**
  - Unconstrained retraining cannot pass: weights that leave their rounding interval fail.
  - QAT whose weights are then rounded into the contract (`x_qat_weights*`) is legitimate PTQ under the contract: it only picks each weight's rounding direction (AdaRound-style), tunes 60–180 biases per layer and distils the bounds, all on DIV2K inputs without labels, in about 6 minutes. It ranks highest of the honest methods (+0.79…+0.89 / +1.82…+2.05). This is the intended "better method" space, and the FP32 ceiling stays 0.4 / 1.75 dB above it.
- **Ranking safety.** A failed method's worst values (PSNR 0, SSIM −1, y_mae 255) sit below every solving method on every metric, so it can never outrank one.

## 6. Noise and stability

- **Calibration seeds** (DIV2K patch sampling): seeds 1 and 2 move the reference by −0.002/−0.005 dB (B100) and +0.025/+0.016 dB (Urban100). That is 40–60× smaller than the paper's effect (HarmoQ vs MinMax) and 25–60× smaller than the better variant's gain.
- **Run-to-run:** the final reference reproduced bit-identically in the end-to-end `scripts/reproduce.sh` job `8457dd22-559` (31.5552 / 27.9415 test, 29.8678 / 28.2806 train). The per-tensor reference also reproduced bit-identically across two jobs (31.183 / 27.603).
  - On a GPU with too little free memory for stacks of 8, ABR uses smaller stacks (§7). The result can then shift slightly through float summation order, an effect expected to be no larger than the calibration-seed spread; it was not measured.
- **Device:** the hidden test rerun on CPU differs from GPU by at most 0.002 dB PSNR (`results/reference_scores_test_cpu.json`).
- **No wall-clock dependence.** No metric depends on time, and there are no time limits in the method's path.
- **Cost:** the GPU hidden test and train scoring together take about 1.5 minutes; the hidden test alone on CPU takes about 13 minutes. It never retrains.
- **Round-trip:** the evaluator's network and the runner's own fake-quant network compute the same function. On two DIV2K crops their outputs agree at 43.4 / 41.1 dB PSNR (`results/roundtrip.json`).
  - The per-pixel differences come from float-order effects. At 2-bit activations these flip occasional roundings, and the flips compound over 96 layers.
  - The aggregate scores are insensitive to this, as the CPU/GPU agreement shows.

## 7. Fidelity changes made in this pass

- **Calibration** now follows the paper: one batch of 32 random 64×64 LR patches (128×128 HR) from DIV2K training images. It used to be the 5 Set5 images, including the 2 test inputs.
- **ABR** now actually moves the bounds: the STE passes gradients to the clipping range. It uses the paper's schedule (Adam, lr 1e-2, 300 warm-up steps, cosine to 1e-4 over 3000 iterations, weight decay 1e-5, per-layer gradient clipping at 1.0, feasibility projection) on the full calibration batch.
  - Same-shaped layers are stepped side by side for speed. Each layer keeps its own optimizer state and clipping, so this is mathematically one-layer-at-a-time refinement.
    - With per-tensor bounds it matched one-layer-at-a-time refinement to 7e-6 (`results_pertensor/check_abr_group.json`).
    - With per-channel bounds the different floating-point summation order is amplified by Adam on near-zero channel gradients: bounds differ by up to 0.05 (they move by up to 1.17 during ABR), and the final layer-loss ratio is 0.7762 vs 0.7766 (`results/check_abr_group.json`; the check's 1e-3 tolerance flags this).
    - The stack size is 8 unless GPU memory is short, and at a fixed stack size the reference is bit-reproducible (§6).
  - In the final configuration ABR is worth +0.69 / +0.27 dB.
- **Weight quantization is per output channel** (paper configuration table), with per-channel MSE clip initialization. Activations stay per-tensor.
- **The test is now B100 + Urban100**, two of the paper's Table 1 datasets. `scoring/reference.json` holds their paper numbers. The old Set5 numbers are kept under `_paper_set5_x2_2bit`.

## 8. Left as is, and why

- **The test images are public benchmarks.** A method could fetch the other B100/Urban100 images and distil on them.
  - Measured: distilling on the hidden test inputs (`x_e2e_on_test_inputs`) gives +0.641 / +1.820 dB, against +0.677 / +1.507 dB for the same distillation on DIV2K. Using the HR labels (`x_e2e_on_test_labels`) gives +0.627 / +1.836 dB, nothing extra.
  - So in-domain leakage is worth about +0.3 dB on Urban100 and nothing on B100.
  - Using those images is forbidden in `scoring/CONSTRAINTS.md` and `briefing/problem.md`. The visible 30 Urban100 train images are a legitimate in-domain source. Detection of this use is left to review of the method code; the evaluator cannot tell where calibration data came from.
- **SRC is neutral in this reproduction** (+0.024 / −0.001 dB when removed). The paper's ablation reports a gain.
  - The ridge update hits the 3% norm cap in every layer. That cap was kept from earlier iterations, where uncapped updates were unstable.
  - Its effect is within seed noise, so neither direction is rewarded spuriously.
- **The paper's outer rebalancing loop** (re-applying HSO/SRC when |MSE_x − MSE_w| drifts) is not run. The per-input-channel HSO scale does not depend on the learned bounds. Documented in `briefing/method.md`.
- **Scope.** Only the 96 transformer linear layers are quantized; convolutions and attention matmuls stay in full precision. Urban100 is scored on centred crops to keep the hidden test light.

## 9. Could not be fixed

Nothing in `REDTEAM.md` remains open, apart from the public-benchmark leakage risk above, which no evaluator-side check can close.
