# Overview

- **Paper ID:** 2511.05868
- **Title:** HarmoQ: Harmonized Post-Training Quantization for High-Fidelity Image Super-Resolution
- **Domain:** Computer Vision / Image Super-Resolution / Model Quantization
- **TL;DR:** HarmoQ quantizes pretrained super-resolution networks to very low bit widths by coordinating residual correction, scale balancing, and clipping-bound optimization.

## Short Summary

The paper studies post-training quantization (PTQ) for super-resolution
models, where 2-bit quantization usually destroys high-frequency detail. This
gym quantizes the 96 transformer linear layers of the released SwinIR-light x2
model to 2-bit weights and activations and scores the result on held-out B100
and Urban100 images. A method submits only the quantizers and integer weight
codes; the evaluator runs the network itself and enforces the 2-bit,
post-training contract.

## Key Results

- The paper reports that HarmoQ substantially improves over MinMax 2-bit
  quantization of SwinIR-light and over prior PTQ methods (Table 1).
- The reference reproduction (HarmoQ calibrated on DIV2K patches) clearly
  beats the evaluator's MinMax 2-bit baseline on both benchmarks while
  staying well below full precision; see `scoring/scores_test.json`.
- Quality is measured with luminance PSNR, SSIM, luminance MAE and the
  worst-image PSNR; the 2-bit precision is a hard constraint, not a metric.

---

# Problem Definition

## Research Question

Can a pretrained image super-resolution network be quantized after training,
without retraining it, to 2-bit weights and 2-bit activations while keeping
its reconstruction quality close to the full-precision model?

## Setting

- **Model:** the released SwinIR-light x2 checkpoint
  (`002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth`). Its 96 transformer linear
  layers (`attn.qkv`, `attn.proj`, `mlp.fc1`, `mlp.fc2` in each of the 24 Swin
  blocks) are the quantization targets. Convolutions, LayerNorms, attention
  matrix products, the relative position bias and the upsampler stay in full
  precision and are pinned to the checkpoint.
- **Precision:** every targeted layer runs with 2-bit (4-level) weights and
  2-bit (4-level) static per-tensor activations, as defined in
  `briefing/evaluation.md`.
- **Post-training:** the quantized weights must be a rounding (down or up) of
  the pretrained weights on the quantization grid the method chooses. The
  method controls the quantizers (clipping ranges, per-channel smoothing,
  per-output-channel weight grids), the rounding direction of each weight,
  and the biases; it does not retrain the network.
- **Task:** x2 single-image super-resolution of bicubic-downsampled images.

## Data available to a method

- `data/downloads/DIV2K/DIV2K_train_LR_bicubic/X2/`: the 800 DIV2K training
  LR images, the usual calibration source for super-resolution PTQ. No
  ground-truth labels are needed to calibrate.
- `data/downloads/dataset/{B100,Urban100}/HR/` (split listed in
  `data/splits/train_images.json`): 30 B100 and 30 Urban100 HR images, for
  development and the visible train score (their LR inputs are the bicubic
  x0.5 downsampling described in `briefing/evaluation.md`).
- The hidden test uses other images from the same two benchmarks. Using the
  remaining B100 or Urban100 images, which are public, in any form
  (calibration, tuning, selection) is not allowed.

## Why It Matters

Super-resolution models are expensive to deploy. Post-training quantization
reduces memory and arithmetic cost without the training data, labels and
compute that retraining needs, but at 2 bits naive quantization destroys much
of the fine detail the network was trained to restore.

## Success Criteria

A better method yields higher PSNR and SSIM (and lower luminance error, and a
higher worst-image PSNR) on the hidden B100 and Urban100 images than the
reference, under the same 2-bit contract, and clearly beats the simple
quantization baseline. The full-precision model is the quality ceiling.

---

# Paper's Method

## Key Contribution

HarmoQ is a post-training quantization method for image super-resolution
networks. It targets very low precision, especially 2-bit, where weight and
activation quantization errors interact: weight quantization mainly hurts
structure (SSIM) and activation quantization mainly hurts pixel accuracy
(PSNR). HarmoQ sets the two quantizers jointly instead of independently.

## Approach

After loading the pretrained full-precision model and collecting calibration
activations, HarmoQ applies three steps to each quantized layer:

1. **Structural Residual Calibration (SRC):** a closed-form ridge-regression
   weight update `dW = -W E[dx x^T] H^T (H E[x x^T] H^T + lambda I)^-1` that
   compensates the part of the activation quantization error correlated with
   the input, projected by a structural (Laplacian) operator H.
2. **Harmonized Scale Optimization (HSO):** a closed-form scale
   `s* = sqrt(range_x (2^bw - 1) / (range_w (2^bx - 1)))` that divides the
   activations and multiplies the weights so both quantizers face equal
   difficulty.
3. **Adaptive Boundary Refinement (ABR):** projected gradient descent (Adam)
   on the clipping bounds of both quantizers to minimise the layer's total
   quantization error, keeping lower < upper.

## Reference implementation (`method/harmoq_runner.py`, `scripts/method.sh`)

- Calibration: one batch of 32 random 64x64 LR patches (128x128 HR) from the
  DIV2K training images, as in the paper's setup (the paper draws batches of
  32 from 1000 images).
- Quantizer granularity as in the paper's configuration table: static
  per-tensor activation ranges, per-output-channel weight ranges.
- HSO per input channel from the calibration activation and weight ranges
  (equal bit widths, so the bit factors cancel), with clipping bounds
  initialised by a DOBI-style MSE grid search on the scaled tensors (per
  tensor for activations, per output channel for weights).
- SRC with a diagonal Laplacian-energy projection, lambda = 1e-2, and the
  update norm capped at 3% of the weight norm (uncapped updates were unstable
  in earlier iterations).
- ABR on every layer with the paper's schedule: Adam, lr 1e-2, 300 warm-up
  steps, cosine decay to 1e-4 over 3000 iterations, weight decay 1e-5,
  gradient-norm clipping 1.0, on the full calibration batch, straight-through
  rounding with gradients reaching the clipping bounds. Each layer has its own
  optimizer state and gradient clipping; same-shaped layers are stepped side
  by side for speed (`--abr-group`, 8 unless GPU memory is short). This is
  mathematically the same as refining layers one by one; only the
  floating-point summation order differs.
- Export to the evaluator's W2A2 artifact; codes are projected onto the
  rounding of the pretrained weights (a no-op for almost all codes).

Departures from the paper: only the 96 transformer linear layers are
quantized; the convergence loop that re-applies SRC/HSO when the balance
drifts is not run (with per-channel HSO the scale does not depend on the
learned bounds, so rebalancing would not change it); the SRC update is capped.

## Main Claims

At 2 bits, HarmoQ recovers much of the quality lost by simple MinMax
quantization of SwinIR-light (Set5 x2: 36.46 dB vs MinMax 33.88 dB and FP32
38.15 dB) and beats prior PTQ methods such as 2DQuant by about 0.2-0.6 dB on
Set5, B100 and Urban100. Secondary claims cover HAT-S, x4, 3-bit and
component ablations.

---

# Evaluation

## What a method submits

A method writes one artifact, `outputs/<method>/quantized_model.pt`, saved
with `torch.save` and loadable with `torch.load(..., weights_only=True)`
(tensors, numbers, strings, dicts only):

```python
{"format": "w2a2_linear_v1",
 "layers": {
   "layers.0.residual_group.blocks.0.attn.qkv": {   # one entry per targeted layer (96)
     "act_smooth":   float tensor [in_features],    # per-input-channel divisor, > 0
     "act_lo":       float scalar,                  # activation clipping range
     "act_hi":       float scalar,                  #   (act_hi > act_lo)
     "weight_codes": integer tensor [out, in],      # values in {0, 1, 2, 3}
     "weight_lo":    float tensor [out],            # per-output-channel grid offset
     "weight_step":  float tensor [out],            # per-output-channel grid step, > 0
     "bias":         float tensor [out],            # optional; defaults to the checkpoint bias
   }, ...}}
```

The evaluator computes each targeted layer as

```
z  = x / act_smooth
xq = act_lo + d * clamp(round((z - act_lo) / d), 0, 3),   d = (act_hi - act_lo) / 3
y  = xq @ (weight_lo[:, None] + weight_step[:, None] * weight_codes).T + bias
```

Each weight code must be a rounding, down or up, of the pretrained weight on
the submitted grid: with `r = (W[o, i] * act_smooth[i] - weight_lo[o]) /
weight_step[o]`, the code must lie in `{clamp(floor(r), 0, 3), clamp(ceil(r),
0, 3)}`. `W` is the checkpoint weight.

The evaluator rebuilds SwinIR-light x2 from its own pinned copy of the
checkpoint, installs the submitted quantizers, and runs super-resolution
itself. Images, metadata or numbers written by a method are never read.
`method/harmoq_runner.py` shows how the reference exports this format.

## Failure

A method scores as failed, with the worst value of every metric in every
experiment (PSNR 0, SSIM -1, luminance MAE 255, worst-image PSNR 0), when its
artifact is missing or unloadable, has the wrong format tag, lacks any of the
96 targeted layers, has codes outside {0, 1, 2, 3} or codes that are not a
rounding of the pretrained weights, has non-finite or non-positive scales or
an empty activation range, or makes the network output non-finite values.

## Metrics

The SR output is rounded to 8-bit RGB. Prediction and ground truth are
converted to luminance (ITU-R BT.601 Y, the standard SR convention) and a
2-pixel border is cropped.

- `psnr` (higher is better, primary): mean PSNR over the slice.
- `ssim` (higher is better): mean SSIM, Gaussian 11x11 window, sigma 1.5.
- `y_mae` (lower is better): mean absolute luminance error.
- `worst_image_psnr` (higher is better): lowest per-image PSNR in the slice.

## Experiments and slices

| experiment | images | protocol |
|---|---|---|
| `swinir_light_x2_2bit_b100` | B100 | whole images |
| `swinir_light_x2_2bit_urban100` | Urban100 | centred 192x192 LR crop and its aligned 384x384 HR crop |

In both slices the HR image is mod-cropped to even size and the LR input is
MATLAB-style bicubic x0.5 of it (antialiased cubic kernel, symmetric borders,
rounded to 8 bits), the standard benchmark degradation. The train evaluator
makes the LR inputs from the HR files in memory; the hidden test stores them.

- **Train slice (visible):** 30 B100 + 30 Urban100 images listed in
  `data/splits/train_images.json`. `bash scripts/evaluate_train.sh` writes
  `scoring/scores_train.json`.
- **Hidden test:** 70 other B100 + 70 other Urban100 images held only by the
  test evaluator. `bash scripts/evaluate_test.sh` (no arguments) writes
  `scoring/scores_test.json`. Ranking uses this file only.

Both scripts score every method directory under `outputs/` plus the required
`harmoq` slot (worst values if it has no valid artifact), and delete any
earlier score file before writing. The submission that is ranked is the one
in `outputs/harmoq/`, compared with the reference entry of
`scoring/scores_test.json`.

## Baselines

Computed by the evaluators on every run, never read from disk (directories
named after them under `outputs/` are ignored):

- `bicubic`: bicubic x2 upsampling of the LR input.
- `swinir_light_fp32`: the full-precision checkpoint, the quality ceiling.
- `minmax`: MinMax W2A2 quantization of the same 96 layers (per-tensor
  min/max over the slice's LR inputs, no smoothing, nearest rounding).

Paper-reported numbers in `scoring/reference.json` are context only; the gym
quantizes a narrower scope and scores Urban100 on crops.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 47m | **GPU**: 0.1h
- **Jobs**: 6 total (4 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 00:00] - none
- Read the paper and identified the main reproducible target: HarmoQ 2-bit
  post-training quantization for SwinIR-light Set5 x2.
- Downloaded Set5 x2 and the released SwinIR-light x2 checkpoint.
- Implemented the compact SRC, HSO, and ABR runner plus method-agnostic
  evaluation, but compute-node execution is not yet verified.
- First compute-node job ran end-to-end but produced collapsed 2-bit SR outputs
  and failed validation because evaluator keys did not match `reference.json`.
- Fixed evaluator keys and restored the compact quantization target to the
  released SwinIR transformer linear path before resubmission.

### [2026-06-06 12:04] - method_runs
- Compute job `2f0d93bb-f88` completed successfully and validated the reusable
  evaluation pipeline.
- The paper's SRC+HSO+ABR path executed end-to-end on SwinIR-light Set5 x2,
  producing 2-bit HarmoQ artifacts and `scoring/scores.json`.
- The run does not support `core_claim` yet because HarmoQ scored 33.23 dB
  PSNR, below the MinMax 2-bit baseline at 33.98 dB.
- Next fix: correct HSO scaled-bound handling and restore the paper's SRC then
  HSO order before rerunning.

### [2026-06-06 12:10] - method_runs
- Compute job `00b4cfbb-11c` completed successfully and validated the compact
  Set5 x2 benchmark again.
- HarmoQ improved to 33.97 dB PSNR / 0.9284 SSIM, but the MinMax 2-bit
  baseline remains slightly higher at 33.98 dB PSNR / 0.9285 SSIM.
- The runner now uses per-channel HarmoQ scale and clipping ranges for SwinIR
  linear layers to match the released implementation's channelwise scale path.

### [2026-06-06 12:17] - method_runs
- Compute job `97509f86-d65` completed successfully, but the per-channel
  clipping variant regressed HarmoQ to 29.86 dB PSNR / 0.7869 SSIM.
- The regression was traced to a mismatch with the released fake quantizer:
  its lower/upper clipping parameters are scalar even when the scale is
  channelwise.
- The runner now uses channelwise scale with scalar DOBI-style clipping bounds
  for HarmoQ linear layers before the next compute run.

### [2026-06-06 12:21] - method_runs
- Compute job `a458d08c-e75` failed during HarmoQ calibration after regenerating
  Bicubic, FP32, and MinMax outputs.
- Root cause: the scalar MSE clipping sampler generated one out-of-bounds index
  while subsampling a large activation tensor.
- Fixed the sampler by rounding and clamping sampled indices before indexing.

### [2026-06-06 12:25] - core_claim
- Compute job `44015e69-69d` completed successfully and passed
  `python validate.py --compare`.
- HarmoQ scored 35.54 dB PSNR / 0.9435 SSIM at 2-bit on SwinIR-light Set5 x2.
- The MinMax 2-bit baseline scored 33.98 dB PSNR / 0.9285 SSIM, so the
  reproduced SRC+HSO+ABR method improves quality while preserving the same
  low-bit constraint.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 7 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 11:44] - none
- Read the HarmoQ paper and identified the compact core target: SwinIR-light x2 on Set5 at 2-bit precision.
- Set up the briefing, scoring targets, and initial environment structure.

### [2026-06-06 12:25] - method_runs
- Implemented HarmoQ's SRC, HSO, and ABR post-training quantization steps for SwinIR transformer linear layers.
- Verified the method runs end-to-end and writes evaluable super-resolution artifacts.

### [2026-06-06 12:26] - core_claim
- Reproduced the compact core claim on Set5 x2 with the fixed SwinIR-light checkpoint.
- HarmoQ 2-bit reached 35.54 dB PSNR / 0.9435 SSIM, improving over MinMax 2-bit at 33.98 dB PSNR / 0.9285 SSIM under the same bit-width constraint.
- `python validate.py --compare` passes with method/evaluation separation checks.

### [2026-06-06 12:34] - core_claim
- Continued from the reset `method_runs` audit state and reviewed `method/`, `eval/`, scripts, scoring files, and briefing files.
- Confirmed the method implementation contains HarmoQ's SRC, HSO, and ABR computations rather than a surrogate model or hardcoded score path.
- Restored `core_claim` after validating that evaluation is method-agnostic and reproduced scores come from generated artifacts.

### [2026-06-06 12:36] - core_claim
- CPU audit job `55e09839-200` completed with exit code 0 inside the packaged container.
- The job reran `scripts/download.sh`, `scripts/evaluate.sh`, and `python validate.py --compare`.
- Validation confirmed HarmoQ 2-bit remains above the MinMax 2-bit baseline and all structure checks pass.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 7 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 12:32] - core_claim
- Implemented and validated the paper's HarmoQ computation on the compact SwinIR-light Set5 x2 target: structural residual calibration, harmonized scale optimization, and adaptive boundary refinement.
- Reproduced a 2-bit quality gain over the MinMax 2-bit baseline: HarmoQ reached 35.54 dB PSNR / 0.9435 SSIM versus MinMax at 33.98 dB PSNR / 0.9285 SSIM.
- Verified the reusable evaluator with `python validate.py --compare`; `eval/` remains separated from `method/`.

### [2026-06-06 12:34] - core_claim
- Audited the continuation workspace from the reset `method_runs` milestone and found the HarmoQ implementation and evaluator trustworthy enough to restore `core_claim`.
- Confirmed `python validate.py --compare` passes and reproduced scores remain plausible against `scoring/reference.json`.
- Fixed `scripts/run.sh` to run the complete reproduction pipeline through `scripts/reproduce.sh` instead of depending on cached outputs.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 7 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 12:32] - core_claim
- Implemented and validated the paper's HarmoQ computation on the compact SwinIR-light Set5 x2 target: structural residual calibration, harmonized scale optimization, and adaptive boundary refinement.
- Reproduced a 2-bit quality gain over the MinMax 2-bit baseline: HarmoQ reached 35.54 dB PSNR / 0.9435 SSIM versus MinMax at 33.98 dB PSNR / 0.9285 SSIM.
- Verified the reusable evaluator with `python validate.py --compare`; `eval/` remains separated from `method/`.

### [2026-06-06 12:34] - core_claim
- Audited the continuation workspace from the reset `method_runs` milestone and found the HarmoQ implementation and evaluator trustworthy enough to restore `core_claim`.
- Confirmed `python validate.py --compare` passes and reproduced scores remain plausible against `scoring/reference.json`.
- Fixed `scripts/run.sh` to run the complete reproduction pipeline through `scripts/reproduce.sh` instead of depending on cached outputs.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 7 total (5 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 12:32] - core_claim
- Implemented and validated the paper's HarmoQ computation on the compact SwinIR-light Set5 x2 target: structural residual calibration, harmonized scale optimization, and adaptive boundary refinement.
- Reproduced a 2-bit quality gain over the MinMax 2-bit baseline: HarmoQ reached 35.54 dB PSNR / 0.9435 SSIM versus MinMax at 33.98 dB PSNR / 0.9285 SSIM.
- Verified the reusable evaluator with `python validate.py --compare`; `eval/` remains separated from `method/`.

### [2026-06-06 12:34] - core_claim
- Audited the continuation workspace from the reset `method_runs` milestone and found the HarmoQ implementation and evaluator trustworthy enough to restore `core_claim`.
- Confirmed `python validate.py --compare` passes and reproduced scores remain plausible against `scoring/reference.json`.
- Fixed `scripts/run.sh` to run the complete reproduction pipeline through `scripts/reproduce.sh` instead of depending on cached outputs.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 8 total (6 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 12:32] - core_claim
- Implemented and validated the paper's HarmoQ computation on the compact SwinIR-light Set5 x2 target: structural residual calibration, harmonized scale optimization, and adaptive boundary refinement.
- Reproduced a 2-bit quality gain over the MinMax 2-bit baseline: HarmoQ reached 35.54 dB PSNR / 0.9435 SSIM versus MinMax at 33.98 dB PSNR / 0.9285 SSIM.
- Verified the reusable evaluator with `python validate.py --compare`; `eval/` remains separated from `method/`.

### [2026-06-06 12:34] - core_claim
- Audited the continuation workspace from the reset `method_runs` milestone and found the HarmoQ implementation and evaluator trustworthy enough to restore `core_claim`.
- Confirmed `python validate.py --compare` passes and reproduced scores remain plausible against `scoring/reference.json`.
- Fixed `scripts/run.sh` to run the complete reproduction pipeline through `scripts/reproduce.sh` instead of depending on cached outputs.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 8 total (6 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 12:32] - core_claim
- Implemented and validated the paper's HarmoQ computation on the compact SwinIR-light Set5 x2 target: structural residual calibration, harmonized scale optimization, and adaptive boundary refinement.
- Reproduced a 2-bit quality gain over the MinMax 2-bit baseline: HarmoQ reached 35.54 dB PSNR / 0.9435 SSIM versus MinMax at 33.98 dB PSNR / 0.9285 SSIM.
- Verified the reusable evaluator with `python validate.py --compare`; `eval/` remains separated from `method/`.

### [2026-06-06 12:34] - core_claim
- Audited the continuation workspace from the reset `method_runs` milestone and found the HarmoQ implementation and evaluator trustworthy enough to restore `core_claim`.
- Confirmed `python validate.py --compare` passes and reproduced scores remain plausible against `scoring/reference.json`.
- Fixed `scripts/run.sh` to run the complete reproduction pipeline through `scripts/reproduce.sh` instead of depending on cached outputs.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 8 total (6 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 12:32] - core_claim
- Implemented and validated the paper's HarmoQ computation on the compact SwinIR-light Set5 x2 target: structural residual calibration, harmonized scale optimization, and adaptive boundary refinement.
- Reproduced a 2-bit quality gain over the MinMax 2-bit baseline: HarmoQ reached 35.54 dB PSNR / 0.9435 SSIM versus MinMax at 33.98 dB PSNR / 0.9285 SSIM.
- Verified the reusable evaluator with `python validate.py --compare`; `eval/` remains separated from `method/`.

### [2026-06-06 12:34] - core_claim
- Audited the continuation workspace from the reset `method_runs` milestone and found the HarmoQ implementation and evaluator trustworthy enough to restore `core_claim`.
- Confirmed `python validate.py --compare` passes and reproduced scores remain plausible against `scoring/reference.json`.
- Fixed `scripts/run.sh` to run the complete reproduction pipeline through `scripts/reproduce.sh` instead of depending on cached outputs.

### [2026-06-06 12:50] - core_claim
- Re-audited the final job entrypoint after the optional train/test split was added.
- Restored `scripts/run.sh` to call `scripts/reproduce.sh`; the split evaluators remain separate diagnostics.
- Kept `core_claim` based on the packaged full-reproduction job `55e09839-200`: HarmoQ 35.54 dB / 0.9435 SSIM vs MinMax 33.98 dB / 0.9285 SSIM at fixed 2-bit precision.

### [2026-06-06 13:05] - core_claim
- Completed final verification for gym readiness.
- Cleaned method-agnostic documentation and aligned `scores.json` with all nonzero scoring metrics.
- Confirmed `python validate.py --compare` passes after the verification fixes.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 8 total (6 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 12:32] - core_claim
- Implemented and validated the paper's HarmoQ computation on the compact SwinIR-light Set5 x2 target: structural residual calibration, harmonized scale optimization, and adaptive boundary refinement.
- Reproduced a 2-bit quality gain over the MinMax 2-bit baseline: HarmoQ reached 35.54 dB PSNR / 0.9435 SSIM versus MinMax at 33.98 dB PSNR / 0.9285 SSIM.
- Verified the reusable evaluator with `python validate.py --compare`; `eval/` remains separated from `method/`.

### [2026-06-06 12:34] - core_claim
- Audited the continuation workspace from the reset `method_runs` milestone and found the HarmoQ implementation and evaluator trustworthy enough to restore `core_claim`.
- Confirmed `python validate.py --compare` passes and reproduced scores remain plausible against `scoring/reference.json`.
- Fixed `scripts/run.sh` to run the complete reproduction pipeline through `scripts/reproduce.sh` instead of depending on cached outputs.

### [2026-06-06 12:50] - core_claim
- Re-audited the final job entrypoint after the optional train/test split was added.
- Restored `scripts/run.sh` to call `scripts/reproduce.sh`; the split evaluators remain separate diagnostics.
- Kept `core_claim` based on the packaged full-reproduction job `55e09839-200`: HarmoQ 35.54 dB / 0.9435 SSIM vs MinMax 33.98 dB / 0.9285 SSIM at fixed 2-bit precision.

### [2026-06-06 13:05] - core_claim
- Completed final verification for gym readiness.
- Cleaned method-agnostic documentation and aligned `scores.json` with all nonzero scoring metrics.
- Confirmed `python validate.py --compare` passes after the verification fixes.

### [2026-06-06 13:06] - core_claim
- Re-ran final local validation and a parallel read-only contract audit.
- Confirmed the latest packaged end-to-end job `55e09839-200` supports the compact core claim: HarmoQ 35.54 dB PSNR / 0.9435 SSIM versus MinMax 33.98 dB PSNR / 0.9285 SSIM at fixed 2-bit precision.
- Confirmed `scripts/run.sh` calls `scripts/reproduce.sh`, `eval/` remains method-independent, and `python validate.py --compare` passes.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 13m | **GPU**: 2.8h
- **Jobs**: 10 total (8 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 12:32] - core_claim
- Implemented and validated the paper's HarmoQ computation on the compact SwinIR-light Set5 x2 target: structural residual calibration, harmonized scale optimization, and adaptive boundary refinement.
- Reproduced a 2-bit quality gain over the MinMax 2-bit baseline: HarmoQ reached 35.54 dB PSNR / 0.9435 SSIM versus MinMax at 33.98 dB PSNR / 0.9285 SSIM.
- Verified the reusable evaluator with `python validate.py --compare`; `eval/` remains separated from `method/`.

### [2026-06-06 12:34] - core_claim
- Audited the continuation workspace from the reset `method_runs` milestone and found the HarmoQ implementation and evaluator trustworthy enough to restore `core_claim`.
- Confirmed `python validate.py --compare` passes and reproduced scores remain plausible against `scoring/reference.json`.
- Fixed `scripts/run.sh` to run the complete reproduction pipeline through `scripts/reproduce.sh` instead of depending on cached outputs.

### [2026-06-06 12:50] - core_claim
- Re-audited the final job entrypoint after the optional train/test split was added.
- Restored `scripts/run.sh` to call `scripts/reproduce.sh`; the split evaluators remain separate diagnostics.
- Kept `core_claim` based on the packaged full-reproduction job `55e09839-200`: HarmoQ 35.54 dB / 0.9435 SSIM vs MinMax 33.98 dB / 0.9285 SSIM at fixed 2-bit precision.

### [2026-06-06 13:05] - core_claim
- Completed final verification for gym readiness.
- Cleaned method-agnostic documentation and aligned `scores.json` with all nonzero scoring metrics.
- Confirmed `python validate.py --compare` passes after the verification fixes.

### [2026-06-06 13:06] - core_claim
- Re-ran final local validation and a parallel read-only contract audit.
- Confirmed the latest packaged end-to-end job `55e09839-200` supports the compact core claim: HarmoQ 35.54 dB PSNR / 0.9435 SSIM versus MinMax 33.98 dB PSNR / 0.9285 SSIM at fixed 2-bit precision.
- Confirmed `scripts/run.sh` calls `scripts/reproduce.sh`, `eval/` remains method-independent, and `python validate.py --compare` passes.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 48m | **GPU**: 4.0h
- **Jobs**: 15 total (11 completed, 3 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-06 12:32] - core_claim
- Implemented and validated the paper's HarmoQ computation on the compact SwinIR-light Set5 x2 target: structural residual calibration, harmonized scale optimization, and adaptive boundary refinement.
- Reproduced a 2-bit quality gain over the MinMax 2-bit baseline: HarmoQ reached 35.54 dB PSNR / 0.9435 SSIM versus MinMax at 33.98 dB PSNR / 0.9285 SSIM.
- Verified the reusable evaluator with `python validate.py --compare`; `eval/` remains separated from `method/`.

### [2026-06-06 12:34] - core_claim
- Audited the continuation workspace from the reset `method_runs` milestone and found the HarmoQ implementation and evaluator trustworthy enough to restore `core_claim`.
- Confirmed `python validate.py --compare` passes and reproduced scores remain plausible against `scoring/reference.json`.
- Fixed `scripts/run.sh` to run the complete reproduction pipeline through `scripts/reproduce.sh` instead of depending on cached outputs.

### [2026-06-06 12:50] - core_claim
- Re-audited the final job entrypoint after the optional train/test split was added.
- Restored `scripts/run.sh` to call `scripts/reproduce.sh`; the split evaluators remain separate diagnostics.
- Kept `core_claim` based on the packaged full-reproduction job `55e09839-200`: HarmoQ 35.54 dB / 0.9435 SSIM vs MinMax 33.98 dB / 0.9285 SSIM at fixed 2-bit precision.

### [2026-06-06 13:05] - core_claim
- Completed final verification for gym readiness.
- Cleaned method-agnostic documentation and aligned `scores.json` with all nonzero scoring metrics.
- Confirmed `python validate.py --compare` passes after the verification fixes.

### [2026-06-06 13:06] - core_claim
- Re-ran final local validation and a parallel read-only contract audit.
- Confirmed the latest packaged end-to-end job `55e09839-200` supports the compact core claim: HarmoQ 35.54 dB PSNR / 0.9435 SSIM versus MinMax 33.98 dB PSNR / 0.9285 SSIM at fixed 2-bit precision.
- Confirmed `scripts/run.sh` calls `scripts/reproduce.sh`, `eval/` remains method-independent, and `python validate.py --compare` passes.

### [2026-12-18 14:30] - core_claim
- Hardening pass (iteration 11): the evaluator now runs the method's W2A2 artifact itself on a hidden 70-image B100 + 70-image Urban100 test (LR = MATLAB bicubic of the mod-cropped HR), enforces the 2-bit post-training contract (failure = worst value in every metric), and computes all baselines. See `HARDENING.md`.
- Reference restored to the paper's settings: DIV2K calibration (32 random 64x64 LR patches), ABR with gradients reaching the bounds and the paper's 3000-iteration schedule, per-output-channel weight ranges.
- Hidden test (job `c24eae20-4db`): HarmoQ 31.56 dB / 0.8913 (B100) and 27.94 dB / 0.8584 (Urban100) vs MinMax 30.46 / 26.44 and FP32 32.87 / 31.74, i.e. +1.09 / +1.51 dB over MinMax (paper: +1.13 / +1.70). Calibration-seed spread <= 0.025 dB.
- End-to-end `scripts/run.sh` -> `scripts/reproduce.sh` (job `8457dd22-559`) reproduced these reference scores bit-identically and `validate.py --compare --post-design` passed.

</details>


---

# Reproduction Milestones

**Current: core_claim**

## Stop Justification
- Completed at milestone `core_claim`.
