# Reproduction Milestones

**Current: core_claim**

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim`.
