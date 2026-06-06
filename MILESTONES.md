# Reproduction Milestones

**Current: core_claim**

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim`. The environment is packaged and validated by job `55e09839-200`; higher milestones would require additional datasets, scale factors, or backbones beyond the compact target.
