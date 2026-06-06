# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-06 12:32] - core_claim
- Implemented and validated the paper's HarmoQ computation on the compact SwinIR-light Set5 x2 target: structural residual calibration, harmonized scale optimization, and adaptive boundary refinement.
- Reproduced a 2-bit quality gain over the MinMax 2-bit baseline: HarmoQ reached 35.54 dB PSNR / 0.9435 SSIM versus MinMax at 33.98 dB PSNR / 0.9285 SSIM.
- Verified the reusable evaluator with `python validate.py --compare`; `eval/` remains separated from `method/`.

## Stop Justification
- Completed at milestone `core_claim`. The compact reproduction demonstrates the central paper claim under the fixed 2-bit constraint; broader datasets, scale factors, and HAT-S remain documented as extensions.
