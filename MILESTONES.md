# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-06 12:32] - core_claim
- Implemented and validated the paper's HarmoQ computation on the compact SwinIR-light Set5 x2 target: structural residual calibration, harmonized scale optimization, and adaptive boundary refinement.
- Reproduced a 2-bit quality gain over the MinMax 2-bit baseline: HarmoQ reached 35.54 dB PSNR / 0.9435 SSIM versus MinMax at 33.98 dB PSNR / 0.9285 SSIM.
- Verified the reusable evaluator with `python validate.py --compare`; `eval/` remains separated from `method/`.

### [2026-06-06 12:34] - core_claim
- Audited the continuation workspace from the reset `method_runs` milestone and found the HarmoQ implementation and evaluator trustworthy enough to restore `core_claim`.
- Confirmed `python validate.py --compare` passes and reproduced scores remain plausible against `scoring/reference.json`.
- Fixed `scripts/run.sh` to run the complete reproduction pipeline through `scripts/reproduce.sh` instead of depending on cached outputs.

## Stop Justification
- Completed at milestone `core_claim`. The compact reproduction demonstrates the central paper claim under the fixed 2-bit constraint; broader datasets, scale factors, and HAT-S remain documented as extensions.
