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

## Stop Justification
- Completed at milestone `core_claim`.
