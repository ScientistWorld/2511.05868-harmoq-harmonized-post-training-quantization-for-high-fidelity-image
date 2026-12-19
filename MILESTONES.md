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

### [2026-12-18 14:30] - core_claim
- Hardening pass (iteration 11): the evaluator now runs the method's W2A2 artifact itself on a hidden 70-image B100 + 70-image Urban100 test (LR = MATLAB bicubic of the mod-cropped HR), enforces the 2-bit post-training contract (failure = worst value in every metric), and computes all baselines. See `HARDENING.md`.
- Reference restored to the paper's settings: DIV2K calibration (32 random 64x64 LR patches), ABR with gradients reaching the bounds and the paper's 3000-iteration schedule, per-output-channel weight ranges.
- Hidden test (job `c24eae20-4db`): HarmoQ 31.56 dB / 0.8913 (B100) and 27.94 dB / 0.8584 (Urban100) vs MinMax 30.46 / 26.44 and FP32 32.87 / 31.74, i.e. +1.09 / +1.51 dB over MinMax (paper: +1.13 / +1.70). Calibration-seed spread <= 0.025 dB.
- End-to-end `scripts/run.sh` -> `scripts/reproduce.sh` (job `8457dd22-559`) reproduced these reference scores bit-identically and `validate.py --compare --post-design` passed.

## Stop Justification
- Completed at milestone `core_claim`.
