# Evaluation Targets

Two experiments with the same metrics; each has weight 0.5.

## swinir_light_x2_2bit_b100 and swinir_light_x2_2bit_urban100

SwinIR-light x2 with W2A2 transformer linear layers, scored on B100 (whole
images) and Urban100 (centred 192x192 LR crops).

- **Primary metric:** `psnr`, higher is better (coefficient 1.0).
- **Structure:** `ssim`, higher is better (0.5).
- **Robustness:** `worst_image_psnr`, higher is better (0.25); `y_mae`, lower
  is better (0.15).
- **Constraint (enforced, not scored):** 2-bit weights and activations in all
  96 targeted layers, weights a rounding of the pretrained weights, the rest
  of the network pinned to the checkpoint. A violation scores the method as
  failed (worst value in every metric of both experiments).
- **Reference points per experiment:** `bicubic` and `minmax` (2-bit) below,
  `swinir_light_fp32` above, all computed by the evaluator.
- **How to run:** export `outputs/<method>/quantized_model.pt`, then
  `bash scripts/evaluate_train.sh` (visible train slice) — the hidden test is
  `bash scripts/evaluate_test.sh`.
