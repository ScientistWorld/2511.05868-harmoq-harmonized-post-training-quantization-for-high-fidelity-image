# Evaluation Targets

## Primary: swinir_light_set5_x2_2bit

Tests whether a low-bit super-resolution system preserves image reconstruction
quality on the compact Set5 x2 benchmark.

- **Primary metric:** PSNR, higher is better.
- **Secondary metric:** SSIM, higher is better.
- **Robustness metrics:** `worst_image_psnr` is higher-is-better and checks the
  weakest image; `y_mae` is lower-is-better and checks broad luminance error.
- **Constraint metric:** bit width, lower is better when quality is maintained.
- **How to run:** generate output images under `outputs/<run>/images/`, then run
  `bash scripts/evaluate.sh`.
