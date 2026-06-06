# Evaluation

## Metrics

Image quality is measured on the luminance channel. The prediction and
ground-truth RGB images are converted to Y using the standard super-resolution
convention, then a border equal to the scale factor is cropped before scoring.

The primary metric is mean PSNR, with SSIM as the main structural quality
metric. The evaluator also reports mean absolute luminance error (`y_mae`) and
the lowest per-image PSNR (`worst_image_psnr`) so a method cannot improve only
the average while leaving broad artifacts or a badly failed image. Higher PSNR,
SSIM, and worst-image PSNR are better; lower luminance error is better.

Bit width is tracked as a constraint: for the main compact benchmark,
quantized methods must use 2-bit precision for the targeted weights and
activations.

## Baselines and Targets

The compact benchmark uses a fixed Set5 x2 lightweight super-resolution
setting. Paper-reported reference points are recorded in
`scoring/reference.json` for context:

- The full-precision pretrained model establishes the quality upper reference.
- Bicubic interpolation establishes a non-learned image-resizing baseline.
- MinMax quantization establishes a simple 2-bit post-training quantization
  baseline.
- The paper's proposed 2-bit quantized result establishes the target reference.

## Evaluation Protocol

For each method, write super-resolved PNG files to `outputs/<run>/images/` with
filenames matching the ground-truth Set5 HR images. Write
`outputs/<run>/metadata.json` with the method name and bit width. Then run
`bash scripts/evaluate.sh`, which reads the output artifacts and writes
`scoring/scores.json`.

The evaluator is method-agnostic and does not import from `method/`. Any future
method can be scored if it follows the same artifact format.
