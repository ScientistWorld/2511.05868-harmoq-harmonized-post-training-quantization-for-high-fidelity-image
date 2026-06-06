# Evaluation

## Metrics

Image quality is measured with PSNR and SSIM on the luminance channel. The
prediction and ground-truth RGB images are converted to Y using the standard
super-resolution convention, then a border equal to the scale factor is cropped
before scoring.

Higher PSNR and higher SSIM are better. Bit width is tracked as a constraint:
for the main compact reproduction, quantized methods must use 2-bit precision
for the targeted weights and activations.

## Baselines and Targets

The compact benchmark uses the fixed Set5 x2 lightweight super-resolution
setting. Paper-reported reference points are recorded in
`scoring/reference.json`:

- The full-precision pretrained model establishes the quality upper reference.
- Bicubic interpolation establishes a non-learned image-resizing baseline.
- MinMax quantization establishes a simple 2-bit post-training quantization
  baseline.
- The paper's proposed 2-bit quantized method establishes the target reference.

## Evaluation Protocol

For each method, write super-resolved PNG files to `outputs/<run>/images/` with
filenames matching the ground-truth Set5 HR images. Write
`outputs/<run>/metadata.json` with the method name and bit width. Then run
`bash scripts/evaluate.sh`, which reads the output artifacts and writes
`scoring/scores.json`.

The evaluator is method-agnostic and does not import from `method/`. Any future
method can be scored if it follows the same artifact format.
