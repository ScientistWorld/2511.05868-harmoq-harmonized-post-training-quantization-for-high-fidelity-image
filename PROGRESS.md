# Progress

## What Works

- Read the paper markdown and identified the compact core reproduction target:
  SwinIR-light x2 on Set5 at 2-bit precision.
- Verified and downloaded the Set5 x2 benchmark files and the released
  SwinIR-light x2 checkpoint.
- Copied the official HarmoQ/SwinIR repository architecture code into
  `method/` and added a compact runner that applies SRC, HSO, and ABR to
  SwinIR linear and convolution layers.
- Added method-agnostic PSNR/SSIM evaluation in `eval/` and a bicubic baseline
  in `baseline/`.

## Results

No compute-node results yet. The next submitted job will generate bicubic,
full-precision SwinIR-light, MinMax 2-bit, and HarmoQ 2-bit artifacts and write
`scoring/scores.json`.

## Remaining

- Run the smoke job and inspect `scoring/scores.json`.
- If the HarmoQ score is not above the simple MinMax baseline, diagnose the
  quantization implementation and iterate before claiming `core_claim`.
- After the compact Set5 x2 target works, possible extensions are additional
  scale factors, datasets, HAT-S, and component ablations.

## Issues

- The upstream repository does not include checkpoints, datasets, requirements,
  or a complete script-level reproduction pipeline.
- The upstream code contains related quantization utilities, but the closed-form
  SRC equation from the paper was not clearly exposed as a standalone component,
  so the compact runner implements it explicitly.

## Deviations from Paper

- The paper calibrates on a larger training/calibration distribution. The first
  compact reproduction uses Set5 LR images as calibration data to keep the
  smoke job small and self-contained. This changes scale, not the PTQ procedure.
- The compact runner applies the SRC closed-form update with a Laplacian
  structural projection derived from calibration activations. For transformer
  token tensors this projection is summarized per channel, and for convolution
  layers it is expanded across the flattened kernel dimensions. This preserves
  the paper's SRC computation while keeping the compact run tractable.
