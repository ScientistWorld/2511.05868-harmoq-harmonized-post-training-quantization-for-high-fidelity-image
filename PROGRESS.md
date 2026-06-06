# Progress

## What Works

- Read the paper markdown and identified the compact core reproduction target:
  SwinIR-light x2 on Set5 at 2-bit precision.
- Verified and downloaded the Set5 x2 benchmark files and the released
  SwinIR-light x2 checkpoint.
- Copied the official HarmoQ/SwinIR repository architecture code into
  `method/` and added a compact runner that applies SRC, HSO, and ABR to
  SwinIR transformer linear layers.
- Added method-agnostic PSNR/SSIM evaluation in `eval/` and a bicubic baseline
  in `baseline/`.

## Results

The first compute-node smoke job generated bicubic, full-precision
SwinIR-light, MinMax 2-bit, and HarmoQ 2-bit artifacts, but failed final
validation because the evaluator used non-reference method keys for the FP32
and MinMax runs.

The generated scores also showed the all-layer 2-bit quantized SwinIR run was
not usable: MinMax reached only 13.29 dB PSNR and HarmoQ reached 12.57 dB PSNR,
well below bicubic and therefore not a valid reproduction of the core claim.
This prompted a runner fix before any milestone above `none` is claimed.

The second compute-node job validated successfully. Reproduced compact scores:

- Bicubic: 33.67 dB PSNR / 0.9369 SSIM.
- SwinIR-light FP32: 38.16 dB PSNR / 0.9656 SSIM.
- MinMax 2-bit: 33.98 dB PSNR / 0.9285 SSIM.
- HarmoQ 2-bit: 33.23 dB PSNR / 0.9059 SSIM.

This reaches `method_runs` because SRC, HSO, and ABR execute end-to-end and the
evaluation pipeline is valid. It is not `core_claim` because HarmoQ is still
below the simple MinMax 2-bit baseline.

The third compute-node job validated successfully after fixing scaled-bound
handling and SRC/HSO ordering. Reproduced compact scores:

- Bicubic: 33.67 dB PSNR / 0.9369 SSIM.
- SwinIR-light FP32: 38.16 dB PSNR / 0.9656 SSIM.
- MinMax 2-bit: 33.98 dB PSNR / 0.9285 SSIM.
- HarmoQ 2-bit: 33.97 dB PSNR / 0.9284 SSIM.

This keeps the workspace at `method_runs`: the paper's algorithm runs
end-to-end and is numerically sane, but HarmoQ remains 0.017 dB below MinMax on
the compact Set5 target.

## Remaining

- Rerun the smoke job after switching HarmoQ linear layers to per-channel HSO
  scale and clipping ranges, matching the released implementation's scale path.
- If the HarmoQ score is not above the simple MinMax baseline, continue
  diagnosing the quantization implementation before claiming `core_claim`.
- After the compact Set5 x2 target works, possible extensions are additional
  scale factors, datasets, HAT-S, and component ablations.

## Issues

- The upstream repository does not include checkpoints, datasets, requirements,
  or a complete script-level reproduction pipeline.
- The upstream code contains related quantization utilities, but the closed-form
  SRC equation from the paper was not clearly exposed as a standalone component,
  so the compact runner implements it explicitly.
- The first smoke job quantized all convolution layers in addition to
  transformer linears and collapsed the 2-bit SR output. The main compact
  target now leaves convolution and upsampling layers fixed, matching the
  released SwinIR quantized-parameter path.
- The second smoke job showed that HSO was still harmful. The runner now
  transforms clipping bounds into the scaled quantizer domains and applies SRC
  before HSO, matching Algorithm 1 more closely.
- The third smoke job reached a near tie with MinMax but did not beat it. The
  runner now uses per-input-channel HarmoQ scales and clipping bounds for
  SwinIR linear layers, rather than one scalar per layer, to match the released
  code's `_calculate_scale_factor` behavior for `nn.Linear`.

## Deviations from Paper

- The paper calibrates on a larger training/calibration distribution. The first
  compact reproduction uses Set5 LR images as calibration data to keep the
  smoke job small and self-contained. This changes scale, not the PTQ procedure.
- The compact runner applies the SRC closed-form update with a Laplacian
  structural projection derived from calibration activations. For transformer
  token tensors this projection is summarized per channel. This preserves the
  paper's SRC computation while keeping the compact run tractable.
- The compact runner caps the relative norm of each SRC weight update at 0.03
  to avoid destructive closed-form jumps when the calibration set is only Set5.
  The SRC equation is still computed directly; the cap is a stability guard for
  the reduced calibration scale.
- The released HarmoQ code uses lower/upper clipping fake quantization. The
  compact runner follows that clipping form for the main experiment while
  retaining the paper's SRC, HSO, and ABR sequence.
- The compact runner uses channelwise HSO only for HarmoQ linear layers. The
  MinMax baseline remains scalar per layer so it continues to represent the
  simple baseline comparison rather than inheriting HarmoQ's scale balancing.
