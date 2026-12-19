# Paper's Method

## Key Contribution

HarmoQ is a post-training quantization method for image super-resolution
networks. It targets very low precision, especially 2-bit, where weight and
activation quantization errors interact: weight quantization mainly hurts
structure (SSIM) and activation quantization mainly hurts pixel accuracy
(PSNR). HarmoQ sets the two quantizers jointly instead of independently.

## Approach

After loading the pretrained full-precision model and collecting calibration
activations, HarmoQ applies three steps to each quantized layer:

1. **Structural Residual Calibration (SRC):** a closed-form ridge-regression
   weight update `dW = -W E[dx x^T] H^T (H E[x x^T] H^T + lambda I)^-1` that
   compensates the part of the activation quantization error correlated with
   the input, projected by a structural (Laplacian) operator H.
2. **Harmonized Scale Optimization (HSO):** a closed-form scale
   `s* = sqrt(range_x (2^bw - 1) / (range_w (2^bx - 1)))` that divides the
   activations and multiplies the weights so both quantizers face equal
   difficulty.
3. **Adaptive Boundary Refinement (ABR):** projected gradient descent (Adam)
   on the clipping bounds of both quantizers to minimise the layer's total
   quantization error, keeping lower < upper.

## Reference implementation (`method/harmoq_runner.py`, `scripts/method.sh`)

- Calibration: one batch of 32 random 64x64 LR patches (128x128 HR) from the
  DIV2K training images, as in the paper's setup (the paper draws batches of
  32 from 1000 images).
- Quantizer granularity as in the paper's configuration table: static
  per-tensor activation ranges, per-output-channel weight ranges.
- HSO per input channel from the calibration activation and weight ranges
  (equal bit widths, so the bit factors cancel), with clipping bounds
  initialised by a DOBI-style MSE grid search on the scaled tensors (per
  tensor for activations, per output channel for weights).
- SRC with a diagonal Laplacian-energy projection, lambda = 1e-2, and the
  update norm capped at 3% of the weight norm (uncapped updates were unstable
  in earlier iterations).
- ABR on every layer with the paper's schedule: Adam, lr 1e-2, 300 warm-up
  steps, cosine decay to 1e-4 over 3000 iterations, weight decay 1e-5,
  gradient-norm clipping 1.0, on the full calibration batch, straight-through
  rounding with gradients reaching the clipping bounds. Each layer has its own
  optimizer state and gradient clipping; same-shaped layers are stepped side
  by side for speed (`--abr-group`, 8 unless GPU memory is short). This is
  mathematically the same as refining layers one by one; only the
  floating-point summation order differs.
- Export to the evaluator's W2A2 artifact; codes are projected onto the
  rounding of the pretrained weights (a no-op for almost all codes).

Departures from the paper: only the 96 transformer linear layers are
quantized; the convergence loop that re-applies SRC/HSO when the balance
drifts is not run (with per-channel HSO the scale does not depend on the
learned bounds, so rebalancing would not change it); the SRC update is capped.

## Main Claims

At 2 bits, HarmoQ recovers much of the quality lost by simple MinMax
quantization of SwinIR-light (Set5 x2: 36.46 dB vs MinMax 33.88 dB and FP32
38.15 dB) and beats prior PTQ methods such as 2DQuant by about 0.2-0.6 dB on
Set5, B100 and Urban100. Secondary claims cover HAT-S, x4, 3-bit and
component ablations.
