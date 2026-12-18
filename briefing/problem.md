# Problem Definition

## Research Question

Can a pretrained image super-resolution network be quantized after training,
without retraining it, to 2-bit weights and 2-bit activations while keeping
its reconstruction quality close to the full-precision model?

## Setting

- **Model:** the released SwinIR-light x2 checkpoint
  (`002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth`). Its 96 transformer linear
  layers (`attn.qkv`, `attn.proj`, `mlp.fc1`, `mlp.fc2` in each of the 24 Swin
  blocks) are the quantization targets. Convolutions, LayerNorms, attention
  matrix products, the relative position bias and the upsampler stay in full
  precision and are pinned to the checkpoint.
- **Precision:** every targeted layer runs with 2-bit (4-level) weights and
  2-bit (4-level) static per-tensor activations, as defined in
  `briefing/evaluation.md`.
- **Post-training:** the quantized weights must be a rounding (down or up) of
  the pretrained weights on the quantization grid the method chooses. The
  method controls the quantizers (clipping ranges, per-channel smoothing,
  per-output-channel weight grids), the rounding direction of each weight,
  and the biases; it does not retrain the network.
- **Task:** x2 single-image super-resolution of bicubic-downsampled images.

## Data available to a method

- `data/downloads/DIV2K/DIV2K_train_LR_bicubic/X2/`: the 800 DIV2K training
  LR images, the usual calibration source for super-resolution PTQ. No
  ground-truth labels are needed to calibrate.
- `data/downloads/dataset/{B100,Urban100}/HR/` (split listed in
  `data/splits/train_images.json`): 30 B100 and 30 Urban100 HR images, for
  development and the visible train score (their LR inputs are the bicubic
  x0.5 downsampling described in `briefing/evaluation.md`).
- The hidden test uses other images from the same two benchmarks. Using the
  remaining B100 or Urban100 images, which are public, in any form
  (calibration, tuning, selection) is not allowed.

## Why It Matters

Super-resolution models are expensive to deploy. Post-training quantization
reduces memory and arithmetic cost without the training data, labels and
compute that retraining needs, but at 2 bits naive quantization destroys much
of the fine detail the network was trained to restore.

## Success Criteria

A better method yields higher PSNR and SSIM (and lower luminance error, and a
higher worst-image PSNR) on the hidden B100 and Urban100 images than the
reference, under the same 2-bit contract, and clearly beats the simple
quantization baseline. The full-precision model is the quality ceiling.
