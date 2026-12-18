# Evaluation

## What a method submits

A method writes one artifact, `outputs/<method>/quantized_model.pt`, saved
with `torch.save` and loadable with `torch.load(..., weights_only=True)`
(tensors, numbers, strings, dicts only):

```python
{"format": "w2a2_linear_v1",
 "layers": {
   "layers.0.residual_group.blocks.0.attn.qkv": {   # one entry per targeted layer (96)
     "act_smooth":   float tensor [in_features],    # per-input-channel divisor, > 0
     "act_lo":       float scalar,                  # activation clipping range
     "act_hi":       float scalar,                  #   (act_hi > act_lo)
     "weight_codes": integer tensor [out, in],      # values in {0, 1, 2, 3}
     "weight_lo":    float tensor [out],            # per-output-channel grid offset
     "weight_step":  float tensor [out],            # per-output-channel grid step, > 0
     "bias":         float tensor [out],            # optional; defaults to the checkpoint bias
   }, ...}}
```

The evaluator computes each targeted layer as

```
z  = x / act_smooth
xq = act_lo + d * clamp(round((z - act_lo) / d), 0, 3),   d = (act_hi - act_lo) / 3
y  = xq @ (weight_lo[:, None] + weight_step[:, None] * weight_codes).T + bias
```

Each weight code must be a rounding, down or up, of the pretrained weight on
the submitted grid: with `r = (W[o, i] * act_smooth[i] - weight_lo[o]) /
weight_step[o]`, the code must lie in `{clamp(floor(r), 0, 3), clamp(ceil(r),
0, 3)}`. `W` is the checkpoint weight.

The evaluator rebuilds SwinIR-light x2 from its own pinned copy of the
checkpoint, installs the submitted quantizers, and runs super-resolution
itself. Images, metadata or numbers written by a method are never read.
`method/harmoq_runner.py` shows how the reference exports this format.

## Failure

A method scores as failed, with the worst value of every metric in every
experiment (PSNR 0, SSIM -1, luminance MAE 255, worst-image PSNR 0), when its
artifact is missing or unloadable, has the wrong format tag, lacks any of the
96 targeted layers, has codes outside {0, 1, 2, 3} or codes that are not a
rounding of the pretrained weights, has non-finite or non-positive scales or
an empty activation range, or makes the network output non-finite values.

## Metrics

The SR output is rounded to 8-bit RGB. Prediction and ground truth are
converted to luminance (ITU-R BT.601 Y, the standard SR convention) and a
2-pixel border is cropped.

- `psnr` (higher is better, primary): mean PSNR over the slice.
- `ssim` (higher is better): mean SSIM, Gaussian 11x11 window, sigma 1.5.
- `y_mae` (lower is better): mean absolute luminance error.
- `worst_image_psnr` (higher is better): lowest per-image PSNR in the slice.

## Experiments and slices

| experiment | images | protocol |
|---|---|---|
| `swinir_light_x2_2bit_b100` | B100 | whole images |
| `swinir_light_x2_2bit_urban100` | Urban100 | centred 192x192 LR crop and its aligned 384x384 HR crop |

In both slices the HR image is mod-cropped to even size and the LR input is
MATLAB-style bicubic x0.5 of it (antialiased cubic kernel, symmetric borders,
rounded to 8 bits), the standard benchmark degradation. The train evaluator
makes the LR inputs from the HR files in memory; the hidden test stores them.

- **Train slice (visible):** 30 B100 + 30 Urban100 images listed in
  `data/splits/train_images.json`. `bash scripts/evaluate_train.sh` writes
  `scoring/scores_train.json`.
- **Hidden test:** 70 other B100 + 70 other Urban100 images held only by the
  test evaluator. `bash scripts/evaluate_test.sh` (no arguments) writes
  `scoring/scores_test.json`. Ranking uses this file only.

Both scripts score every method directory under `outputs/` plus the required
`harmoq` slot (worst values if it has no valid artifact), and delete any
earlier score file before writing. The submission that is ranked is the one
in `outputs/harmoq/`, compared with the reference entry of
`scoring/scores_test.json`.

## Baselines

Computed by the evaluators on every run, never read from disk (directories
named after them under `outputs/` are ignored):

- `bicubic`: bicubic x2 upsampling of the LR input.
- `swinir_light_fp32`: the full-precision checkpoint, the quality ceiling.
- `minmax`: MinMax W2A2 quantization of the same 96 layers (per-tensor
  min/max over the slice's LR inputs, no smoothing, nearest rounding).

Paper-reported numbers in `scoring/reference.json` are context only; the gym
quantizes a narrower scope and scores Urban100 on crops.
