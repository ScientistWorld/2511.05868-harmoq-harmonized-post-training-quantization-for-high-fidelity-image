# Overview

- **Paper ID:** 2511.05868
- **Title:** HarmoQ: Harmonized Post-Training Quantization for High-Fidelity Image Super-Resolution
- **Domain:** Computer Vision / Image Super-Resolution / Model Quantization
- **TL;DR:** HarmoQ quantizes pretrained super-resolution networks to very low bit widths by coordinating residual correction, scale balancing, and clipping-bound optimization.

## Short Summary

The paper studies post-training quantization (PTQ) for super-resolution
models, where 2-bit quantization usually destroys high-frequency detail. This
gym quantizes the 96 transformer linear layers of the released SwinIR-light x2
model to 2-bit weights and activations and scores the result on held-out B100
and Urban100 images. A method submits only the quantizers and integer weight
codes; the evaluator runs the network itself and enforces the 2-bit,
post-training contract.

## Key Results

- The paper reports that HarmoQ substantially improves over MinMax 2-bit
  quantization of SwinIR-light and over prior PTQ methods (Table 1).
- The reference reproduction (HarmoQ calibrated on DIV2K patches) clearly
  beats the evaluator's MinMax 2-bit baseline on both benchmarks while
  staying well below full precision; see `scoring/scores_test.json`.
- Quality is measured with luminance PSNR, SSIM, luminance MAE and the
  worst-image PSNR; the 2-bit precision is a hard constraint, not a metric.
