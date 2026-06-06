# Overview

- **Paper ID:** 2511.05868
- **Title:** HarmoQ: Harmonized Post-Training Quantization for High-Fidelity Image Super-Resolution
- **Domain:** Computer Vision / Image Super-Resolution / Model Quantization
- **TL;DR:** HarmoQ quantizes pretrained super-resolution networks to very low bit widths by coordinating residual correction, scale balancing, and clipping-bound optimization.

## Short Summary

The paper studies post-training quantization for super-resolution models, where
2-bit quantization usually destroys high-frequency reconstruction quality. It
proposes HarmoQ, a calibration pipeline designed to reduce the coupled effects
of activation and weight quantization noise. The compact reproduction focuses on
the paper's SwinIR-light Set5 x2 2-bit result, comparing bicubic resizing,
full-precision SwinIR-light, simple MinMax quantization, and HarmoQ.

## Key Results

- The paper reports that HarmoQ substantially improves over simple 2-bit MinMax
  quantization on SwinIR-light Set5 x2.
- The headline constraint is low precision: targeted layers use 2-bit
  quantized weights and activations.
- This workspace evaluates quality with PSNR and SSIM and checks bit width as a
  constraint metric.
