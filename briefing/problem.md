# Problem Definition

## Research Question

Can a pretrained image super-resolution network be quantized to very low
precision while preserving high reconstruction quality on standard
single-image super-resolution benchmarks?

The benchmark task is x2 super-resolution: given a low-resolution input image,
produce a high-resolution RGB image aligned with the ground-truth target. The
main challenge is that 2-bit post-training quantization introduces activation
and weight noise that can severely degrade fine image details.

## Why It Matters

Super-resolution models are useful but expensive to deploy. A successful
low-bit post-training quantization method reduces memory and arithmetic cost
without requiring full retraining, making deployment more practical on
resource-limited hardware.

## Success Criteria

A successful solution should produce super-resolved images with PSNR and SSIM
close to the full-precision model while using 2-bit quantized weights and
activations for the targeted layers. It should also beat simple quantization
baselines under the same model, dataset, scale factor, and evaluation protocol.
