# Experiment Overview

Both experiments ask the same question on two kinds of images: after a
pretrained super-resolution network is reduced to 2-bit weights and 2-bit
activations in all of its transformer linear layers, without retraining, how
much of the full-precision reconstruction quality survives?

The evaluator, not the method, runs the quantized network: a submission only
supplies the quantizers and integer weight codes, which must respect the
2-bit, post-training contract in `briefing/evaluation.md`. A submission that
breaks the contract scores the worst value everywhere.

## swinir_light_x2_2bit_b100

Natural photographs (B100). Establishes whether the quantized model keeps
pixel accuracy (PSNR, luminance error) and structure (SSIM) on typical image
content, and whether no single image collapses (worst-image PSNR). Bicubic
upsampling, a simple MinMax 2-bit quantizer and the full-precision model
bracket the achievable range.

## swinir_light_x2_2bit_urban100

Urban scenes (Urban100, centred crops) dominated by regular edges, windows and
repeated textures. The paper reports the largest gaps between quantization
methods on this kind of structure-rich content, so this experiment checks
that a method's gain is not limited to smooth natural images.
