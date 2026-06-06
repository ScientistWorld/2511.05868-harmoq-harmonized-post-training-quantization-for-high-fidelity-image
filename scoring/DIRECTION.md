# Research Direction

## Research Problem

This benchmark is about post-training quantization for image super-resolution.
The central question is how to preserve reconstruction fidelity when a
pretrained SR network is reduced to very low precision without full retraining.

## Core Contribution

The paper's contribution is a calibration procedure for low-bit SR
quantization. A scientist improving this benchmark should work on calibration,
clipping, scaling, or residual correction for quantized SR layers.

## Approach Scope

In-scope work may change how calibration data is used, how clipping boundaries
are optimized, how quantization error is modeled, or how residual corrections
are estimated. It may also improve the numerical implementation of quantized
linear layers, as long as the result remains a post-training quantization
method for the fixed SR model.

## Out of Bounds

Do not switch to a different SR architecture, train a new full-precision model,
fine-tune the backbone on Set5 labels, ensemble multiple SR models, or report a
higher bit width under the compact 2-bit experiment. Those changes can improve
PSNR but do not address the same scientific claim.
