# Research Direction

## Research Problem

Post-training quantization for image super-resolution: how to keep the
reconstruction fidelity of a pretrained SR network when its transformer
linear layers run with 2-bit weights and 2-bit activations, using only
unlabeled calibration images and modest compute.

## Core Contribution

The paper's contribution is a post-training procedure that sets quantization
parameters for weights and activations jointly rather than independently. A
scientist improving this benchmark should work on how those parameters are
chosen for the fixed pretrained model.

## Approach Scope

In scope: how calibration data is sampled and used; how clipping ranges,
per-channel smoothing and per-output-channel weight grids are chosen; which
way each weight is rounded; bias correction; layer-wise, block-wise or
network-output reconstruction objectives; better numerical optimization of any
of these. Everything must fit the W2A2 artifact contract.

## Out of Bounds

Retraining the network's weights beyond choosing their rounding (the
evaluator rejects it), changing the architecture or the full-precision parts,
a different or larger SR model, ensembles, and any use of B100 or Urban100
images outside the visible train split.
