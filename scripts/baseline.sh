#!/bin/bash
# Baselines are fixed by the evaluators, not produced from outputs/:
#   bicubic            bicubic x2 upsampling of the LR input
#   swinir_light_fp32  the pinned full-precision SwinIR-light x2 checkpoint
#   minmax             MinMax W2A2 (per-tensor min/max ranges over the slice's
#                      LR inputs, no smoothing)
# Every run of evaluate_train.sh / evaluate_test.sh recomputes them; this
# script just runs the visible train evaluator.

set -euo pipefail

cd /home/user

bash scripts/evaluate_train.sh
