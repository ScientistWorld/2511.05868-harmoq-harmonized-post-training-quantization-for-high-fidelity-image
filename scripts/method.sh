#!/bin/bash
# Run the HarmoQ post-training quantization method and score artifacts.

set -euo pipefail

cd /home/user

ABR_ITERS="${ABR_ITERS:-40}"
SRC_MAX_RELATIVE_NORM="${SRC_MAX_RELATIVE_NORM:-0.03}"

python method/harmoq_runner.py \
    --mode harmoq \
    --bits 2 \
    --abr-iters "$ABR_ITERS" \
    --src-max-relative-norm "$SRC_MAX_RELATIVE_NORM" \
    --hso-mode channelwise_scale \
    --clip-init mse \
    --output outputs/harmoq

bash scripts/evaluate.sh \
    --runs outputs/bicubic outputs/fp32 outputs/minmax outputs/harmoq
