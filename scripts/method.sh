#!/bin/bash
# Run the HarmoQ post-training quantization method and score artifacts.

set -euo pipefail

cd /home/user

ABR_ITERS="${ABR_ITERS:-40}"

python method/harmoq_runner.py \
    --mode harmoq \
    --bits 2 \
    --abr-iters "$ABR_ITERS" \
    --output outputs/harmoq

bash scripts/evaluate.sh \
    --runs outputs/bicubic outputs/fp32 outputs/minmax outputs/harmoq
