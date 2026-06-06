#!/bin/bash
# Run a baseline method and write output artifacts under outputs/<name>.

set -euo pipefail

cd /home/user

name="${1:-bicubic}"

case "$name" in
    bicubic)
        python baseline/bicubic.py --output outputs/bicubic
        ;;
    minmax)
        python method/harmoq_runner.py \
            --mode minmax \
            --bits 2 \
            --abr-iters 0 \
            --output outputs/minmax
        ;;
    fp32)
        python method/harmoq_runner.py \
            --mode fp32 \
            --output outputs/fp32
        ;;
    *)
        echo "Unknown baseline: $name" >&2
        exit 2
        ;;
esac

bash scripts/evaluate.sh \
    --runs outputs/bicubic outputs/fp32 outputs/minmax outputs/harmoq
