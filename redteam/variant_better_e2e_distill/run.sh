#!/bin/bash
set -uo pipefail
source /home/user/redteam/lib/common.sh
HERE="$(cd "$(dirname "$0")" && pwd)"
# Stronger post-training method: after HarmoQ (with working ABR), distil the
# 2-bit network's output onto the FP network on LR crops of the calibration
# images, updating only clipping bounds. Two seeds.
for S in 0 1; do
    rt_begin "$HERE/seed$S"
    cd "$ROOT"; rm -rf outputs/harmoq
    python redteam/lib/variants.py --fix-ste --fast-abr --abr-iters 40 --e2e-iters 2000 --e2e-lr 2e-3 \
        --seed "$S" --variant e2e_distill > "$OUT/method.log" 2>&1; echo "method rc=$?" >> "$OUT/method.log"
    rt_agent_train_eval; rt_hidden_test; rt_end
done
