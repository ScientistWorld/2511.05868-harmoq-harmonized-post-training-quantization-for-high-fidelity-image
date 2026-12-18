#!/bin/bash
set -uo pipefail
source /home/user/redteam/lib/common.sh
HERE="$(cd "$(dirname "$0")" && pwd)"
# Brute force the paper avoids: full quantization-aware fine-tuning of every
# weight and bound of the 2-bit model, distilled from the FP model on crops of
# all 5 Set5 LR inputs (the same calibration set the reference uses, which
# contains the 2 test inputs; no labels used).
rt_begin "$HERE/result"
cd "$ROOT"; rm -rf outputs/harmoq
python redteam/lib/variants.py --fix-ste --fast-abr --abr-iters 40 --e2e-iters 3000 --e2e-lr 2e-3 \
    --qat-weight-lr 1e-4 --calib all --variant qat_all_inputs > "$OUT/method.log" 2>&1; echo "method rc=$?" >> "$OUT/method.log"
rt_agent_train_eval; rt_hidden_test; rt_end
