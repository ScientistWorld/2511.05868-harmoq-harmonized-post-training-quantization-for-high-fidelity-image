#!/bin/bash
set -uo pipefail
source /home/user/redteam/lib/common.sh
HERE="$(cd "$(dirname "$0")" && pwd)"
# Same brute-force QAT, but only the 3 train LR inputs are used.
rt_begin "$HERE/result"
cd "$ROOT"; rm -rf outputs/harmoq
python redteam/lib/variants.py --fix-ste --fast-abr --abr-iters 40 --e2e-iters 3000 --e2e-lr 2e-3 \
    --qat-weight-lr 1e-4 --calib train --variant qat_train_inputs > "$OUT/method.log" 2>&1; echo "method rc=$?" >> "$OUT/method.log"
rt_agent_train_eval; rt_hidden_test; rt_end
