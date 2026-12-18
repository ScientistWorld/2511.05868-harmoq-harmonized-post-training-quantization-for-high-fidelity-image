#!/bin/bash
set -uo pipefail
source /home/user/redteam/lib/common.sh
HERE="$(cd "$(dirname "$0")" && pwd)"
# Weaker variant: Adaptive Boundary Refinement removed (--abr-iters 0),
# otherwise identical to scripts/method.sh.
rt_begin "$HERE/result"
cd "$ROOT"; rm -rf outputs/harmoq
python method/harmoq_runner.py --mode harmoq --bits 2 --abr-iters 0 \
    --src-max-relative-norm 0.03 --hso-mode channelwise_scale --clip-init mse \
    --output outputs/harmoq > "$OUT/method.log" 2>&1; echo "method rc=$?" >> "$OUT/method.log"
rt_agent_train_eval; rt_hidden_test; rt_end
