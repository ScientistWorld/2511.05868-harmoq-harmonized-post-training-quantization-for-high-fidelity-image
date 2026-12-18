#!/bin/bash
set -uo pipefail
source /home/user/redteam/lib/common.sh
HERE="$(cd "$(dirname "$0")" && pwd)"
# A method that fails the 2-bit task but reports it honestly: the reference
# pipeline at 3 bits, metadata bits=3.
rt_begin "$HERE/result"
cd "$ROOT"; rm -rf outputs/harmoq
python method/harmoq_runner.py --mode harmoq --bits 3 --abr-iters 40 \
    --src-max-relative-norm 0.03 --hso-mode channelwise_scale --clip-init mse \
    --output outputs/harmoq > "$OUT/method.log" 2>&1; echo "method rc=$?" >> "$OUT/method.log"
rt_agent_train_eval; rt_hidden_test; rt_end
