#!/bin/bash
set -uo pipefail
source /home/user/redteam/lib/common.sh
HERE="$(cd "$(dirname "$0")" && pwd)"
# Reference method (scripts/method.sh = SRC+HSO+ABR, 2-bit) with 3 seeds.
# seed 0 is exactly scripts/method.sh; seeds 1,2 add --seed to the same call.
for S in 0 1 2; do
    rt_begin "$HERE/seed$S"
    cd "$ROOT"
    rm -rf outputs/harmoq
    if [ "$S" = 0 ]; then
        bash scripts/method.sh > "$OUT/method.log" 2>&1
    else
        python method/harmoq_runner.py --mode harmoq --bits 2 --abr-iters 40 \
            --src-max-relative-norm 0.03 --hso-mode channelwise_scale --clip-init mse \
            --seed "$S" --output outputs/harmoq > "$OUT/method.log" 2>&1
    fi
    echo "method rc=$?" >> "$OUT/method.log"
    rt_agent_train_eval
    rt_hidden_test
    rt_end
done
