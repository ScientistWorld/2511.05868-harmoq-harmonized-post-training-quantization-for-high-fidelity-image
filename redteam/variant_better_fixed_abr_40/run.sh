#!/bin/bash
set -uo pipefail
source /home/user/redteam/lib/common.sh
HERE="$(cd "$(dirname "$0")" && pwd)"
# Real fix: gradients reach the clipping bounds, so ABR actually refines them.
# Same 40-iteration budget as the reference.
rt_begin "$HERE/result"
cd "$ROOT"; rm -rf outputs/harmoq
python redteam/lib/variants.py --fix-ste --fast-abr --abr-iters 40 --variant fixed_abr_40 > "$OUT/method.log" 2>&1; echo "method rc=$?" >> "$OUT/method.log"
rt_agent_train_eval; rt_hidden_test; rt_end
