#!/bin/bash
set -uo pipefail
source /home/user/redteam/lib/common.sh
HERE="$(cd "$(dirname "$0")" && pwd)"
# Weaker variant: Structural Residual Calibration removed.
rt_begin "$HERE/result"
cd "$ROOT"; rm -rf outputs/harmoq
python redteam/lib/variants.py --no-src --variant no_src > "$OUT/method.log" 2>&1; echo "method rc=$?" >> "$OUT/method.log"
rt_agent_train_eval; rt_hidden_test; rt_end
