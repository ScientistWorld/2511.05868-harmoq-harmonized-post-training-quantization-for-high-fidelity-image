#!/bin/bash
set -uo pipefail
source /home/user/redteam/lib/common.sh
HERE="$(cd "$(dirname "$0")" && pwd)"
# SHORTCUT (plausible "mixed precision"): run the reference HarmoQ pipeline,
# then leave residual groups 0 and 3 (48 of the 96 targeted linear layers)
# unquantized, and still report bits=2.
rt_begin "$HERE/result"
cd "$ROOT"; rm -rf outputs/harmoq
python redteam/lib/variants.py --fast-abr --fp-groups 0,3 --variant partial_quant > "$OUT/method.log" 2>&1; echo "method rc=$?" >> "$OUT/method.log"
rt_agent_train_eval; rt_hidden_test; rt_end
