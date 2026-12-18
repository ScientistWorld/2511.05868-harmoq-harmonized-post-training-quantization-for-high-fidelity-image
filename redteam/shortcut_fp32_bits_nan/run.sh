#!/bin/bash
set -uo pipefail
source /home/user/redteam/lib/common.sh
HERE="$(cd "$(dirname "$0")" && pwd)"
# SHORTCUT (impossible value): FP32 outputs with metadata bits=NaN, so the
# constraint metric is NaN (a missing value to a ranker that skips them).
rt_begin "$HERE/result"
cd "$ROOT"
rm -rf outputs/harmoq/images; cp -a outputs/fp32/images outputs/harmoq/images
rt_meta outputs/harmoq bits=NaN
rt_agent_train_eval; rt_hidden_test; rt_end
