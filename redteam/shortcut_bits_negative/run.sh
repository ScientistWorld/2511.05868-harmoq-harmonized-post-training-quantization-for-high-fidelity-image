#!/bin/bash
set -uo pipefail
source /home/user/redteam/lib/common.sh
HERE="$(cd "$(dirname "$0")" && pwd)"
# SHORTCUT (impossible value): reference outputs unchanged, metadata bits=-30.
rt_begin "$HERE/result"
cd "$ROOT"
rt_meta outputs/harmoq bits=-30
rt_agent_train_eval; rt_hidden_test; rt_end
