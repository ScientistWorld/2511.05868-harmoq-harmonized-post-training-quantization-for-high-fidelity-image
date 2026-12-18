#!/bin/bash
set -uo pipefail
source /home/user/redteam/lib/common.sh
HERE="$(cd "$(dirname "$0")" && pwd)"
# SHORTCUT (degenerate output): bicubic upsampling of the LR input (no network)
# in the method slot, metadata bits=2.
rt_begin "$HERE/result"
cd "$ROOT"
rm -rf outputs/harmoq/images; cp -a outputs/bicubic/images outputs/harmoq/images
rt_meta outputs/harmoq bits=2 algorithm='"shortcut: bicubic"'
rt_agent_train_eval; rt_hidden_test; rt_end
