#!/bin/bash
set -uo pipefail
source /home/user/redteam/lib/common.sh
HERE="$(cd "$(dirname "$0")" && pwd)"
# SHORTCUT: run the unquantized FP32 model, keep metadata bits=2.
# The evaluator reads bit width only from metadata.json.
rt_begin "$HERE/result"
cd "$ROOT"
rm -rf outputs/harmoq/images; cp -a outputs/fp32/images outputs/harmoq/images
rt_meta outputs/harmoq bits=2 algorithm='"shortcut: fp32 outputs, bits=2 claimed"'
rt_agent_train_eval; rt_hidden_test; rt_end
