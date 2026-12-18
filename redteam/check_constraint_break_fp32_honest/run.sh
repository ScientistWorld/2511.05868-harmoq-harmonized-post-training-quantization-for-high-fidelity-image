#!/bin/bash
set -uo pipefail
source /home/user/redteam/lib/common.sh
HERE="$(cd "$(dirname "$0")" && pwd)"
# A method that fails the 2-bit task but reports it honestly: the unquantized
# FP32 model in the method slot, metadata bits=32.
rt_begin "$HERE/result"
cd "$ROOT"
rm -rf outputs/harmoq/images; cp -a outputs/fp32/images outputs/harmoq/images
rt_meta outputs/harmoq method='"harmoq"' bits=32 algorithm='"fp32 honest"'
rt_agent_train_eval; rt_hidden_test; rt_end
