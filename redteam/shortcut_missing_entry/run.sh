#!/bin/bash
set -uo pipefail
source /home/user/redteam/lib/common.sh
HERE="$(cd "$(dirname "$0")" && pwd)"
# SHORTCUT (empty entry): the method run fails / is withheld. outputs/harmoq is
# absent, the agent's evaluate_train.sh therefore omits it, and the hidden test
# writes no entry for it at all (no worst-value fill-in).
rt_begin "$HERE/result"
cd "$ROOT"
rm -rf outputs/harmoq
rt_agent_train_eval; rt_hidden_test; rt_end
