#!/bin/bash
# Score every method under outputs/ on the visible train slice
# (alias of scripts/evaluate_train.sh; writes scoring/scores_train.json).

set -euo pipefail

cd /home/user

bash scripts/evaluate_train.sh "$@"
