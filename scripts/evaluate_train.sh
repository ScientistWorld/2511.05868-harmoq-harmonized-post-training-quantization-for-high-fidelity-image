#!/bin/bash
# Score every method under outputs/ (each outputs/<method>/quantized_model.pt)
# on the visible train slice; writes scoring/scores_train.json.

set -euo pipefail

cd /home/user

python eval/train/evaluate.py "$@"
