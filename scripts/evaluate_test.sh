#!/bin/bash
# Hidden test: score every method under outputs/ (each
# outputs/<method>/quantized_model.pt) plus the required harmoq slot on the
# held-out images in eval/test/data; writes scoring/scores_test.json.

set -euo pipefail

cd /home/user

python eval/test/evaluate.py "$@"
