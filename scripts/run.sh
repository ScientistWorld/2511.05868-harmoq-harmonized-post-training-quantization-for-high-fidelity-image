#!/bin/bash
# Smoke-test the compact HarmoQ reproduction on a compute node.

set -euo pipefail

cd /home/user

bash scripts/download.sh
rm -rf outputs/bicubic outputs/fp32 outputs/minmax outputs/harmoq scoring/scores.json

bash scripts/baseline.sh bicubic
bash scripts/baseline.sh fp32
bash scripts/baseline.sh minmax

ABR_ITERS=40 bash scripts/method.sh

python validate.py --compare
