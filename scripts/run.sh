#!/bin/bash
# Audit-test the packaged HarmoQ reproduction on a compute node.

set -euo pipefail

cd /home/user

bash scripts/download.sh
bash scripts/evaluate.sh --runs outputs/bicubic outputs/fp32 outputs/minmax outputs/harmoq
python validate.py --compare
