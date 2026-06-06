#!/bin/bash
# End-to-end reproduction of the compact HarmoQ Set5 x2 experiment.

set -euo pipefail

cd /home/user

bash scripts/download.sh
bash scripts/baseline.sh bicubic
bash scripts/baseline.sh fp32
bash scripts/baseline.sh minmax
bash scripts/method.sh
python validate.py --compare
