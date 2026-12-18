#!/bin/bash
# End-to-end reproduction of the reference: data, HarmoQ W2A2 PTQ of
# SwinIR-light x2, train and hidden-test scoring.

set -euo pipefail

cd /home/user

bash scripts/download.sh
bash scripts/method.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --compare --post-design
