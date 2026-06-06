#!/bin/bash
# Run the train/test scoring split against all saved method outputs.

set -euo pipefail

cd /home/user

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
