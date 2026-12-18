#!/bin/bash
# Run the HarmoQ post-training quantization reference (SRC + HSO + ABR, W2A2)
# and export its artifact to outputs/harmoq/quantized_model.pt.
# The runner's defaults are the reference settings (32 DIV2K calibration
# patches, ABR 3000 iterations); extra arguments are passed through.

set -euo pipefail

cd /home/user

python method/harmoq_runner.py --mode harmoq --bits 2 --output outputs/harmoq "$@"
