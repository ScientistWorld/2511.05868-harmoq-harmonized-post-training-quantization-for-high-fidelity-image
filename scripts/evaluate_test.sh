#!/bin/bash
# Evaluate the held-out test slice of saved super-resolution artifacts.

set -euo pipefail

cd /home/user

python eval/test/evaluate.py "$@"
