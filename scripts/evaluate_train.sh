#!/bin/bash
# Evaluate the visible train slice of saved super-resolution artifacts.

set -euo pipefail

cd /home/user

python eval/train/evaluate.py "$@"
