#!/bin/bash
# Standard evaluator for super-resolution output artifacts.

set -euo pipefail

cd /home/user

python eval/evaluate_sr.py "$@"
