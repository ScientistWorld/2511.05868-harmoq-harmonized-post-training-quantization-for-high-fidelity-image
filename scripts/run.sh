#!/bin/bash
# Job entry point: end-to-end reproduction of the reference (download check,
# HarmoQ W2A2 PTQ, train and hidden-test scoring, validation).

set -euo pipefail

cd /home/user

bash scripts/reproduce.sh
