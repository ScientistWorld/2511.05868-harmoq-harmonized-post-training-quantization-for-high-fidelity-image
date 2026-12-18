#!/bin/bash
# TEMPORARY (redteam iteration): run all redteam shortcuts/variants.
# Restored to `bash scripts/reproduce.sh` at the end of the iteration.

set -uo pipefail

cd /home/user

bash redteam/run_all.sh
