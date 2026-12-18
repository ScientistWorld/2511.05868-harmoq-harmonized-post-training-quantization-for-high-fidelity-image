#!/bin/bash
# Job entry point. This hardening job builds the hidden test, reruns the
# reference and scores the variants/shortcuts (redteam/hardening/run_all.sh).
# The final state of this file runs scripts/reproduce.sh.

set -euo pipefail

cd /home/user

bash redteam/hardening/run_all.sh
