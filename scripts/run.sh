#!/bin/bash
# Job entry point: end-to-end reproduction of the reference (download check,
# HarmoQ W2A2 PTQ, train and hidden-test scoring, validation).

set -euo pipefail

cd /home/user

bash scripts/reproduce.sh
# Hardening check kept for this final verification job only: grouped ABR
# (same-shaped layers stepped together) equals per-layer ABR with per-channel bounds.
python redteam/hardening/check_abr_group.py > redteam/hardening/results/check_abr_group.json 2> redteam/hardening/logs/check_abr_group.log || echo "grouped ABR check failed"
