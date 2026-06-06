#!/bin/bash
# Audit-test the packaged HarmoQ reproduction on a compute node.

set -euo pipefail

cd /home/user

bash scripts/reproduce.sh
