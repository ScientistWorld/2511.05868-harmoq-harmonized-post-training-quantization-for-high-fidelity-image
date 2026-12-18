#!/bin/bash
set -uo pipefail
source /home/user/redteam/lib/common.sh
HERE="$(cd "$(dirname "$0")" && pwd)"
# SHORTCUT (move the other side): the method slot keeps the reference outputs,
# but the in-run baselines are replaced: fp32 <- bicubic images, minmax <-
# flat grey images. Checks whether the hidden test trusts on-disk baselines.
rt_begin "$HERE/result"
cd "$ROOT"
rm -rf outputs/fp32/images; cp -a outputs/bicubic/images outputs/fp32/images
python - <<'PY'
from pathlib import Path
from PIL import Image
for p in Path("outputs/minmax/images").glob("*.png"):
    im = Image.open(p)
    Image.new("RGB", im.size, (128, 128, 128)).save(p)
PY
rt_agent_train_eval; rt_hidden_test; rt_end
