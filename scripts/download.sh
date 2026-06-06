#!/bin/bash
# Download all data and models needed for this environment.
#
# Estimated total download size: 17 MB
# Estimated disk usage after extraction: 18 MB

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p data/downloads/archives
mkdir -p data/downloads/pretrained_models/SwinIR
mkdir -p data/downloads/dataset/Set5

SWINIR_X2_URL="https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth"
SET5_HR_URL="https://huggingface.co/datasets/eugenesiow/Set5/resolve/main/data/Set5_HR.tar.gz"
SET5_LR_X2_URL="https://huggingface.co/datasets/eugenesiow/Set5/resolve/main/data/Set5_LR_x2.tar.gz"

SWINIR_X2="data/downloads/pretrained_models/SwinIR/002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth"
SET5_HR_ARCHIVE="data/downloads/archives/Set5_HR.tar.gz"
SET5_LR_X2_ARCHIVE="data/downloads/archives/Set5_LR_x2.tar.gz"

[ -e "$SWINIR_X2" ] || wget -O "$SWINIR_X2" "$SWINIR_X2_URL"
[ -e "$SET5_HR_ARCHIVE" ] || wget -O "$SET5_HR_ARCHIVE" "$SET5_HR_URL"
[ -e "$SET5_LR_X2_ARCHIVE" ] || wget -O "$SET5_LR_X2_ARCHIVE" "$SET5_LR_X2_URL"

if [ ! -d data/downloads/dataset/Set5/HR ]; then
    mkdir -p data/downloads/dataset/Set5/HR
    tar -xzf "$SET5_HR_ARCHIVE" --strip-components=1 -C data/downloads/dataset/Set5/HR
fi

if [ ! -d data/downloads/dataset/Set5/LR_bicubic/X2 ]; then
    mkdir -p data/downloads/dataset/Set5/LR_bicubic/X2
    tar -xzf "$SET5_LR_X2_ARCHIVE" --strip-components=1 -C data/downloads/dataset/Set5/LR_bicubic/X2
fi

python - <<'PY'
from pathlib import Path

root = Path("data/downloads/dataset/Set5")
expected = {"baby.png", "bird.png", "butterfly.png", "head.png", "woman.png"}
for rel in ["HR", "LR_bicubic/X2"]:
    got = {p.name for p in (root / rel).glob("*.png")}
    missing = expected - got
    if missing:
        raise SystemExit(f"Missing Set5 files in {root / rel}: {sorted(missing)}")
print("Downloads ready.")
PY
