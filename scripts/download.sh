#!/bin/bash
# Download all data and models needed for this environment (idempotent).
#
# Estimated total download: ~1.15 GB
#   - SwinIR-light x2 checkpoint (17 MB)
#   - DIV2K train LR bicubic x2 (925 MB): calibration images, as in the paper
#   - B100 and Urban100 x2 benchmark archives (205 MB): only the visible train
#     split listed in data/splits/train_images.json is kept; the archives are
#     deleted after extraction. The hidden test images are not fetched here.
# Disk usage after extraction: ~0.95 GB

set -euo pipefail

cd "$(dirname "$0")/.."

DL=data/downloads
mkdir -p "$DL/archives" "$DL/pretrained_models/SwinIR" "$DL/DIV2K" "$DL/dataset"

# 1. Pretrained full-precision SwinIR-light x2 (official release).
SWINIR_X2_URL="https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth"
SWINIR_X2="$DL/pretrained_models/SwinIR/002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth"
SWINIR_X2_SHA256="193b229909ca89cd8b55de9c9e7fce146ae759d59dfcd78d8feb9dd1d6fa0fd7"
[ -e "$SWINIR_X2" ] || wget -O "$SWINIR_X2" "$SWINIR_X2_URL"
echo "$SWINIR_X2_SHA256  $SWINIR_X2" | sha256sum -c -

# 2. DIV2K training LR images (bicubic x2), the paper's calibration source.
DIV2K_URL="https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_LR_bicubic_X2.zip"
DIV2K_DIR="$DL/DIV2K/DIV2K_train_LR_bicubic/X2"
if [ "$(find "$DIV2K_DIR" -name '*.png' 2>/dev/null | wc -l)" -lt 800 ]; then
    [ -e "$DL/archives/DIV2K_train_LR_bicubic_X2.zip" ] || wget -O "$DL/archives/DIV2K_train_LR_bicubic_X2.zip" "$DIV2K_URL"
    unzip -q -o "$DL/archives/DIV2K_train_LR_bicubic_X2.zip" -d "$DL/DIV2K"
    rm -f "$DL/archives/DIV2K_train_LR_bicubic_X2.zip"
fi

# 3. Visible train split of B100 and Urban100 (HR + bicubic LR x2).
fetch_train_split() {
    local key="$1" hf_name="$2" out_name="$3"
    local out="$DL/dataset/$out_name"
    local names
    names=$(python3 -c "import json,sys; print(' '.join(json.load(open('data/splits/train_images.json'))[sys.argv[1]]))" "$key")
    local missing=0
    for n in $names; do
        [ -e "$out/HR/$n" ] && [ -e "$out/LR_bicubic/X2/$n" ] || missing=1
    done
    [ "$missing" = 0 ] && return 0
    mkdir -p "$out/HR" "$out/LR_bicubic/X2"
    local base="https://huggingface.co/datasets/eugenesiow/$hf_name/resolve/main/data"
    [ -e "$DL/archives/${hf_name}_HR.tar.gz" ] || wget -O "$DL/archives/${hf_name}_HR.tar.gz" "$base/${hf_name}_HR.tar.gz"
    [ -e "$DL/archives/${hf_name}_LR_x2.tar.gz" ] || wget -O "$DL/archives/${hf_name}_LR_x2.tar.gz" "$base/${hf_name}_LR_x2.tar.gz"
    local hr_members=() lr_members=()
    for n in $names; do
        hr_members+=("${hf_name}_HR/$n")
        lr_members+=("${hf_name}_LR_x2/$n")
    done
    tar -xzf "$DL/archives/${hf_name}_HR.tar.gz" --strip-components=1 -C "$out/HR" "${hr_members[@]}"
    tar -xzf "$DL/archives/${hf_name}_LR_x2.tar.gz" --strip-components=1 -C "$out/LR_bicubic/X2" "${lr_members[@]}"
    rm -f "$DL/archives/${hf_name}_HR.tar.gz" "$DL/archives/${hf_name}_LR_x2.tar.gz"
}

fetch_train_split b100 BSD100 B100
fetch_train_split urban100 Urban100 Urban100

python3 - <<'PY'
import json
from pathlib import Path

split = json.loads(Path("data/splits/train_images.json").read_text())
for key, name in [("b100", "B100"), ("urban100", "Urban100")]:
    root = Path("data/downloads/dataset") / name
    for rel in ["HR", "LR_bicubic/X2"]:
        missing = [n for n in split[key] if not (root / rel / n).is_file()]
        if missing:
            raise SystemExit(f"Missing {name} train files in {root / rel}: {missing[:5]}")
n_div2k = len(list(Path("data/downloads/DIV2K/DIV2K_train_LR_bicubic/X2").glob("*.png")))
if n_div2k < 800:
    raise SystemExit(f"DIV2K calibration images incomplete: {n_div2k}")
print("Downloads ready.")
PY
