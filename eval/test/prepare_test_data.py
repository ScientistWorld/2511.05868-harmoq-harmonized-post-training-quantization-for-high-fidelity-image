#!/usr/bin/env python3
"""One-time builder of the hidden test set in eval/test/data (already run; kept for provenance).

Inputs: the public B100 and Urban100 x2 benchmark archives (HR + bicubic LR x2,
from huggingface.co/datasets/eugenesiow/{BSD100,Urban100}) extracted under
``--raw``, the official SwinIR-light x2 checkpoint, and the visible train split
``data/splits/train_images.json``. Every image that is not in the train split
becomes a test image:

* B100: full images; HR is mod-cropped to exactly 2x the LR size.
* Urban100: the centred 192x192 LR crop and the aligned 384x384 HR crop.

The pinned full-precision parameters are copied to
``swinir_light_x2_params.pt`` and every file is hashed into ``manifest.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import swinir_w2a2 as sw  # noqa: E402

ROOT = HERE.parents[1]
URBAN_LR_CROP = 192
DATASETS = {
    "b100": ("BSD100", "B100", "swinir_light_x2_2bit_b100", None),
    "urban100": ("Urban100", "Urban100", "swinir_light_x2_2bit_urban100", URBAN_LR_CROP),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, default=ROOT / "data/downloads/pretrained_models/SwinIR/002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth")
    p.add_argument("--split", type=Path, default=ROOT / "data/splits/train_images.json")
    p.add_argument("--out", type=Path, default=HERE / "data")
    args = p.parse_args()

    train = json.loads(args.split.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {"checkpoint": {}, "datasets": {}}

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    params = state.get("params", state)
    model = sw.SwinIRLight()
    keep = {k: params[k].clone().float() for k in model.state_dict()}
    ck = args.out / "swinir_light_x2_params.pt"
    torch.save(keep, ck)
    manifest["checkpoint"] = {"file": ck.name, "sha256": sha256(ck), "source_sha256": sha256(args.checkpoint)}

    for key, (raw_name, out_name, experiment, lr_crop) in DATASETS.items():
        hr_dir = args.raw / f"{raw_name}_HR"
        lr_dir = args.raw / f"{raw_name}_LR_x2"
        names = sorted(p.name for p in hr_dir.glob("*.png"))
        test_names = [n for n in names if n not in set(train[key])]
        (args.out / out_name / "HR").mkdir(parents=True, exist_ok=True)
        (args.out / out_name / "LR").mkdir(parents=True, exist_ok=True)
        items = []
        for name in test_names:
            lr = np.array(Image.open(lr_dir / name).convert("RGB"))
            hr = np.array(Image.open(hr_dir / name).convert("RGB"))
            h, w = lr.shape[:2]
            hr = hr[: 2 * h, : 2 * w]
            assert hr.shape[:2] == (2 * h, 2 * w), name
            if lr_crop is not None:
                top, left = (h - lr_crop) // 2, (w - lr_crop) // 2
                lr = lr[top : top + lr_crop, left : left + lr_crop]
                hr = hr[2 * top : 2 * (top + lr_crop), 2 * left : 2 * (left + lr_crop)]
            lr_rel = f"{out_name}/LR/{name}"
            hr_rel = f"{out_name}/HR/{name}"
            Image.fromarray(np.ascontiguousarray(lr)).save(args.out / lr_rel, optimize=True)
            Image.fromarray(np.ascontiguousarray(hr)).save(args.out / hr_rel, optimize=True)
            items.append(
                {
                    "name": name,
                    "lr": lr_rel,
                    "hr": hr_rel,
                    "lr_sha256": sha256(args.out / lr_rel),
                    "hr_sha256": sha256(args.out / hr_rel),
                }
            )
        manifest["datasets"][key] = {"experiment": experiment, "source": f"eugenesiow/{raw_name}", "lr_center_crop": lr_crop, "images": items}
        print(f"{key}: {len(items)} test images")
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")


if __name__ == "__main__":
    main()
