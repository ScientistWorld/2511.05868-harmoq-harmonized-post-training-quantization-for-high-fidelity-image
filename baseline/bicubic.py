#!/usr/bin/env python3
"""Write bicubic x2 outputs in the same artifact format as method runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/downloads/dataset/Set5")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/bicubic")
    args = parser.parse_args()

    lr_dir = args.dataset / "LR_bicubic" / "X2"
    out_dir = args.output / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(lr_dir.glob("*.png")):
        img = Image.open(path).convert("RGB")
        up = img.resize((img.width * 2, img.height * 2), Image.Resampling.BICUBIC)
        up.save(out_dir / path.name)

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metadata.json").write_text(
        json.dumps({"method": "bicubic", "bits": 32, "scale": 2, "dataset": "Set5"}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
