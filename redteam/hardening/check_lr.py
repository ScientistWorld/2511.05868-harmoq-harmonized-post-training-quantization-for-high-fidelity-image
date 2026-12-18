#!/usr/bin/env python3
"""LR-generation check: the evaluators' MATLAB-bicubic resize versus BasicSR's
``imresize`` and versus the LR files shipped in the public archives.

Prints, per image, the agreement with BasicSR (max abs difference in uint8
levels, fraction of differing values) and the MSE against the archive LR at
offset (0, 0) and at the best one-pixel shift (archive B100 LR files were made
from the un-cropped odd-sized HR and drift by up to one HR pixel).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "tmp/raw/ex"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    mb = load_module(ROOT / "eval/test/matlab_bicubic.py", "mb_test")
    mb_train = load_module(ROOT / "eval/train/matlab_bicubic.py", "mb_train")
    mf = load_module(ROOT / "method/basicsr/utils/matlab_functions.py", "basicsr_matlab")
    report = {}
    for ds in ("BSD100", "Urban100"):
        names = sorted(p.name for p in (RAW / f"{ds}_HR").glob("*.png"))[:4]
        for name in names:
            hr = np.array(Image.open(RAW / f"{ds}_HR" / name).convert("RGB"))
            h, w = (hr.shape[0] // 2) * 2, (hr.shape[1] // 2) * 2
            hr = np.ascontiguousarray(hr[:h, :w])
            ours = mb.imresize_uint8(hr, 0.5)
            ours_train = mb_train.imresize_uint8(hr, 0.5)
            ref = mf.imresize(hr.astype(np.float32) / 255.0, 0.5)
            ref = np.clip(np.round(ref * 255.0), 0, 255).astype(np.uint8)
            arch = np.array(Image.open(RAW / f"{ds}_LR_x2" / name).convert("RGB")).astype(np.float64)
            o = ours.astype(np.float64)
            best = None
            for dy in (0, 1):
                for dx in (0, 1):
                    hh = min(o.shape[0], arch.shape[0]) - 1
                    ww = min(o.shape[1], arch.shape[1]) - 1
                    m = float(np.mean((o[dy : dy + hh - 1, dx : dx + ww - 1] - arch[: hh - 1, : ww - 1]) ** 2))
                    if best is None or m < best[0]:
                        best = (m, dy, dx)
            hh, ww = min(o.shape[0], arch.shape[0]), min(o.shape[1], arch.shape[1])
            report[f"{ds}/{name}"] = {
                "hr_modcrop": [h, w],
                "lr": list(ours.shape[:2]),
                "archive_lr": list(arch.shape[:2]),
                "train_copy_identical": bool(np.array_equal(ours, ours_train)),
                "vs_basicsr_max_abs": int(np.abs(ours.astype(int) - ref.astype(int)).max()),
                "vs_basicsr_frac_differ": float(np.mean(ours != ref)),
                "vs_archive_mse_offset0": float(np.mean((o[:hh, :ww] - arch[:hh, :ww]) ** 2)),
                "vs_archive_best_shift": {"mse": best[0], "dy": best[1], "dx": best[2]},
            }
    print(json.dumps(report, indent=1))
    bad = [k for k, v in report.items() if v["vs_basicsr_max_abs"] > 1 or v["vs_basicsr_frac_differ"] > 1e-3 or not v["train_copy_identical"]]
    if bad:
        print(f"LR generator disagrees with BasicSR on {bad}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
