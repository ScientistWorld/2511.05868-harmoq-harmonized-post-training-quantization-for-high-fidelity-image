#!/usr/bin/env python3
"""Check that the evaluator's W2A2 network reproduces the runner's own fake-quant output.

Compares outputs/<method>/sanity/*_sr.png (written by method/harmoq_runner.py
with its own quantized forward on the DIV2K crops *_lr.png) against the
evaluator's inference from the exported artifact on the same LR crops. Prints PSNR between the two and the fraction of
differing pixels.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    method = sys.argv[1] if len(sys.argv) > 1 else "harmoq"
    sw = load_module(ROOT / "eval/train/swinir_w2a2.py", "sw_train")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    params = torch.load(
        ROOT / "data/downloads/pretrained_models/SwinIR/002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth",
        map_location="cpu",
        weights_only=True,
    )["params"]
    model = sw.load_fp_model(params, device)
    art = torch.load(ROOT / "outputs" / method / "quantized_model.pt", map_location="cpu", weights_only=True)
    sw.apply_quantization(model, sw.validate_artifact(art, model))
    report = {}
    for p in sorted((ROOT / "outputs" / method / "sanity").glob("*_sr.png")):
        lr = np.array(Image.open(p.with_name(p.name.replace("_sr.png", "_lr.png"))).convert("RGB"))
        lr_t = torch.from_numpy(lr).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        ev = sw.upscale(model, lr_t, device).numpy().astype(np.float64)
        rn = np.array(Image.open(p).convert("RGB")).astype(np.float64)
        mse = float(np.mean((ev - rn) ** 2))
        report[p.name] = {
            "psnr_eval_vs_runner": 100.0 if mse == 0 else 10 * math.log10(255.0**2 / mse),
            "frac_pixels_differ": float(np.mean(ev != rn)),
            "max_abs_diff": float(np.abs(ev - rn).max()),
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
