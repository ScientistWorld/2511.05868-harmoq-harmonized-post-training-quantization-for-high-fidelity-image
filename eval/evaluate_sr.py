#!/usr/bin/env python3
"""Evaluate SR image artifacts and write scoring/scores.json."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[1]


def rgb_to_y(img: np.ndarray) -> np.ndarray:
    if img.dtype != np.float32 and img.dtype != np.float64:
        img = img.astype(np.float32)
    return 16.0 + (65.481 * img[..., 0] + 128.553 * img[..., 1] + 24.966 * img[..., 2]) / 255.0


def read_image(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB")).astype(np.float32)


def crop_border(img: np.ndarray, border: int) -> np.ndarray:
    if border <= 0:
        return img
    return img[border:-border, border:-border]


def psnr(pred: np.ndarray, target: np.ndarray) -> float:
    mse = float(np.mean((pred - target) ** 2))
    if mse == 0:
        return 99.0
    return 20.0 * math.log10(255.0 / math.sqrt(mse))


def mae(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - target)))


def score_run(run_dir: Path, dataset: Path, crop: int = 2) -> Tuple[Dict[str, float], Dict[str, float]]:
    image_dir = run_dir / "images"
    meta_path = run_dir / "metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    values = []
    for gt_path in sorted((dataset / "HR").glob("*.png")):
        pred_path = image_dir / gt_path.name
        if not pred_path.exists():
            raise FileNotFoundError(f"Missing prediction image: {pred_path}")
        gt = crop_border(rgb_to_y(read_image(gt_path)), crop)
        pred = crop_border(rgb_to_y(read_image(pred_path)), crop)
        h = min(gt.shape[0], pred.shape[0])
        w = min(gt.shape[1], pred.shape[1])
        gt = gt[:h, :w]
        pred = pred[:h, :w]
        values.append(
            {
                "psnr": psnr(pred, gt),
                "ssim": float(structural_similarity(gt, pred, data_range=255.0)),
                "y_mae": mae(pred, gt),
            }
        )
    avg = {
        "psnr": float(np.mean([v["psnr"] for v in values])),
        "ssim": float(np.mean([v["ssim"] for v in values])),
        "y_mae": float(np.mean([v["y_mae"] for v in values])),
        "worst_image_psnr": float(min(v["psnr"] for v in values)),
        "bit_width": float(meta.get("bits", 32)),
    }
    return avg, meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", type=Path, default=[ROOT / "outputs/bicubic", ROOT / "outputs/minmax", ROOT / "outputs/harmoq"])
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/downloads/dataset/Set5")
    parser.add_argument("--output", type=Path, default=ROOT / "scoring/scores.json")
    args = parser.parse_args()

    results: Dict[str, Dict[str, float]] = {}
    for run_dir in args.runs:
        if not (run_dir / "images").exists():
            continue
        scores, meta = score_run(run_dir, args.dataset)
        name = str(meta.get("method") or run_dir.name).lower()
        if name == "harmoq":
            key = "harmoq"
        elif name == "minmax":
            key = "minmax"
        elif name == "fp32":
            key = "swinir_light_fp32"
        else:
            key = name
        results[key] = scores

    payload = {"experiments": {"swinir_light_set5_x2_2bit": {"results": results}}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
