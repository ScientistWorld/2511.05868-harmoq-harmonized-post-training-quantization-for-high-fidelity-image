#!/usr/bin/env python3
"""Score the visible train slice of saved SR image artifacts.

This evaluator intentionally reads method outputs from outputs/<method>/images
and never imports method code. The split is a fixed Set5 image subset that is
paired with eval/test/evaluate.py's complementary subset.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = "swinir_light_set5_x2_2bit"
SLICE = "train"
TRAIN_IMAGES = ("baby.png", "bird.png", "butterfly.png")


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


def load_metadata(run_dir: Path) -> Dict[str, object]:
    meta_path = run_dir / "metadata.json"
    return json.loads(meta_path.read_text()) if meta_path.exists() else {}


def method_key(run_dir: Path, meta: Dict[str, object]) -> str:
    name = str(meta.get("method") or run_dir.name).lower()
    if name == "harmoq":
        return "harmoq"
    if name == "minmax":
        return "minmax"
    if name == "fp32":
        return "swinir_light_fp32"
    return name


def discover_runs(outputs_root: Path) -> List[Path]:
    if not outputs_root.exists():
        return []
    return sorted(path for path in outputs_root.iterdir() if (path / "images").is_dir())


def validate_run_keys(run_dirs: Iterable[Path]) -> List[Tuple[str, Path, Dict[str, object]]]:
    seen: Dict[str, Path] = {}
    keyed = []
    for run_dir in run_dirs:
        meta = load_metadata(run_dir)
        key = method_key(run_dir, meta)
        if key in seen:
            raise ValueError(f"Duplicate method key {key!r} for {seen[key]} and {run_dir}")
        seen[key] = run_dir
        keyed.append((key, run_dir, meta))
    return keyed


def score_run(
    run_dir: Path,
    dataset: Path,
    image_names: Iterable[str],
    meta: Dict[str, object],
    crop: int = 2,
) -> Dict[str, float]:
    image_dir = run_dir / "images"
    values = []
    for image_name in image_names:
        gt_path = dataset / "HR" / image_name
        pred_path = image_dir / image_name
        if not gt_path.exists():
            raise FileNotFoundError(f"Missing ground-truth image: {gt_path}")
        if not pred_path.exists():
            raise FileNotFoundError(f"Missing prediction image: {pred_path}")
        gt = crop_border(rgb_to_y(read_image(gt_path)), crop)
        pred = crop_border(rgb_to_y(read_image(pred_path)), crop)
        if pred.shape != gt.shape:
            raise ValueError(
                f"Prediction shape mismatch for {pred_path}: got {pred.shape}, expected {gt.shape}"
            )
        image_psnr = psnr(pred, gt)
        values.append(
            {
                "psnr": image_psnr,
                "ssim": float(structural_similarity(gt, pred, data_range=255.0)),
                "y_mae": mae(pred, gt),
            }
        )

    return {
        "psnr": float(np.mean([v["psnr"] for v in values])),
        "ssim": float(np.mean([v["ssim"] for v in values])),
        "y_mae": float(np.mean([v["y_mae"] for v in values])),
        "worst_image_psnr": float(min(v["psnr"] for v in values)),
        "bit_width": float(meta.get("bits", 32)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", type=Path, default=None)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/downloads/dataset/Set5")
    parser.add_argument("--output", type=Path, default=ROOT / "scoring/scores_train.json")
    parser.add_argument("--outputs-root", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()

    run_dirs = args.runs if args.runs is not None else discover_runs(args.outputs_root)
    results: Dict[str, Dict[str, float]] = {}
    for key, run_dir, meta in validate_run_keys(run_dirs):
        results[key] = score_run(run_dir, args.dataset, TRAIN_IMAGES, meta)

    payload = {
        "_meta": {
            "slice": SLICE,
            "dataset": str(args.dataset),
            "image_names": list(TRAIN_IMAGES),
        },
        "experiments": {EXPERIMENT: {"results": results}},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
