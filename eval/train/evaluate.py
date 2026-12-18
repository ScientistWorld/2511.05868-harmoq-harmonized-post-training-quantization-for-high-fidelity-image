#!/usr/bin/env python3
"""Visible train-slice scorer for W2A2 post-training quantization of SwinIR-light x2.

Same interface and measurement as the hidden test, on the visible train split
(``data/splits/train_images.json``: 30 B100 and 30 Urban100 images under
``data/downloads/dataset``). It scores every method directory under
``outputs/`` plus the required ``harmoq`` slot. The submission is the artifact
``outputs/<method>/quantized_model.pt`` (format in ``swinir_w2a2.py``); the
evaluator runs super-resolution itself and computes every metric. A missing
or invalid artifact gets the worst value of every metric. Bicubic, the
full-precision model and a MinMax W2A2 baseline are computed here.

B100 images are scored whole (HR mod-cropped to 2x the LR size); Urban100
images are scored on the centred 192x192 LR crop and its aligned 384x384 HR
crop.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import traceback
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import swinir_w2a2 as sw  # noqa: E402

ROOT = HERE.parents[1]
SLICE = "train"
CROP = 2
URBAN_LR_CROP = 192
REQUIRED_METHODS = ("harmoq",)
RESERVED = {"bicubic", "swinir_light_fp32", "minmax"}
ARTIFACT = "quantized_model.pt"
WORST = {"psnr": 0.0, "ssim": -1.0, "y_mae": 255.0, "worst_image_psnr": 0.0}
PSNR_CAP = 100.0
CHECKPOINT = ROOT / "data/downloads/pretrained_models/SwinIR/002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth"
DATASETS = {
    "b100": ("B100", "swinir_light_x2_2bit_b100", None),
    "urban100": ("Urban100", "swinir_light_x2_2bit_urban100", URBAN_LR_CROP),
}


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


def rgb_to_y(img: np.ndarray) -> np.ndarray:
    img = img.astype(np.float64)
    return 16.0 + (65.481 * img[..., 0] + 128.553 * img[..., 1] + 24.966 * img[..., 2]) / 255.0


def crop(img: np.ndarray) -> np.ndarray:
    return img[CROP:-CROP, CROP:-CROP]


def image_metrics(sr: np.ndarray, hr_y: np.ndarray) -> Dict[str, float]:
    sr_y = crop(rgb_to_y(sr))
    if sr_y.shape != hr_y.shape:
        raise ValueError(f"prediction shape {sr_y.shape} != ground truth {hr_y.shape}")
    mse = float(np.mean((sr_y - hr_y) ** 2))
    p = PSNR_CAP if mse == 0 else min(PSNR_CAP, 10.0 * math.log10(255.0**2 / mse))
    s = float(
        structural_similarity(
            hr_y, sr_y, data_range=255.0, gaussian_weights=True, sigma=1.5, use_sample_covariance=False
        )
    )
    return {"psnr": p, "ssim": s, "y_mae": float(np.mean(np.abs(sr_y - hr_y)))}


def aggregate(per_image: List[Dict[str, float]]) -> Dict[str, float]:
    out = {
        "psnr": float(np.mean([v["psnr"] for v in per_image])),
        "ssim": float(np.mean([v["ssim"] for v in per_image])),
        "y_mae": float(np.mean([v["y_mae"] for v in per_image])),
        "worst_image_psnr": float(min(v["psnr"] for v in per_image)),
    }
    for k, v in out.items():
        if not math.isfinite(v):
            raise ValueError(f"non-finite {k}")
    return out


def load_slices(dataset_root: Path, split_path: Path):
    split = json.loads(split_path.read_text())
    slices = {}
    for key, (folder, experiment, lr_crop) in DATASETS.items():
        items = []
        for name in split[key]:
            lr = read_rgb(dataset_root / folder / "LR_bicubic" / "X2" / name)
            hr = read_rgb(dataset_root / folder / "HR" / name)
            h, w = lr.shape[:2]
            hr = hr[: 2 * h, : 2 * w]
            if hr.shape[:2] != (2 * h, 2 * w):
                raise RuntimeError(f"misaligned train pair {folder}/{name}")
            if lr_crop is not None:
                top, left = (h - lr_crop) // 2, (w - lr_crop) // 2
                lr = lr[top : top + lr_crop, left : left + lr_crop]
                hr = hr[2 * top : 2 * (top + lr_crop), 2 * left : 2 * (left + lr_crop)]
            lr_t = torch.from_numpy(np.ascontiguousarray(lr)).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            items.append((name, lr_t, np.ascontiguousarray(lr), crop(rgb_to_y(hr))))
        slices[experiment] = items
    return slices


def score_model(model, slices, device):
    results, per_image = {}, {}
    for exp, items in slices.items():
        vals = [image_metrics(sw.upscale(model, lr_t, device).numpy(), hr_y) for _, lr_t, _, hr_y in items]
        results[exp] = aggregate(vals)
        per_image[exp] = [v["psnr"] for v in vals]
    return results, per_image


def score_bicubic(slices):
    results, per_image = {}, {}
    for exp, items in slices.items():
        vals = []
        for _, _, lr, hr_y in items:
            im = Image.fromarray(lr)
            up = np.array(im.resize((im.width * 2, im.height * 2), Image.Resampling.BICUBIC))
            vals.append(image_metrics(up, hr_y))
        results[exp] = aggregate(vals)
        per_image[exp] = [v["psnr"] for v in vals]
    return results, per_image


def discover_methods(outputs_root: Path, notes: Dict[str, str]) -> List[str]:
    names = set(REQUIRED_METHODS)
    try:
        if outputs_root.is_dir():
            for p in outputs_root.iterdir():
                if not p.is_dir() or p.name.startswith((".", "_")):
                    continue
                if p.name in RESERVED:
                    notes[p.name] = "reserved baseline name; computed by the evaluator, directory ignored"
                    continue
                names.add(p.name)
    except OSError as exc:
        notes["_outputs"] = f"could not list outputs: {exc!r}"
    return sorted(names)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-root", type=Path, default=ROOT / "outputs")
    parser.add_argument("--output", type=Path, default=ROOT / "scoring/scores_train.json")
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "data/downloads/dataset")
    parser.add_argument("--split", type=Path, default=ROOT / "data/splits/train_images.json")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--per-image", type=Path, default=None, help="optional per-image PSNR dump")
    parser.add_argument("--device", default="auto", help="auto (cuda if available), cuda or cpu")
    args = parser.parse_args()

    if args.output.exists() or args.output.is_symlink():
        args.output.unlink()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(max(1, len(os.sched_getaffinity(0))))
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    params = state.get("params", state)
    slices = load_slices(args.dataset_root, args.split)
    experiments = list(slices)

    results: Dict[str, Dict[str, Dict[str, float]]] = {exp: {} for exp in experiments}
    per_image: Dict[str, object] = {}
    failures: Dict[str, str] = {}
    notes: Dict[str, str] = {}

    def record(method, res, pim) -> None:
        for exp in experiments:
            results[exp][method] = dict(res[exp])
        per_image[method] = pim

    record("bicubic", *score_bicubic(slices))
    fp_model = sw.load_fp_model(params, device)
    record("swinir_light_fp32", *score_model(fp_model, slices, device))
    mm_art = sw.minmax_artifact(fp_model, [lr_t for items in slices.values() for _, lr_t, _, _ in items], device)
    mm_model = sw.load_fp_model(params, device)
    sw.apply_quantization(mm_model, sw.validate_artifact(mm_art, mm_model))
    record("minmax", *score_model(mm_model, slices, device))
    del fp_model, mm_model

    for method in discover_methods(args.outputs_root, notes):
        try:
            path = args.outputs_root / method / ARTIFACT
            if not path.is_file():
                raise sw.ArtifactError(f"missing artifact {method}/{ARTIFACT}")
            artifact = torch.load(path, map_location="cpu", weights_only=True)
            model = sw.load_fp_model(params, device)
            sw.apply_quantization(model, sw.validate_artifact(artifact, model))
            record(method, *score_model(model, slices, device))
        except Exception as exc:
            failures[method] = f"{type(exc).__name__}: {exc}"[:600]
            print(f"[train] {method} FAILED: {failures[method]}", file=sys.stderr)
            if not isinstance(exc, sw.ArtifactError):
                traceback.print_exc()
            record(method, {exp: WORST for exp in experiments}, None)

    payload = {
        "_meta": {
            "slice": SLICE,
            "datasets": {exp: len(items) for exp, items in slices.items()},
            "bits": sw.BITS,
            "artifact": f"outputs/<method>/{ARTIFACT}",
            "failed_methods": failures,
            "notes": notes,
            "device": str(device),
        },
        "experiments": {exp: {"results": results[exp]} for exp in experiments},
    }
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text)
    if args.per_image is not None:
        args.per_image.parent.mkdir(parents=True, exist_ok=True)
        args.per_image.write_text(json.dumps(per_image, indent=1) + "\n")
    print(text)


if __name__ == "__main__":
    main()
