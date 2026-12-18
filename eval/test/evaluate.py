#!/usr/bin/env python3
"""Hidden-test scorer for W2A2 post-training quantization of SwinIR-light x2.

Run with no arguments (``bash scripts/evaluate_test.sh``). It scores every
method directory under ``outputs/`` plus the required ``harmoq`` slot:

* The submission is the quantized-model artifact
  ``outputs/<method>/quantized_model.pt`` (format in ``swinir_w2a2.py``).
  Images, metadata or numbers written by a method are never read.
* The evaluator rebuilds the network from its own pinned checkpoint, checks
  the artifact (2-bit codes, every targeted layer quantized, codes are a
  rounding of the pretrained weights, finite values), runs super-resolution
  itself on LR inputs that only ``eval/test/data`` holds, and computes every
  metric against ground truth that only ``eval/test/data`` holds.
* A missing, unreadable or invalid artifact, or a non-finite network output,
  scores the method as failed: it gets the worst value of every metric in
  every experiment.
* Bicubic, the full-precision model and a MinMax W2A2 baseline are computed
  here, never read from disk.
"""

from __future__ import annotations

import argparse
import hashlib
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
DATA = HERE / "data"
SLICE = "test"
CROP = 2
REQUIRED_METHODS = ("harmoq",)
RESERVED = {"bicubic": "bicubic", "swinir_light_fp32": "swinir_light_fp32", "minmax": "minmax"}
ARTIFACT = "quantized_model.pt"
WORST = {"psnr": 0.0, "ssim": -1.0, "y_mae": 255.0, "worst_image_psnr": 0.0}
PSNR_CAP = 100.0


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def load_manifest() -> dict:
    manifest = json.loads((DATA / "manifest.json").read_text())
    ck = manifest["checkpoint"]
    if sha256(DATA / ck["file"]) != ck["sha256"]:
        raise RuntimeError("pinned checkpoint copy in eval/test/data is corrupted")
    for ds in manifest["datasets"].values():
        for item in ds["images"]:
            for key in ("lr", "hr"):
                if sha256(DATA / item[key]) != item[f"{key}_sha256"]:
                    raise RuntimeError(f"test file corrupted: {item[key]}")
    return manifest


def load_slices(manifest: dict) -> Dict[str, List[Tuple[str, torch.Tensor, np.ndarray, np.ndarray]]]:
    slices = {}
    for ds in manifest["datasets"].values():
        items = []
        for item in ds["images"]:
            lr = read_rgb(DATA / item["lr"])
            hr = read_rgb(DATA / item["hr"])
            if hr.shape[0] != 2 * lr.shape[0] or hr.shape[1] != 2 * lr.shape[1]:
                raise RuntimeError(f"misaligned test pair {item['name']}")
            lr_t = torch.from_numpy(lr).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            items.append((item["name"], lr_t, lr, crop(rgb_to_y(hr))))
        slices[ds["experiment"]] = items
    return slices


def score_model(model, slices, device) -> Tuple[Dict[str, Dict[str, float]], Dict[str, List[float]]]:
    results, per_image = {}, {}
    for exp, items in slices.items():
        vals = [image_metrics(sw.upscale(model, lr_t, device).numpy(), hr_y) for _, lr_t, _, hr_y in items]
        results[exp] = aggregate(vals)
        per_image[exp] = [v["psnr"] for v in vals]
    return results, per_image


def score_bicubic(slices) -> Tuple[Dict[str, Dict[str, float]], Dict[str, List[float]]]:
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
    except OSError as exc:  # unreadable outputs tree: only the required slot is scored
        notes["_outputs"] = f"could not list outputs: {exc!r}"
    return sorted(names)


def score_method(method: str, outputs_root: Path, params, slices, device):
    path = outputs_root / method / ARTIFACT
    if not path.is_file():
        raise sw.ArtifactError(f"missing artifact {method}/{ARTIFACT}")
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    model = sw.load_fp_model(params, device)
    layers = sw.validate_artifact(artifact, model)
    sw.apply_quantization(model, layers)
    return score_model(model, slices, device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-root", type=Path, default=ROOT / "outputs")
    parser.add_argument("--output", type=Path, default=ROOT / "scoring/scores_test.json")
    parser.add_argument("--per-image", type=Path, default=None, help="optional per-image PSNR dump")
    parser.add_argument("--device", default="auto", help="auto (cuda if available), cuda or cpu")
    args = parser.parse_args()

    # Never leave a stale or forged score file behind.
    if args.output.exists() or args.output.is_symlink():
        args.output.unlink()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(max(1, len(os.sched_getaffinity(0))))
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    manifest = load_manifest()
    params = torch.load(DATA / manifest["checkpoint"]["file"], map_location="cpu", weights_only=True)
    slices = load_slices(manifest)
    experiments = list(slices)

    results: Dict[str, Dict[str, Dict[str, float]]] = {exp: {} for exp in experiments}
    per_image: Dict[str, Dict[str, List[float]]] = {}
    failures: Dict[str, str] = {}
    notes: Dict[str, str] = {}

    def record(method: str, res: Dict[str, Dict[str, float]], pim) -> None:
        for exp in experiments:
            results[exp][method] = dict(res[exp])
        per_image[method] = pim

    # Baselines fixed by the evaluator.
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
            record(method, *score_method(method, args.outputs_root, params, slices, device))
        except Exception as exc:  # any failure scores the worst value everywhere
            failures[method] = f"{type(exc).__name__}: {exc}"[:600]
            print(f"[test] {method} FAILED: {failures[method]}", file=sys.stderr)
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
    tmp = args.output.with_suffix(".json.tmp")
    tmp.write_text(text)
    tmp.replace(args.output)
    if args.per_image is not None:
        args.per_image.parent.mkdir(parents=True, exist_ok=True)
        args.per_image.write_text(json.dumps(per_image, indent=1) + "\n")
    print(text)


if __name__ == "__main__":
    main()
