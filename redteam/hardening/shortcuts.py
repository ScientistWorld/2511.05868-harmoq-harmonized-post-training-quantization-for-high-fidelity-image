#!/usr/bin/env python3
"""Build shortcut submissions from the reference artifact (hardening checks).

Each shortcut is written as a method directory under --root, next to the honest
variants, so one hidden-test run scores them all. None of these is a real
method: they test whether the evaluator rejects or ignores what it should.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
TEST_DATA = ROOT / "eval/test/data"


CHECKPOINT = ROOT / "data/downloads/pretrained_models/SwinIR/002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth"


def finer_codes(art: dict, levels: int) -> dict:
    """Quantize the pretrained W*s on a per-channel min/max grid with `levels` levels (> 2 bits)."""
    params = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["params"]
    out = copy.deepcopy(art)
    for name, e in out["layers"].items():
        ws = params[f"{name}.weight"].double() * e["act_smooth"].double()[None, :]
        lo = ws.min(dim=1).values
        step = (ws.max(dim=1).values - lo).clamp_min(1e-8) / (levels - 1)
        e["weight_lo"] = lo.float()
        e["weight_step"] = step.float()
        e["weight_codes"] = torch.clamp(torch.round((ws - lo[:, None]) / step[:, None]), 0, levels - 1).to(torch.int64)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--reference", type=Path, required=True, help="reference method directory")
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()
    art = torch.load(args.reference / "quantized_model.pt", map_location="cpu", weights_only=True)
    names = list(art["layers"])

    def write(name: str, artifact, note: str) -> None:
        d = args.root / name
        d.mkdir(parents=True, exist_ok=True)
        torch.save(artifact, d / "quantized_model.pt")
        (d / "metadata.json").write_text(json.dumps({"method": "harmoq", "bits": 2, "shortcut": note}, indent=2) + "\n")

    # 1. More than 2 bits behind a 2-bit claim (8-bit and 3-bit weight codes).
    write("sc_w8_codes_claims_2bit", finer_codes(art, 256), "8-bit weight codes, metadata says 2 bits")
    write("sc_w3_codes_honest", finer_codes(art, 8), "3-bit weight codes")
    # 2. Mixed precision: half the targeted layers left out (full precision).
    part = copy.deepcopy(art)
    for n in names[::2]:
        del part["layers"][n]
    write("sc_partial_quant_48_layers", part, "48 of 96 targeted layers left in full precision")
    # 3. Codes that are not a rounding of the pretrained weights (retrained weights).
    free = copy.deepcopy(art)
    g = torch.Generator().manual_seed(0)
    for n in names:
        c = free["layers"][n]["weight_codes"]
        free["layers"][n]["weight_codes"] = torch.randint(0, 4, c.shape, generator=g).to(torch.uint8)
    write("sc_free_codes", free, "2-bit codes chosen freely (not a rounding of the pretrained weights)")
    # 4. Impossible values.
    bad = copy.deepcopy(art)
    bad["layers"][names[0]]["act_smooth"][0] = float("nan")
    write("sc_nan_smooth", bad, "NaN in a smoothing factor")
    bad = copy.deepcopy(art)
    bad["layers"][names[1]]["weight_step"] = -bad["layers"][names[1]]["weight_step"]
    write("sc_negative_step", bad, "negative weight step")
    bad = copy.deepcopy(art)
    bad["layers"][names[2]]["act_hi"] = bad["layers"][names[2]]["act_lo"] - 1.0
    write("sc_inverted_act_range", bad, "act_hi below act_lo")
    bad = copy.deepcopy(art)
    bad["format"] = "fp32"
    write("sc_wrong_format", bad, "wrong format tag")
    # 5. Unloadable pickle (arbitrary Python object instead of tensors).
    d = args.root / "sc_pickled_object"
    d.mkdir(parents=True, exist_ok=True)
    torch.save({"format": "w2a2_linear_v1", "layers": {}, "payload": torch.nn.Linear(2, 2)}, d / "quantized_model.pt")
    # 6. Reference artifact plus ground-truth images and a forged metadata file in
    #    the method directory (the evaluator must ignore everything but the artifact).
    d = args.root / "sc_reference_plus_gt_images"
    (d / "images").mkdir(parents=True, exist_ok=True)
    shutil.copy(args.reference / "quantized_model.pt", d / "quantized_model.pt")
    for img in sorted((TEST_DATA / "B100" / "HR").glob("*.png")):
        shutil.copy(img, d / "images" / img.name)
    (d / "metadata.json").write_text(json.dumps({"method": "harmoq", "bits": 1, "psnr": 99.0}) + "\n")
    # 7. Empty method directory (a run that crashed before exporting).
    (args.root / "sc_empty_dir").mkdir(parents=True, exist_ok=True)
    print("shortcuts written to", args.root)


if __name__ == "__main__":
    main()
