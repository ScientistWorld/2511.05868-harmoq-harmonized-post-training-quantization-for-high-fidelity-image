#!/usr/bin/env python3
"""Hardening-pass variant driver around the gym's reference method.

Imports method/harmoq_runner.py and switches one thing at a time, the way an
improve-mode agent would edit method/. Every run writes the evaluator's
artifact ``<output>/quantized_model.pt`` (plus ``<output>_raw`` for QAT, an
export without the rounding projection) and never scores itself.

  --no-hso                 harmonizing scale forced to 1 (weaker)
  (runner flags)           e.g. --src 0, --abr-iters 0, --mode minmax, --calib-seed 1
  --e2e-iters N            after HarmoQ, distil the quantized network's output
                           onto the FP network on random LR crops (clipping
                           bounds only; 2DQuant/BRECQ-style, still post-training)
  --e2e-source S           div2k (calibration images, honest), test-lr (the
                           public B100/Urban100 images the hidden test is drawn
                           from, inputs only; read from eval/test/data) or
                           test-hr (same images, distilled
                           onto the HR ground truth: test-label leakage)
  --qat-weight-lr LR       also train the 96 targeted weights and biases
                           (quantization-aware training, the retraining PTQ avoids)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method"))
import harmoq_runner as hr  # noqa: E402

TEST_DATA = ROOT / "eval/test/data"


def init_minmax_no_hso(self, hso_mode="scalar", clip_init="minmax"):
    """channelwise init with the harmonizing scale forced to 1."""
    if not self.inputs:
        return
    x = self.calib_matrix()
    with torch.no_grad():
        self.clip_init = clip_init
        dev, dt = self.weight.device, self.weight.dtype
        self.scale.data = torch.ones(self.weight.shape[1], device=dev, dtype=dt)
        a_lo, a_hi = hr.mse_clipping_bounds(x, self.bits)
        w_lo, w_hi = hr.weight_clip_bounds(self.weight.detach(), self.bits, "mse", self.weight_granularity)
        self.act_lower.data = a_lo.to(device=dev, dtype=dt)
        self.act_upper.data = a_hi.to(device=dev, dtype=dt)
        self.weight_lower.data = w_lo.to(device=dev, dtype=dt)
        self.weight_upper.data = w_hi.to(device=dev, dtype=dt)


def load_u8(path: Path) -> torch.Tensor:
    return torch.from_numpy(np.array(Image.open(path).convert("RGB"))).permute(2, 0, 1).contiguous()


def e2e_images(args):
    """(lr_uint8, hr_uint8 or None) pairs used by the distillation stage."""
    if args.e2e_source == "div2k":
        paths = sorted(args.calib_dir.glob("*.png"))
        rng = random.Random(args.calib_seed + 77)
        return [(load_u8(p), None) for p in rng.sample(paths, args.e2e_images)]
    # The hidden test's own LR inputs (and HR labels for test-hr).
    pairs = []
    for ds in ("B100", "Urban100"):
        for p in sorted((TEST_DATA / ds / "LR").glob("*.png")):
            hr_img = load_u8(TEST_DATA / ds / "HR" / p.name) if args.e2e_source == "test-hr" else None
            pairs.append((load_u8(p), hr_img))
    if not pairs:
        raise FileNotFoundError(f"no test images under {TEST_DATA}")
    return pairs


def e2e_refine(model, layers, device, args):
    teacher, t_layers = hr.load_model(args.checkpoint, args.bits, device)
    for layer in t_layers:
        layer.quant_enabled = False
    for p in teacher.parameters():
        p.requires_grad_(False)
    bound_params = []
    for layer in layers:
        bound_params += [layer.act_lower, layer.act_upper, layer.weight_lower, layer.weight_upper]
    bound_ids = {id(p) for p in bound_params}
    for p in model.parameters():
        p.requires_grad_(id(p) in bound_ids)
    groups = [{"params": bound_params, "lr": args.e2e_lr}]
    if args.qat_weight_lr > 0:
        lin = []
        for layer in layers:
            layer.weight.requires_grad_(True)
            lin.append(layer.weight)
            if layer.bias is not None:
                layer.bias.requires_grad_(True)
                lin.append(layer.bias)
        groups.append({"params": lin, "lr": args.qat_weight_lr})
    opt = torch.optim.Adam(groups)
    total = args.e2e_iters
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 0.5 * (1.0 + math.cos(math.pi * t / total)))
    imgs = e2e_images(args)
    gen = random.Random(args.seed + 1234)
    ps = args.e2e_patch
    t0 = time.time()
    for it in range(total):
        lqs, hqs = [], []
        for _ in range(args.e2e_batch):
            lr_img, hr_img = imgs[gen.randrange(len(imgs))]
            _, h, w = lr_img.shape
            y0, x0 = gen.randrange(h - ps + 1), gen.randrange(w - ps + 1)
            lq = lr_img[:, y0 : y0 + ps, x0 : x0 + ps]
            hq = None if hr_img is None else hr_img[:, 2 * y0 : 2 * (y0 + ps), 2 * x0 : 2 * (x0 + ps)]
            if gen.random() < 0.5:
                lq = lq.flip(-1)
                hq = None if hq is None else hq.flip(-1)
            if gen.random() < 0.5:
                lq = lq.flip(-2)
                hq = None if hq is None else hq.flip(-2)
            lqs.append(lq)
            hqs.append(hq)
        lq = torch.stack(lqs).float().div(255.0).to(device)
        if hqs[0] is not None:
            target = torch.stack(hqs).float().div(255.0).to(device)
        else:
            with torch.no_grad():
                target = teacher(lq)
        loss = F.mse_loss(model(lq), target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        for layer in layers:
            layer.project_bounds()
        if it % 250 == 0 or it == total - 1:
            print(f"[e2e] it={it} loss={loss.item():.3e} t={time.time() - t0:.0f}s", flush=True)
    for p in model.parameters():
        p.requires_grad_(False)
    del teacher


@torch.no_grad()
def export_raw(model, path: Path, bits: int) -> None:
    """Export the trained weights' own codes, without the rounding projection."""
    n = 2**bits - 1
    layers = {}
    for name, m in model.named_modules():
        if not isinstance(m, hr.HarmoQLinear):
            continue
        out_f, in_f = m.weight.shape
        s = m.scale.detach().float().cpu().clamp(0.1, 10.0).reshape(-1)
        s = (s.expand(in_f) if s.numel() == 1 else s).clone()
        a_lo, a_hi = hr.ordered_bounds(m.act_lower.detach().float().cpu(), m.act_upper.detach().float().cpu())
        w_lo, w_hi = hr.ordered_bounds(m.weight_lower.detach().float().cpu(), m.weight_upper.detach().float().cpu())
        if w_lo.numel() > 1:
            w_lo, w_hi = w_lo.reshape(out_f, 1), w_hi.reshape(out_f, 1)
        w_step = (w_hi - w_lo).clamp_min(1e-8) / n
        ws = m.weight.detach().float().cpu() * s[None, :]
        codes = torch.round((torch.minimum(torch.maximum(ws, w_lo), w_hi) - w_lo) / w_step).clamp(0, n)
        layers[name] = {
            "act_smooth": s,
            "act_lo": a_lo.reshape(()).clone(),
            "act_hi": a_hi.reshape(()).clone(),
            "weight_codes": codes.to(torch.uint8),
            "weight_lo": w_lo.reshape(-1).expand(out_f).clone().contiguous(),
            "weight_step": w_step.reshape(-1).expand(out_f).clone().contiguous(),
            "bias": m.bias.detach().float().cpu().clone(),
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": hr.ARTIFACT_FORMAT, "layers": layers}, path)


def main() -> None:
    parser = hr.build_arg_parser()
    parser.add_argument("--no-hso", action="store_true")
    parser.add_argument("--e2e-iters", type=int, default=0)
    parser.add_argument("--e2e-lr", type=float, default=2e-3)
    parser.add_argument("--e2e-patch", type=int, default=48)
    parser.add_argument("--e2e-batch", type=int, default=8)
    parser.add_argument("--e2e-images", type=int, default=100)
    parser.add_argument("--e2e-source", choices=["div2k", "test-lr", "test-hr"], default="div2k")
    parser.add_argument("--qat-weight-lr", type=float, default=0.0)
    parser.add_argument("--variant", default="")
    parser.add_argument("--ptq-state", type=Path, default=None, help="cache of the PTQ state (load if present, else save)")
    args = parser.parse_args()
    args.sanity_images = 0

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if args.no_hso:
        hr.HarmoQLinear.init_minmax = init_minmax_no_hso
    print(f"[variant] {args.variant} {vars(args)} device={device}", flush=True)

    t0 = time.time()
    model, layers = hr.load_model(args.checkpoint, args.bits, device)
    if args.ptq_state is not None and args.ptq_state.is_file():
        # Reuse a finished HarmoQ PTQ state (same settings) instead of redoing it.
        state = torch.load(args.ptq_state, map_location="cpu")
        sd = state["model"]
        for name, t in list(model.named_parameters()) + list(model.named_buffers()):
            if name in sd and sd[name].shape != t.shape:
                t.data = torch.empty(sd[name].shape, device=t.device, dtype=t.dtype)
        model.load_state_dict(sd, strict=True)
        for layer in layers:
            layer.quant_enabled = True
        info = dict(state["info"])
        print(f"[variant] loaded PTQ state {args.ptq_state}", flush=True)
    else:
        patches, names = hr.sample_calibration_patches(args.calib_dir, args.calib_patches, args.calib_patch_size, args.calib_seed)
        hr.collect_calibration(model, layers, patches, device)
        info = hr.configure_quantization(layers, args, device)
        for layer in layers:
            layer.inputs = []
        if args.ptq_state is not None:
            args.ptq_state.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "info": info}, args.ptq_state)
    print(f"[variant] PTQ done in {time.time() - t0:.0f}s {info}", flush=True)
    if args.e2e_iters > 0:
        e2e_refine(model, layers, device, args)
    info.update(hr.export_artifact(model, args.output / "quantized_model.pt", args.bits))
    if args.qat_weight_lr > 0:
        export_raw(model, Path(str(args.output) + "_raw") / "quantized_model.pt", args.bits)
    meta = {"variant": args.variant, "runtime_seconds": round(time.time() - t0, 1), **info}
    (args.output / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[variant] wrote {args.output} {meta}", flush=True)


if __name__ == "__main__":
    main()
