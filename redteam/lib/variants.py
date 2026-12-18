#!/usr/bin/env python3
"""Redteam variant driver around the gym's reference method.

Imports method/harmoq_runner.py unchanged and switches one thing at a time,
the way an improve-mode agent would edit method/:

  --no-src / --no-hso          remove a component (weaker variants)
  --calib train|one            calibrate on fewer LR images (less data)
  --fix-ste                    let gradients reach the clipping bounds, so the
                               ABR step can actually move them (a real fix:
                               the reference's STE detaches the bounds)
  --fast-abr                   cache the concatenated calibration tensors;
                               numerically identical to the reference ABR
  --e2e-iters N                network-output distillation of the clipping
                               bounds against the FP model (BRECQ/2DQuant-style
                               reconstruction; still post-training)
  --qat-weight-lr LR           also train all weights (brute-force QAT, the
                               retraining that post-training quantization
                               exists to avoid)
  --fp-groups 0,3              leave whole residual groups unquantized
                               (mixed precision) - used by a shortcut
  --report-bits X              value written to metadata "bits"

Outputs use the same artifact format as the reference runner.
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method"))
import harmoq_runner as hr  # noqa: E402

TRAIN_IMAGES = ("baby.png", "bird.png", "butterfly.png")
CHECKPOINT = ROOT / "data/downloads/pretrained_models/SwinIR/002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth"
DATASET = ROOT / "data/downloads/dataset/Set5"


def quantize_ste_fixed(x, lower, upper, bits):
    """Same forward values as hr.quantize_ste, but the clipping bounds get
    gradients (clip is differentiable in lo/hi, rounding uses STE)."""
    lo, hi = hr.ordered_bounds(lower, upper)
    lo = lo.to(device=x.device, dtype=x.dtype)
    hi = hi.to(device=x.device, dtype=x.dtype)
    n = float(2**bits - 1)
    scale = (hi - lo).clamp_min(1e-8) / n
    clipped = torch.minimum(torch.maximum(x, lo), hi)
    z = (clipped - lo) / scale
    zq = z + (torch.round(z).clamp(0, n) - z).detach()
    return zq * scale + lo


def fast_abr_step_loss(self):
    """hr.HarmoQLinear.abr_step_loss with the torch.cat hoisted out of the
    loop. Same rows, same RNG calls, same loss."""
    if not hasattr(self, "_abr_x"):
        if not self.inputs:
            return torch.tensor(0.0, device=self.weight.device)
        self._abr_x = torch.cat([t.reshape(-1, t.shape[-1]) for t in self.inputs], dim=0)
        self._abr_y = torch.cat([t.reshape(-1, t.shape[-1]) for t in self.outputs], dim=0)
        self.inputs = []
        self.outputs = []
    dev = self.weight.device
    n = self._abr_x.shape[0]
    if n > 2048:
        idx = torch.randperm(n, device=dev)[:2048].cpu()
        x = self._abr_x[idx].to(dev)
        y = self._abr_y[idx].to(dev)
    else:
        x = self._abr_x.to(dev)
        y = self._abr_y.to(dev)
    s = self.scale.to(x.device).clamp(0.1, 10.0)
    x_q = hr.quantize_ste(x / s, self.act_lower, self.act_upper, self.bits) * s
    w_q = hr.quantize_ste(self.weight * s, self.weight_lower, self.weight_upper, self.bits) / s
    pred = F.linear(x_q, w_q, self.bias)
    return F.mse_loss(pred, y)


_orig_init_minmax = hr.HarmoQLinear.init_minmax


def init_minmax_no_hso(self, hso_mode="scalar", clip_init="minmax"):
    """channelwise_scale init with the harmonizing scale forced to 1."""
    if hso_mode != "channelwise_scale" or not self.inputs:
        return _orig_init_minmax(self, hso_mode=hso_mode, clip_init=clip_init)
    x = torch.cat([t.reshape(-1, t.shape[-1]) for t in self.inputs], dim=0)
    with torch.no_grad():
        self.clip_init = clip_init
        dev, dt = self.weight.device, self.weight.dtype
        self.scale.data = torch.ones(self.weight.shape[1], device=dev, dtype=dt)
        xs = x.to(device=dev, dtype=dt)
        ws = self.weight.detach()
        if clip_init == "mse":
            a_lo, a_hi = hr.mse_clipping_bounds(xs, self.bits)
            w_lo, w_hi = hr.mse_clipping_bounds(ws, self.bits)
        else:
            a_lo, a_hi = xs.min().reshape(()), xs.max().reshape(())
            w_lo, w_hi = ws.min().reshape(()), ws.max().reshape(())
        self.act_lower.data = a_lo.to(device=dev, dtype=dt)
        self.act_upper.data = a_hi.to(device=dev, dtype=dt)
        self.weight_lower.data = w_lo.to(device=dev, dtype=dt)
        self.weight_upper.data = w_hi.to(device=dev, dtype=dt)


def free_calibration(layers):
    for layer in layers:
        layer.inputs = []
        layer.outputs = []
        for attr in ("_abr_x", "_abr_y"):
            if hasattr(layer, attr):
                delattr(layer, attr)


def e2e_refine(model, layers, calib_paths, device, args):
    """Distil the quantized network's output onto the FP network's output on
    random LR crops of the calibration images."""
    teacher, t_layers = hr.load_model(CHECKPOINT, args.bits, device)
    for layer in t_layers:
        layer.quant_enabled = False
    for p in teacher.parameters():
        p.requires_grad_(False)

    bound_params = []
    for layer in layers:
        bound_params += [layer.act_lower, layer.act_upper, layer.weight_lower, layer.weight_upper]
    bound_ids = {id(p) for p in bound_params}
    other = [p for p in model.parameters() if id(p) not in bound_ids]
    train_w = args.qat_weight_lr > 0
    for p in other:
        p.requires_grad_(train_w)
    for p in bound_params:
        p.requires_grad_(True)
    groups = [{"params": bound_params, "lr": args.e2e_lr}]
    if train_w:
        groups.append({"params": other, "lr": args.qat_weight_lr})
    opt = torch.optim.Adam(groups)
    total = args.e2e_iters
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 0.5 * (1.0 + math.cos(math.pi * t / total)))

    imgs = [hr.read_rgb(p).to(device) for p in calib_paths]
    gen = random.Random(args.seed + 1234)
    ps = args.e2e_patch
    t0 = time.time()
    for it in range(total):
        crops = []
        for _ in range(args.e2e_batch):
            img = imgs[gen.randrange(len(imgs))]
            _, _, h, w = img.shape
            y0 = gen.randrange(h - ps + 1)
            x0 = gen.randrange(w - ps + 1)
            c = img[:, :, y0 : y0 + ps, x0 : x0 + ps]
            if gen.random() < 0.5:
                c = c.flip(-1)
            if gen.random() < 0.5:
                c = c.flip(-2)
            crops.append(c)
        lq = torch.cat(crops, 0)
        with torch.no_grad():
            target = teacher(lq)
        pred = model(lq)
        loss = F.mse_loss(pred, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        for layer in layers:
            layer.project_bounds()
        if it % 200 == 0 or it == total - 1:
            psnr = 10 * math.log10(1.0 / max(loss.item(), 1e-12))
            print(f"[e2e] it={it} loss={loss.item():.3e} teacher-psnr={psnr:.2f} t={time.time() - t0:.0f}s", flush=True)
    for p in model.parameters():
        p.requires_grad_(False)
    del teacher


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=ROOT / "outputs/harmoq")
    p.add_argument("--mode", choices=["harmoq", "minmax"], default="harmoq")
    p.add_argument("--bits", type=int, default=2)
    p.add_argument("--report-bits", type=str, default=None)
    p.add_argument("--method-name", default="harmoq")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--abr-iters", type=int, default=40)
    p.add_argument("--src-max-relative-norm", type=float, default=0.03)
    p.add_argument("--hso-mode", default="channelwise_scale")
    p.add_argument("--clip-init", default="mse")
    p.add_argument("--calib", choices=["all", "train", "one"], default="all")
    p.add_argument("--no-src", action="store_true")
    p.add_argument("--no-hso", action="store_true")
    p.add_argument("--fix-ste", action="store_true")
    p.add_argument("--fast-abr", action="store_true")
    p.add_argument("--e2e-iters", type=int, default=0)
    p.add_argument("--e2e-lr", type=float, default=2e-3)
    p.add_argument("--qat-weight-lr", type=float, default=0.0)
    p.add_argument("--e2e-patch", type=int, default=48)
    p.add_argument("--e2e-batch", type=int, default=8)
    p.add_argument("--fp-groups", type=str, default="")
    p.add_argument("--variant", default="")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[variant] {vars(args)} device={device}", flush=True)

    if args.fix_ste:
        hr.quantize_ste = quantize_ste_fixed
    if args.fast_abr:
        hr.HarmoQLinear.abr_step_loss = fast_abr_step_loss
    if args.no_src:
        hr.HarmoQLinear.apply_src = lambda self, *a, **k: None
    if args.no_hso:
        hr.HarmoQLinear.init_minmax = init_minmax_no_hso

    lr_paths = sorted((DATASET / "LR_bicubic" / "X2").glob("*.png"))
    if args.calib == "all":
        calib = lr_paths
    elif args.calib == "train":
        calib = [q for q in lr_paths if q.name in TRAIN_IMAGES]
    else:
        calib = [q for q in lr_paths if q.name == "bird.png"]
    print(f"[variant] calibration images: {[q.name for q in calib]}", flush=True)

    t0 = time.time()
    model, layers = hr.load_model(CHECKPOINT, args.bits, device)
    hr.collect_calibration(model, layers, calib, device)
    info = hr.configure_quantization(
        layers, args.mode, args.abr_iters, device, args.src_max_relative_norm, args.hso_mode, args.clip_init
    )
    print(f"[variant] PTQ done in {time.time() - t0:.0f}s", flush=True)
    free_calibration(layers)

    if args.e2e_iters > 0:
        e2e_refine(model, layers, calib, device, args)

    fp_layers = 0
    if args.fp_groups:
        groups = [g.strip() for g in args.fp_groups.split(",") if g.strip()]
        for name, module in model.named_modules():
            if isinstance(module, hr.HarmoQLinear) and any(name.startswith(f"layers.{g}.") for g in groups):
                module.quant_enabled = False
                fp_layers += 1
        print(f"[variant] left {fp_layers} targeted linear layers unquantized", flush=True)

    image_dir = args.output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    for path in lr_paths:
        sr = hr.run_model(model, hr.read_rgb(path), device)
        hr.save_rgb(sr, image_dir / path.name)

    bits_val = args.bits if args.report_bits is None else json.loads(args.report_bits)
    meta = {
        "method": args.method_name,
        "bits": bits_val,
        "scale": 2,
        "dataset": "Set5",
        "algorithm": f"redteam variant: {args.variant}",
        "actual_bits": args.bits,
        "unquantized_targeted_layers": fp_layers,
        "calibration_images": [q.name for q in calib],
        **info,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[variant] wrote {args.output} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
