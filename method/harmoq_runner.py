#!/usr/bin/env python3
"""HarmoQ post-training quantization of SwinIR-light x2 (W2A2 transformer linears).

Implements the paper's three computational steps on the released SwinIR
architecture:
  1. Structural residual calibration (SRC): closed-form ridge weight update
     delta_W = -W E[dx x^T] H^T (H E[x x^T] H^T + lambda I)^-1 with a
     Laplacian-energy structural projection H.
  2. Harmonized scale optimization (HSO): the closed-form balancing scale
     s* = sqrt(range_x (2^bw - 1) / (range_w (2^bx - 1))), applied per input
     channel (x / s, W * s).
  3. Adaptive boundary refinement (ABR): Adam on the clipping bounds of every
     layer, minimising the layer's total quantization error
     E||W_q x_q - W x||^2, with the paper's schedule (lr 1e-2, 300 warm-up
     steps, cosine decay to 1e-4 over 3000 iterations, weight decay 1e-5,
     gradient-norm clipping 1.0, projection keeping alpha < beta).

Calibration follows the paper's setup: LR patches of 64x64 (128x128 HR) drawn
at random from the DIV2K training images, one batch of 32 patches.

The result is exported in the evaluator's artifact format
(``<output>/quantized_model.pt``; see briefing/evaluation.md). The evaluator
rebuilds the network and runs inference itself.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
METHOD_DIR = ROOT / "method"
if str(METHOD_DIR) not in sys.path:
    sys.path.insert(0, str(METHOD_DIR))

from basicsr.archs.swinir_arch import SwinIR  # noqa: E402

ARTIFACT_FORMAT = "w2a2_linear_v1"
DEFAULT_CHECKPOINT = ROOT / "data/downloads/pretrained_models/SwinIR/002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth"
DEFAULT_CALIB_DIR = ROOT / "data/downloads/DIV2K/DIV2K_train_LR_bicubic/X2"


def ordered_bounds(lower: torch.Tensor, upper: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return a numerically valid lower/upper pair for fake quantization."""
    lo = torch.minimum(lower, upper - 1e-6)
    hi = torch.maximum(upper, lower + 1e-6)
    return lo, hi


def quantize_ste(x: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor, bits: int) -> torch.Tensor:
    """Uniform fake quantization on [lower, upper].

    Rounding uses the straight-through estimator; clipping and the step size are
    differentiable in the bounds, so ABR's gradient reaches the clipping
    boundaries (d delta / d alpha, d delta / d beta in the paper).
    """
    lo, hi = ordered_bounds(lower, upper)
    lo = lo.to(device=x.device, dtype=x.dtype)
    hi = hi.to(device=x.device, dtype=x.dtype)
    n = float(2**bits - 1)
    scale = (hi - lo).clamp_min(1e-8) / n
    clipped = torch.minimum(torch.maximum(x, lo), hi)
    z = (clipped - lo) / scale
    zq = z + (torch.round(z).clamp(0, n) - z).detach()
    return zq * scale + lo


def quantize_plain(x: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor, bits: int) -> torch.Tensor:
    lo, hi = ordered_bounds(lower, upper)
    lo = lo.to(device=x.device, dtype=x.dtype)
    hi = hi.to(device=x.device, dtype=x.dtype)
    scale = (hi - lo).clamp_min(1e-8) / float(2**bits - 1)
    clipped = torch.minimum(torch.maximum(x, lo), hi)
    return torch.round((clipped - lo) / scale).clamp(0, 2**bits - 1) * scale + lo


def mse_clipping_bounds(x: torch.Tensor, bits: int, steps: int = 80, max_values: int = 200_000) -> Tuple[torch.Tensor, torch.Tensor]:
    """Scalar DOBI-style clipping search used by the released quantizer code."""
    flat = x.detach().float().reshape(-1).cpu()
    if flat.numel() > max_values:
        idx = torch.linspace(0, flat.numel() - 1, steps=max_values).round().long()
        idx = idx.clamp_(0, flat.numel() - 1)
        flat = flat[idx]
    min_value = flat.min()
    max_value = flat.max()
    if not torch.isfinite(min_value) or not torch.isfinite(max_value) or max_value <= min_value:
        return min_value.reshape(()), (min_value + 1e-5).reshape(())
    shrink = (max_value - min_value) / float(2 * steps)
    best_lb = min_value
    best_ub = max_value
    best_err = torch.tensor(float("inf"))
    for i in range(steps):
        lb = min_value + shrink * i
        ub = max_value - shrink * i
        q = quantize_plain(flat, lb, ub, bits)
        err = torch.norm(flat - q)
        if err < best_err:
            best_err = err
            best_lb = lb
            best_ub = ub
    return best_lb.reshape(()), best_ub.reshape(())


def mse_clipping_bounds_rows(w: torch.Tensor, bits: int, steps: int = 80) -> Tuple[torch.Tensor, torch.Tensor]:
    """The same symmetric-shrink MSE search, run independently for every row
    (output channel) of a weight matrix. Returns [out, 1] bounds."""
    w = w.detach().float()
    mn = w.min(dim=1, keepdim=True).values
    mx = w.max(dim=1, keepdim=True).values
    shrink = (mx - mn) / float(2 * steps)
    best_lo, best_hi = mn.clone(), mx.clone()
    best_err = torch.full_like(mn, float("inf"))
    for i in range(steps):
        lo = mn + shrink * i
        hi = mx - shrink * i
        err = (w - quantize_plain(w, lo, hi, bits)).square().sum(dim=1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_lo = torch.where(better, lo, best_lo)
        best_hi = torch.where(better, hi, best_hi)
    return best_lo, best_hi


def weight_clip_bounds(w: torch.Tensor, bits: int, clip_init: str, granularity: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """Initial weight clipping bounds: per output channel ([out, 1]) or per tensor (scalar)."""
    w = w.detach()
    if granularity == "channel":
        if clip_init == "mse":
            return mse_clipping_bounds_rows(w, bits)
        return w.min(dim=1, keepdim=True).values, w.max(dim=1, keepdim=True).values
    if clip_init == "mse":
        return mse_clipping_bounds(w, bits)
    return w.min().reshape(()), w.max().reshape(())


class HarmoQLinear(nn.Module):
    """Linear layer with paper-style activation/weight fake quantization.

    Activations: one static per-tensor range. Weights: per-output-channel
    ranges (the paper's setting; ``weight_granularity = "tensor"`` gives one
    range per layer).
    """

    weight_granularity = "channel"

    def __init__(self, linear: nn.Linear, bits: int):
        super().__init__()
        self.weight = nn.Parameter(linear.weight.detach().clone())
        self.bias = None if linear.bias is None else nn.Parameter(linear.bias.detach().clone())
        self.register_buffer("weight_orig", linear.weight.detach().clone())
        self.bits = bits
        self.act_lower = nn.Parameter(torch.tensor(-1.0))
        self.act_upper = nn.Parameter(torch.tensor(1.0))
        self.weight_lower = nn.Parameter(torch.tensor(-1.0))
        self.weight_upper = nn.Parameter(torch.tensor(1.0))
        self.register_buffer("scale", torch.tensor(1.0))
        self.quant_enabled = False
        self.collect_enabled = False
        self.inputs: List[torch.Tensor] = []
        self.src_update_norm = 0.0
        self.clip_init = "minmax"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.collect_enabled:
            self.inputs.append(x.detach().cpu())
            return F.linear(x, self.weight, self.bias)
        if not self.quant_enabled:
            return F.linear(x, self.weight, self.bias)
        s = self.scale.to(device=x.device, dtype=x.dtype).clamp(0.1, 10.0)
        x_q = quantize_ste(x / s, self.act_lower, self.act_upper, self.bits) * s
        w_q = quantize_ste(self.weight * s, self.weight_lower, self.weight_upper, self.bits) / s
        return F.linear(x_q, w_q, self.bias)

    def calib_matrix(self) -> torch.Tensor:
        return torch.cat([t.reshape(-1, t.shape[-1]) for t in self.inputs], dim=0)

    def init_minmax(self, hso_mode: str = "scalar", clip_init: str = "minmax") -> None:
        if not self.inputs:
            return
        x = self.calib_matrix()
        with torch.no_grad():
            self.clip_init = clip_init
            device = self.weight.device
            dtype = self.weight.dtype
            if hso_mode == "channelwise_scale":
                # HSO (Eq. 6) per input channel: s_i = sqrt(range(x_i) / range(W_:,i)),
                # equal bit widths so the (2^b - 1) factors cancel.
                x_abs = x.abs().max(dim=0).values.to(device=device, dtype=dtype)
                w_abs = self.weight.detach().abs().max(dim=0).values.clamp_min(1e-8)
                scale = torch.sqrt(x_abs.clamp_min(1e-8) / w_abs).clamp(0.1, 10.0)
                self.scale.data = scale
                x_scaled = x.to(device=device, dtype=dtype) / scale
                w_scaled = self.weight.detach() * scale
                if clip_init == "mse":
                    act_lo, act_hi = mse_clipping_bounds(x_scaled, self.bits)
                    self.act_lower.data = act_lo.to(device=device, dtype=dtype)
                    self.act_upper.data = act_hi.to(device=device, dtype=dtype)
                else:
                    self.act_lower.data = x_scaled.min().reshape(())
                    self.act_upper.data = x_scaled.max().reshape(())
                weight_lo, weight_hi = weight_clip_bounds(w_scaled, self.bits, clip_init, self.weight_granularity)
                self.weight_lower.data = weight_lo.to(device=device, dtype=dtype)
                self.weight_upper.data = weight_hi.to(device=device, dtype=dtype)
            elif hso_mode == "scalar":
                self.act_lower.data = x.min().to(device=device, dtype=dtype).reshape(())
                self.act_upper.data = x.max().to(device=device, dtype=dtype).reshape(())
                self.weight_lower.data = self.weight.detach().min().reshape(())
                self.weight_upper.data = self.weight.detach().max().reshape(())
                self.scale.data = torch.ones((), device=device, dtype=dtype)
            else:
                raise ValueError(f"unknown hso_mode {hso_mode}")

    def refresh_weight_bounds(self) -> None:
        with torch.no_grad():
            s = self.scale.to(device=self.weight.device, dtype=self.weight.dtype).clamp(0.1, 10.0)
            w_scaled = self.weight.detach() * s
            gran = self.weight_granularity if self.weight_lower.numel() > 1 or self.scale.numel() > 1 else "tensor"
            weight_lo, weight_hi = weight_clip_bounds(w_scaled, self.bits, self.clip_init, gran)
            self.weight_lower.data = weight_lo.to(device=self.weight.device, dtype=self.weight.dtype)
            self.weight_upper.data = weight_hi.to(device=self.weight.device, dtype=self.weight.dtype)

    def apply_hso(self) -> None:
        """Scalar-scale HSO rebalancing (Eq. 6) used by the ``scalar`` mode."""
        with torch.no_grad():
            old_scale = self.scale.detach().clone().clamp(0.1, 10.0)
            rx = ((self.act_upper - self.act_lower).abs() * old_scale).clamp_min(1e-8)
            rw = ((self.weight_upper - self.weight_lower).abs() / old_scale).clamp_min(1e-8)
            numerator = rx * (2**self.bits - 1)
            denominator = rw * (2**self.bits - 1)
            new_scale = torch.sqrt(numerator / denominator).clamp(0.1, 10.0)
            self.act_lower.mul_(old_scale / new_scale)
            self.act_upper.mul_(old_scale / new_scale)
            self.weight_lower.mul_(new_scale / old_scale)
            self.weight_upper.mul_(new_scale / old_scale)
            self.scale.copy_(new_scale)

    def laplacian_projection(self, channels: int) -> torch.Tensor:
        energies = []
        for t in self.inputs:
            if t.ndim < 3:
                continue
            # Linear layers in SwinIR receive token tensors (..., C). The
            # Laplacian is applied across token structure and summarized per
            # channel to produce the structural projection H used by SRC.
            x = t.float().reshape(-1, t.shape[-2], t.shape[-1]).transpose(1, 2)
            n_tokens = x.shape[-1]
            side = int(math.sqrt(n_tokens))
            if side * side == n_tokens and side >= 3:
                grid = x.reshape(-1, channels, side, side)
                lap = (
                    -4.0 * grid[:, :, 1:-1, 1:-1]
                    + grid[:, :, :-2, 1:-1]
                    + grid[:, :, 2:, 1:-1]
                    + grid[:, :, 1:-1, :-2]
                    + grid[:, :, 1:-1, 2:]
                )
                energies.append(lap.square().mean(dim=(0, 2, 3)))
            elif n_tokens >= 3:
                lap = x[:, :, :-2] - 2.0 * x[:, :, 1:-1] + x[:, :, 2:]
                energies.append(lap.square().mean(dim=(0, 2)))
        if not energies:
            return torch.eye(channels, dtype=torch.float32)
        diag = torch.stack(energies).mean(dim=0).sqrt()
        diag = diag / diag.mean().clamp_min(1e-6)
        diag = diag.clamp(0.25, 4.0)
        return torch.diag(diag)

    def apply_src(self, lam: float = 1e-2, max_rows: int = 4096, max_relative_norm: float = 0.03) -> None:
        if not self.inputs:
            return
        x = self.calib_matrix().float()
        if x.shape[0] > max_rows:
            idx = torch.linspace(0, x.shape[0] - 1, steps=max_rows).long()
            x = x[idx]
        s = self.scale.detach().cpu().clamp(0.1, 10.0)
        x_q = quantize_plain(x / s, self.act_lower.detach().cpu(), self.act_upper.detach().cpu(), self.bits) * s
        delta_x = x_q - x
        n = float(x.shape[0])
        sigma_xx = (x.T @ x) / n
        sigma_delta_x = (delta_x.T @ x) / n
        h = self.laplacian_projection(sigma_xx.shape[0])
        eye = torch.eye(sigma_xx.shape[0], dtype=torch.float32)
        structural_cov = h @ sigma_xx @ h.T
        residual_cov = sigma_delta_x @ h.T
        correction_right = torch.linalg.solve(structural_cov + lam * eye, residual_cov.T).T
        delta_w = -self.weight.detach().cpu().float() @ correction_right
        w_norm = self.weight.detach().cpu().float().norm() + 1e-12
        rel_norm = delta_w.norm() / w_norm
        if max_relative_norm > 0 and rel_norm > max_relative_norm:
            delta_w = delta_w * (max_relative_norm / rel_norm)
        with torch.no_grad():
            self.weight.add_(delta_w.to(self.weight.device, dtype=self.weight.dtype))
            self.src_update_norm = float(delta_w.norm() / w_norm)
            self.refresh_weight_bounds()

    def abr_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Total quantization error of this layer, E||W_q x_q - W x||^2."""
        s = self.scale.to(x.device).clamp(0.1, 10.0)
        x_q = quantize_ste(x / s, self.act_lower, self.act_upper, self.bits) * s
        w_q = quantize_ste(self.weight * s, self.weight_lower, self.weight_upper, self.bits) / s
        pred = F.linear(x_q, w_q, self.bias)
        return F.mse_loss(pred, y)

    def project_bounds(self) -> None:
        """Proj_Omega: keep alpha < beta for both quantizers."""
        with torch.no_grad():
            act_bad = self.act_upper <= self.act_lower + 1e-5
            act_mid = (self.act_upper + self.act_lower) / 2
            self.act_lower.copy_(torch.where(act_bad, act_mid - 5e-3, self.act_lower))
            self.act_upper.copy_(torch.where(act_bad, act_mid + 5e-3, self.act_upper))
            weight_bad = self.weight_upper <= self.weight_lower + 1e-5
            weight_mid = (self.weight_upper + self.weight_lower) / 2
            self.weight_lower.copy_(torch.where(weight_bad, weight_mid - 5e-3, self.weight_lower))
            self.weight_upper.copy_(torch.where(weight_bad, weight_mid + 5e-3, self.weight_upper))


def replace_quant_modules(module: nn.Module, bits: int) -> List[HarmoQLinear]:
    layers: List[HarmoQLinear] = []
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            q = HarmoQLinear(child, bits)
            setattr(module, name, q)
            layers.append(q)
        else:
            layers.extend(replace_quant_modules(child, bits))
    return layers


def read_rgb(path: Path) -> torch.Tensor:
    arr = np.array(Image.open(path).convert("RGB")).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def save_rgb(tensor: torch.Tensor, path: Path) -> None:
    arr = tensor.squeeze(0).detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    Image.fromarray(np.round(arr * 255.0).astype(np.uint8)).save(path)


def load_model(checkpoint: Path, bits: int, device: torch.device) -> Tuple[nn.Module, List[HarmoQLinear]]:
    model = SwinIR(
        upscale=2,
        img_size=64,
        window_size=8,
        img_range=1.0,
        depths=[6, 6, 6, 6],
        embed_dim=60,
        num_heads=[6, 6, 6, 6],
        mlp_ratio=2,
        upsampler="pixelshuffledirect",
    )
    state = torch.load(checkpoint, map_location="cpu")
    params = state.get("params", state.get("params_ema", state))
    model.load_state_dict(params, strict=True)
    layers = replace_quant_modules(model, bits)
    model.to(device).eval()
    return model, layers


def pad_to_window(x: torch.Tensor, window: int = 8) -> Tuple[torch.Tensor, Tuple[int, int]]:
    _, _, h, w = x.shape
    pad_h = (window - h % window) % window
    pad_w = (window - w % window) % window
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
    return x, (pad_h, pad_w)


def run_model(model: nn.Module, lq: torch.Tensor, device: torch.device) -> torch.Tensor:
    lq = lq.to(device)
    padded, (pad_h, pad_w) = pad_to_window(lq, 8)
    with torch.no_grad():
        out = model(padded).clamp(0, 1)
    if pad_h or pad_w:
        out = out[:, :, : lq.shape[-2] * 2, : lq.shape[-1] * 2]
    return out


def sample_calibration_patches(calib_dir: Path, n: int, size: int, seed: int) -> Tuple[torch.Tensor, List[str]]:
    """Random LR patches (one per image) from the DIV2K training images."""
    paths = sorted(calib_dir.glob("*.png"))
    if len(paths) < n:
        raise FileNotFoundError(f"need {n} calibration images in {calib_dir}, found {len(paths)}")
    rng = random.Random(seed)
    chosen = rng.sample(paths, n)
    patches = []
    for p in chosen:
        img = read_rgb(p)
        _, _, h, w = img.shape
        top = rng.randrange(h - size + 1)
        left = rng.randrange(w - size + 1)
        patches.append(img[:, :, top : top + size, left : left + size])
    return torch.cat(patches, dim=0), [p.name for p in chosen]


def collect_calibration(model: nn.Module, layers: List[HarmoQLinear], patches: torch.Tensor, device: torch.device, chunk: int = 8) -> None:
    for layer in layers:
        layer.collect_enabled = True
        layer.quant_enabled = False
    for i in range(0, patches.shape[0], chunk):
        _ = run_model(model, patches[i : i + chunk], device)
    for layer in layers:
        layer.collect_enabled = False


def abr_schedule(step: int, iters: int, lr: float, min_lr: float, warmup: int) -> float:
    if step < warmup:
        return lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, iters - warmup)
    return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _group_bounds(lo: torch.Tensor, hi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    lo, hi = ordered_bounds(lo, hi)
    return lo.unsqueeze(-1), hi.unsqueeze(-1)


def _group_loss(p: torch.Tensor, ow: int, xs: torch.Tensor, ws: torch.Tensor, s: torch.Tensor, neg_y: torch.Tensor, bits: int) -> torch.Tensor:
    """Per-layer ABR loss for a stack of same-shaped layers.

    p: [G, 2 + 2*ow] bounds (act_lower, act_upper, weight_lower[ow],
    weight_upper[ow]; ow = out channels, or 1 for per-tensor weights);
    xs = x / s: [G, N, in]; ws = W * s: [G, out, in]; s: [G, 1, in];
    neg_y = -(x W_orig^T): [G, N, out] (the bias cancels in the error).
    Returns [G] mean squared errors, i.e. layer l's E||W_q x_q - W x||^2,
    depending only on p[l].
    """
    a_lo, a_hi = _group_bounds(p[:, 0:1], p[:, 1:2])
    w_lo, w_hi = _group_bounds(p[:, 2 : 2 + ow], p[:, 2 + ow :])
    x_q = quantize_ste(xs, a_lo, a_hi, bits) * s
    w_q = quantize_ste(ws, w_lo, w_hi, bits) / s
    err = torch.baddbmm(neg_y, x_q, w_q.transpose(1, 2))
    return err.square().mean(dim=(1, 2))


def _project_group(p: torch.Tensor, ow: int) -> None:
    """Proj_Omega on a bound stack: keep alpha < beta for both quantizers."""
    with torch.no_grad():
        for lo_sl, hi_sl in ((slice(0, 1), slice(1, 2)), (slice(2, 2 + ow), slice(2 + ow, 2 + 2 * ow))):
            lo, hi = p[:, lo_sl], p[:, hi_sl]
            bad = hi <= lo + 1e-5
            mid = (hi + lo) / 2
            p[:, lo_sl] = torch.where(bad, mid - 5e-3, lo)
            p[:, hi_sl] = torch.where(bad, mid + 5e-3, hi)


def _refine_chunk(chunk: List[HarmoQLinear], args, device: torch.device, gen: torch.Generator):
    """ABR of a stack of same-shaped layers. Returns (first losses, final losses, bounds [G, 2 + 2*ow])."""
    out_f, in_f = chunk[0].weight.shape
    with torch.no_grad():
        x = torch.stack([l.calib_matrix().float() for l in chunk]).to(device)
        s = torch.stack([l.scale.detach().float().clamp(0.1, 10.0).reshape(-1).expand(in_f) for l in chunk]).to(device).unsqueeze(1)
        w_orig = torch.stack([l.weight_orig.detach().float() for l in chunk]).to(device)
        neg_y = torch.bmm(x, w_orig.transpose(1, 2)).neg_()
        del w_orig
        xs = x.div_(s)
        ws = torch.stack([l.weight.detach().float() for l in chunk]).to(device) * s
    ow = chunk[0].weight_lower.numel()
    p = torch.stack(
        [
            torch.cat([l.act_lower.detach().reshape(1), l.act_upper.detach().reshape(1), l.weight_lower.detach().reshape(ow), l.weight_upper.detach().reshape(ow)]).float()
            for l in chunk
        ]
    ).to(device).clone().requires_grad_(True)
    opt = torch.optim.Adam([p], lr=args.abr_lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=args.abr_weight_decay)
    n = xs.shape[1]
    first: List[float] = []
    for step in range(args.abr_iters):
        for g in opt.param_groups:
            g["lr"] = abr_schedule(step, args.abr_iters, args.abr_lr, args.abr_min_lr, args.abr_warmup)
        if args.abr_rows > 0 and args.abr_rows < n:
            idx = torch.randint(0, n, (args.abr_rows,), generator=gen).to(device)
            loss = _group_loss(p, ow, xs[:, idx], ws, s, neg_y[:, idx], args.bits)
        else:
            loss = _group_loss(p, ow, xs, ws, s, neg_y, args.bits)
        if step == 0:
            first = loss.detach().cpu().tolist()
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        with torch.no_grad():
            # clip_grad_norm_(all of this layer's bounds, 1.0), per layer
            norm = p.grad.norm(dim=1, keepdim=True)
            p.grad.mul_((1.0 / (norm + 1e-6)).clamp(max=1.0))
        opt.step()
        _project_group(p, ow)
    with torch.no_grad():
        final = _group_loss(p, ow, xs, ws, s, neg_y, args.bits).cpu().tolist()
    return first, final, p.detach().cpu()


def _chunk_size(layer: HarmoQLinear, n_rows: int, cap: int, device: torch.device) -> int:
    """Same-shaped layers per ABR stack: at most ``cap``, fewer if GPU memory is short."""
    if device.type != "cuda":
        return cap
    out_f, in_f = layer.weight.shape
    per_layer = 4 * n_rows * (6 * in_f + 4 * out_f)
    free, _ = torch.cuda.mem_get_info(device)
    return max(1, min(cap, int(0.6 * free) // per_layer))


def run_abr(layers: List[HarmoQLinear], args, device: torch.device) -> Dict[str, float]:
    """Adaptive boundary refinement of every layer's clipping bounds.

    Each layer minimises its own total quantization error with its own Adam
    state, gradient-norm clipping and projection (the paper's schedule). The
    layer losses are independent (each depends only on that layer's four
    bounds), so layers of the same shape are stacked and stepped together:
    Adam and weight decay are elementwise and the gradient clipping is computed
    per layer, which makes this mathematically identical to refining them one
    by one. The stack size trades memory for speed; it changes only the
    floating-point summation order (which Adam can amplify slightly for
    per-channel bounds whose gradient is near zero).
    """
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    groups: Dict[tuple, List[int]] = {}
    for li, layer in enumerate(layers):
        if not layer.inputs:
            continue
        key = (tuple(layer.weight.shape), tuple(layer.scale.shape), tuple(layer.weight_lower.shape))
        groups.setdefault(key, []).append(li)
    first: Dict[int, float] = {}
    last: Dict[int, float] = {}
    done = 0
    for key, idxs in groups.items():
        pending = list(idxs)
        n_rows = layers[pending[0]].calib_matrix().shape[0]
        size = _chunk_size(layers[pending[0]], n_rows, max(1, int(args.abr_group)), device)
        while pending:
            take = pending[:size]
            chunk = [layers[i] for i in take]
            try:
                f, fin, pc = _refine_chunk(chunk, args, device, gen)
            except torch.OutOfMemoryError:
                if size == 1:
                    raise
                size = max(1, size // 2)
                torch.cuda.empty_cache()
                print(f"[abr] out of GPU memory, stacking {size} layers", flush=True)
                continue
            finally:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            for j, (l_i, layer) in enumerate(zip(take, chunk)):
                first[l_i], last[l_i] = f[j], fin[j]
                dev, dt = layer.act_lower.device, layer.act_lower.dtype
                layer.act_lower.data = pc[j, 0].to(device=dev, dtype=dt).reshape(())
                layer.act_upper.data = pc[j, 1].to(device=dev, dtype=dt).reshape(())
                ow = layer.weight_lower.numel()
                layer.weight_lower.data = pc[j, 2 : 2 + ow].to(device=dev, dtype=dt).reshape(layer.weight_lower.shape)
                layer.weight_upper.data = pc[j, 2 + ow :].to(device=dev, dtype=dt).reshape(layer.weight_upper.shape)
            pending = pending[len(take):]
            done += len(take)
            print(f"[abr] {done}/{len(layers)} layers refined (stack {len(take)})", flush=True)
    ratio = [last[i] / max(first[i], 1e-20) for i in first]
    return {"abr_mean_loss_ratio": float(np.mean(ratio)) if ratio else 1.0}


def configure_quantization(layers: List[HarmoQLinear], args, device: torch.device) -> Dict[str, float]:
    HarmoQLinear.weight_granularity = args.weight_granularity
    hso_mode = args.hso_mode if args.mode == "harmoq" else "scalar"
    clip_init = args.clip_init if args.mode == "harmoq" else "minmax"
    for layer in layers:
        layer.init_minmax(hso_mode=hso_mode, clip_init=clip_init)
        if args.mode == "harmoq":
            if args.src:
                layer.apply_src(lam=1e-2, max_relative_norm=args.src_max_relative_norm)
            if hso_mode == "scalar":
                layer.apply_hso()
        layer.quant_enabled = True
    info: Dict[str, float] = {}
    if args.mode == "harmoq" and args.abr_iters > 0:
        info.update(run_abr(layers, args, device))
    src_norms = [layer.src_update_norm for layer in layers if layer.src_update_norm > 0]
    info.update(
        {
            "quantized_linear_layers": float(len(layers)),
            "mean_src_relative_update_norm": float(np.mean(src_norms)) if src_norms else 0.0,
            "mean_hso_scale": float(np.mean([float(l.scale.detach().float().mean()) for l in layers])),
        }
    )
    return info


@torch.no_grad()
def export_artifact(model: nn.Module, path: Path, bits: int) -> Dict[str, float]:
    """Write the evaluator's W2A2 artifact.

    Codes are those of the quantized (SRC-corrected) weight W * s on the learned
    grid, projected onto {floor, ceil} of the pretrained weight on that grid
    (the evaluator's post-training constraint).
    """
    n = 2**bits - 1
    layers = {}
    projected = 0
    total = 0
    for name, m in model.named_modules():
        if not isinstance(m, HarmoQLinear):
            continue
        out_f, in_f = m.weight.shape
        s = m.scale.detach().float().cpu().clamp(0.1, 10.0).reshape(-1)
        if s.numel() == 1:
            s = s.expand(in_f)
        s = s.clone().contiguous()
        a_lo, a_hi = ordered_bounds(m.act_lower.detach().float().cpu(), m.act_upper.detach().float().cpu())
        w_lo, w_hi = ordered_bounds(m.weight_lower.detach().float().cpu(), m.weight_upper.detach().float().cpu())
        if a_lo.numel() != 1 or w_lo.numel() not in (1, out_f):
            raise ValueError("the artifact supports per-tensor activation and per-tensor/per-channel weight bounds only")
        if w_lo.numel() > 1:
            w_lo, w_hi = w_lo.reshape(out_f, 1), w_hi.reshape(out_f, 1)
        w_step = (w_hi - w_lo).clamp_min(1e-8) / n
        ws = m.weight.detach().float().cpu() * s[None, :]
        codes = torch.round((torch.minimum(torch.maximum(ws, w_lo), w_hi) - w_lo) / w_step).clamp(0, n)
        r = (m.weight_orig.detach().double().cpu() * s.double()[None, :] - w_lo.double()) / w_step.double()
        lo_ok = torch.floor(r).clamp(0, n)
        hi_ok = torch.ceil(r).clamp(0, n)
        proj = torch.minimum(torch.maximum(codes.double(), lo_ok), hi_ok)
        projected += int((proj != codes.double()).sum())
        total += proj.numel()
        layers[name] = {
            "act_smooth": s,
            "act_lo": a_lo.reshape(()).clone(),
            "act_hi": a_hi.reshape(()).clone(),
            "weight_codes": proj.to(torch.uint8),
            "weight_lo": w_lo.reshape(-1).expand(out_f).clone().contiguous(),
            "weight_step": w_step.reshape(-1).expand(out_f).clone().contiguous(),
            "bias": (m.bias.detach().float().cpu().clone() if m.bias is not None else torch.zeros(out_f)),
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": ARTIFACT_FORMAT, "layers": layers}, path)
    return {"exported_layers": float(len(layers)), "projected_code_fraction": projected / max(1, total)}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["minmax", "harmoq"], default="harmoq")
    parser.add_argument("--bits", type=int, default=2)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--calib-dir", type=Path, default=DEFAULT_CALIB_DIR)
    parser.add_argument("--calib-patches", type=int, default=32)
    parser.add_argument("--calib-patch-size", type=int, default=64, help="LR patch side (64 LR = 128 HR, as in the paper)")
    parser.add_argument("--calib-seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/harmoq")
    parser.add_argument("--abr-iters", type=int, default=3000)
    parser.add_argument("--abr-lr", type=float, default=1e-2)
    parser.add_argument("--abr-min-lr", type=float, default=1e-4)
    parser.add_argument("--abr-warmup", type=int, default=300)
    parser.add_argument("--abr-weight-decay", type=float, default=1e-5)
    parser.add_argument("--abr-rows", type=int, default=0, help="rows per ABR step; 0 = the whole calibration batch")
    parser.add_argument("--abr-group", type=int, default=8, help="same-shaped layers refined side by side (memory/speed only; results are per layer)")
    parser.add_argument("--src", type=int, default=1, help="1 = apply structural residual calibration")
    parser.add_argument("--src-max-relative-norm", type=float, default=0.03)
    parser.add_argument("--hso-mode", choices=["scalar", "channelwise_scale"], default="channelwise_scale")
    parser.add_argument("--clip-init", choices=["minmax", "mse"], default="mse")
    parser.add_argument("--weight-granularity", choices=["channel", "tensor"], default="channel", help="weight clipping ranges per output channel (paper) or per tensor")
    parser.add_argument("--sanity-images", type=int, default=2, help="also save the runner's own SR of N DIV2K LR crops (round-trip check)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-state", type=Path, default=None, help="optionally also save the quantized model state (for follow-up experiments)")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()

    patches, names = sample_calibration_patches(args.calib_dir, args.calib_patches, args.calib_patch_size, args.calib_seed)
    model, layers = load_model(args.checkpoint, args.bits, device)
    collect_calibration(model, layers, patches, device)
    info = configure_quantization(layers, args, device)
    for layer in layers:
        layer.inputs = []
    if args.save_state is not None:
        args.save_state.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "info": dict(info)}, args.save_state)
    info.update(export_artifact(model, args.output / "quantized_model.pt", args.bits))

    if args.sanity_images > 0:
        # The runner's own fake-quant SR of a few DIV2K LR crops, for checking
        # that the exported artifact reproduces this network in the evaluator.
        sdir = args.output / "sanity"
        sdir.mkdir(parents=True, exist_ok=True)
        for path in sorted(args.calib_dir.glob("*.png"))[: args.sanity_images]:
            lr = read_rgb(path)
            _, _, h, w = lr.shape
            top, left = (h - 96) // 2, (w - 96) // 2
            lr = lr[:, :, top : top + 96, left : left + 96]
            save_rgb(lr, sdir / f"{path.stem}_lr.png")
            save_rgb(run_model(model, lr, device), sdir / f"{path.stem}_sr.png")

    meta = {
        "method": args.mode,
        "bits": args.bits,
        "algorithm": "HarmoQ SRC+HSO+ABR" if args.mode == "harmoq" else "MinMax",
        "calibration": {"source": str(args.calib_dir.relative_to(ROOT)) if args.calib_dir.is_relative_to(ROOT) else str(args.calib_dir), "patches": names, "patch_size": args.calib_patch_size, "seed": args.calib_seed},
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "runtime_seconds": round(time.time() - t0, 1),
        **info,
    }
    (args.output / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if k not in ("calibration", "args")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
