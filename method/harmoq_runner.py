#!/usr/bin/env python3
"""Run a compact HarmoQ PTQ reproduction on SwinIR-light x2.

This file implements the paper's three computational steps on top of the
released SwinIR architecture:
  1. Structural residual calibration (closed-form ridge update).
  2. Harmonized scale optimization from clipping ranges.
  3. Adaptive boundary refinement of clipping parameters with STE.

The runner writes super-resolved images and metadata under the requested
output directory. Metrics are computed by eval/evaluate_sr.py.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple, Union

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


def ordered_bounds(lower: torch.Tensor, upper: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return a numerically valid lower/upper pair for fake quantization."""
    lo = torch.minimum(lower, upper - 1e-6)
    hi = torch.maximum(upper, lower + 1e-6)
    return lo, hi


def quantize_ste(x: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor, bits: int) -> torch.Tensor:
    lo, hi = ordered_bounds(lower, upper)
    lo = lo.to(device=x.device, dtype=x.dtype)
    hi = hi.to(device=x.device, dtype=x.dtype)
    scale = (hi - lo).clamp_min(1e-8) / float(2**bits - 1)
    clipped = torch.minimum(torch.maximum(x, lo.detach()), hi.detach())
    rounded = torch.round((clipped - lo) / scale).clamp(0, 2**bits - 1)
    quant = rounded * scale + lo
    return x + (quant - x).detach()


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


class HarmoQLinear(nn.Module):
    """Linear layer with paper-style activation/weight fake quantization."""

    def __init__(self, linear: nn.Linear, bits: int):
        super().__init__()
        self.weight = nn.Parameter(linear.weight.detach().clone())
        self.bias = None if linear.bias is None else nn.Parameter(linear.bias.detach().clone())
        self.bits = bits
        self.act_lower = nn.Parameter(torch.tensor(-1.0))
        self.act_upper = nn.Parameter(torch.tensor(1.0))
        self.weight_lower = nn.Parameter(torch.tensor(-1.0))
        self.weight_upper = nn.Parameter(torch.tensor(1.0))
        self.register_buffer("scale", torch.tensor(1.0))
        self.quant_enabled = False
        self.collect_enabled = False
        self.inputs: List[torch.Tensor] = []
        self.outputs: List[torch.Tensor] = []
        self.src_update_norm = 0.0
        self.clip_init = "minmax"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.collect_enabled:
            y = F.linear(x, self.weight, self.bias)
            self.inputs.append(x.detach().cpu())
            self.outputs.append(y.detach().cpu())
            return y
        if not self.quant_enabled:
            return F.linear(x, self.weight, self.bias)
        s = self.scale.to(device=x.device, dtype=x.dtype).clamp(0.1, 10.0)
        x_scaled = x / s
        w_scaled = self.weight * s
        x_q = quantize_ste(x_scaled, self.act_lower, self.act_upper, self.bits) * s
        w_q = quantize_ste(w_scaled, self.weight_lower, self.weight_upper, self.bits) / s
        return F.linear(x_q, w_q, self.bias)

    def init_minmax(self, hso_mode: str = "scalar", clip_init: str = "minmax") -> None:
        if not self.inputs:
            return
        x = torch.cat([t.reshape(-1, t.shape[-1]) for t in self.inputs], dim=0)
        with torch.no_grad():
            self.clip_init = clip_init
            if hso_mode == "channelwise_bounds":
                device = self.weight.device
                dtype = self.weight.dtype
                self.act_lower.data = x.min(dim=0).values.to(device=device, dtype=dtype)
                self.act_upper.data = x.max(dim=0).values.to(device=device, dtype=dtype)
                self.weight_lower.data = self.weight.detach().min(dim=0).values.clone()
                self.weight_upper.data = self.weight.detach().max(dim=0).values.clone()
                self.scale.data = torch.ones_like(self.act_lower.data)
            elif hso_mode == "channelwise_scale":
                device = self.weight.device
                dtype = self.weight.dtype
                x_abs = x.abs().max(dim=0).values.to(device=device, dtype=dtype)
                w_abs = self.weight.detach().abs().max(dim=0).values.clamp_min(1e-8)
                scale = torch.sqrt(x_abs.clamp_min(1e-8) / w_abs).clamp(0.1, 10.0)
                self.scale.data = scale
                x_scaled = x.to(device=device, dtype=dtype) / scale
                w_scaled = self.weight.detach() * scale
                if clip_init == "mse":
                    act_lo, act_hi = mse_clipping_bounds(x_scaled, self.bits)
                    weight_lo, weight_hi = mse_clipping_bounds(w_scaled, self.bits)
                    self.act_lower.data = act_lo.to(device=device, dtype=dtype)
                    self.act_upper.data = act_hi.to(device=device, dtype=dtype)
                    self.weight_lower.data = weight_lo.to(device=device, dtype=dtype)
                    self.weight_upper.data = weight_hi.to(device=device, dtype=dtype)
                else:
                    self.act_lower.data = x_scaled.min().reshape(())
                    self.act_upper.data = x_scaled.max().reshape(())
                    self.weight_lower.data = w_scaled.min().reshape(())
                    self.weight_upper.data = w_scaled.max().reshape(())
            else:
                self.act_lower.data = x.min().to(device=self.weight.device, dtype=self.weight.dtype).reshape(())
                self.act_upper.data = x.max().to(device=self.weight.device, dtype=self.weight.dtype).reshape(())
                self.weight_lower.data = self.weight.detach().min().reshape(())
                self.weight_upper.data = self.weight.detach().max().reshape(())
                self.scale.data = torch.ones((), device=self.weight.device, dtype=self.weight.dtype)

    def refresh_weight_bounds(self) -> None:
        with torch.no_grad():
            if self.weight_lower.ndim == 1 and self.weight_lower.numel() == self.weight.shape[1]:
                self.weight_lower.data = self.weight.detach().min(dim=0).values.clone()
                self.weight_upper.data = self.weight.detach().max(dim=0).values.clone()
            else:
                s = self.scale.to(device=self.weight.device, dtype=self.weight.dtype).clamp(0.1, 10.0)
                w_scaled = self.weight.detach() * s
                if self.clip_init == "mse":
                    weight_lo, weight_hi = mse_clipping_bounds(w_scaled, self.bits)
                    self.weight_lower.data = weight_lo.to(device=self.weight.device, dtype=self.weight.dtype)
                    self.weight_upper.data = weight_hi.to(device=self.weight.device, dtype=self.weight.dtype)
                else:
                    self.weight_lower.data = w_scaled.min().reshape(())
                    self.weight_upper.data = w_scaled.max().reshape(())

    def apply_hso(self) -> None:
        with torch.no_grad():
            old_scale = self.scale.detach().clone().clamp(0.1, 10.0)
            rx = ((self.act_upper - self.act_lower).abs() * old_scale).clamp_min(1e-8)
            rw = ((self.weight_upper - self.weight_lower).abs() / old_scale).clamp_min(1e-8)
            # Equation (6). For equal bit-widths the integer factors cancel, but
            # they are kept here to match the paper's computation.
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
        x = torch.cat([t.reshape(-1, t.shape[-1]) for t in self.inputs], dim=0).float()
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

    def abr_step_loss(self) -> torch.Tensor:
        if not self.inputs:
            return torch.tensor(0.0, device=self.weight.device)
        x = torch.cat([t.reshape(-1, t.shape[-1]) for t in self.inputs], dim=0).to(self.weight.device)
        y = torch.cat([t.reshape(-1, t.shape[-1]) for t in self.outputs], dim=0).to(self.weight.device)
        if x.shape[0] > 2048:
            idx = torch.randperm(x.shape[0], device=x.device)[:2048]
            x, y = x[idx], y[idx]
        s = self.scale.to(x.device).clamp(0.1, 10.0)
        x_q = quantize_ste(x / s, self.act_lower, self.act_upper, self.bits) * s
        w_q = quantize_ste(self.weight * s, self.weight_lower, self.weight_upper, self.bits) / s
        pred = F.linear(x_q, w_q, self.bias)
        return F.mse_loss(pred, y)

    def project_bounds(self) -> None:
        with torch.no_grad():
            act_bad = self.act_upper <= self.act_lower + 1e-5
            act_mid = (self.act_upper + self.act_lower) / 2
            self.act_lower.copy_(torch.where(act_bad, act_mid - 5e-3, self.act_lower))
            self.act_upper.copy_(torch.where(act_bad, act_mid + 5e-3, self.act_upper))
            weight_bad = self.weight_upper <= self.weight_lower + 1e-5
            weight_mid = (self.weight_upper + self.weight_lower) / 2
            self.weight_lower.copy_(torch.where(weight_bad, weight_mid - 5e-3, self.weight_lower))
            self.weight_upper.copy_(torch.where(weight_bad, weight_mid + 5e-3, self.weight_upper))


class HarmoQConv2d(nn.Module):
    """Conv2d layer with the same HarmoQ calibration steps."""

    def __init__(self, conv: nn.Conv2d, bits: int):
        super().__init__()
        if conv.groups != 1:
            raise ValueError("HarmoQConv2d currently supports non-grouped convolutions only")
        self.weight = nn.Parameter(conv.weight.detach().clone())
        self.bias = None if conv.bias is None else nn.Parameter(conv.bias.detach().clone())
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups
        self.bits = bits
        self.act_lower = nn.Parameter(torch.tensor(-1.0))
        self.act_upper = nn.Parameter(torch.tensor(1.0))
        self.weight_lower = nn.Parameter(torch.tensor(-1.0))
        self.weight_upper = nn.Parameter(torch.tensor(1.0))
        self.register_buffer("scale", torch.tensor(1.0))
        self.quant_enabled = False
        self.collect_enabled = False
        self.inputs: List[torch.Tensor] = []
        self.outputs: List[torch.Tensor] = []
        self.src_update_norm = 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.collect_enabled:
            y = F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
            self.inputs.append(x.detach().cpu())
            self.outputs.append(y.detach().cpu())
            return y
        if not self.quant_enabled:
            return F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
        s = self.scale.to(device=x.device, dtype=x.dtype).clamp(0.1, 10.0)
        x_q = quantize_ste(x / s, self.act_lower, self.act_upper, self.bits) * s
        w_q = quantize_ste(self.weight * s, self.weight_lower, self.weight_upper, self.bits) / s
        return F.conv2d(x_q, w_q, self.bias, self.stride, self.padding, self.dilation, self.groups)

    def init_minmax(self) -> None:
        if not self.inputs:
            return
        x = torch.cat([t.reshape(-1) for t in self.inputs], dim=0)
        with torch.no_grad():
            self.act_lower.copy_(x.min())
            self.act_upper.copy_(x.max())
            self.weight_lower.copy_(self.weight.min())
            self.weight_upper.copy_(self.weight.max())

    def apply_hso(self) -> None:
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

    def _cols(self, x: torch.Tensor) -> torch.Tensor:
        return F.unfold(
            x,
            kernel_size=self.weight.shape[-2:],
            dilation=self.dilation,
            padding=self.padding,
            stride=self.stride,
        ).transpose(1, 2).reshape(-1, self.weight.shape[1] * self.weight.shape[2] * self.weight.shape[3])

    def laplacian_projection(self, dim: int) -> torch.Tensor:
        energies = []
        for t in self.inputs:
            x = t.float()
            if x.shape[-2] >= 3 and x.shape[-1] >= 3:
                lap = (
                    -4.0 * x[:, :, 1:-1, 1:-1]
                    + x[:, :, :-2, 1:-1]
                    + x[:, :, 2:, 1:-1]
                    + x[:, :, 1:-1, :-2]
                    + x[:, :, 1:-1, 2:]
                )
                energies.append(lap.square().mean(dim=(0, 2, 3)))
        if not energies:
            return torch.eye(dim, dtype=torch.float32)
        channel_diag = torch.stack(energies).mean(dim=0).sqrt()
        channel_diag = channel_diag / channel_diag.mean().clamp_min(1e-6)
        channel_diag = channel_diag.clamp(0.25, 4.0)
        kernel_repeats = self.weight.shape[2] * self.weight.shape[3]
        diag = channel_diag.repeat_interleave(kernel_repeats)
        return torch.diag(diag)

    def apply_src(self, lam: float = 1e-2, max_rows: int = 4096, max_relative_norm: float = 0.03) -> None:
        if not self.inputs:
            return
        x = torch.cat([self._cols(t.float()) for t in self.inputs], dim=0)
        q_inputs = [
            quantize_plain(t.float() / self.scale.detach().cpu().clamp(0.1, 10.0), self.act_lower.detach().cpu(), self.act_upper.detach().cpu(), self.bits)
            * self.scale.detach().cpu().clamp(0.1, 10.0)
            for t in self.inputs
        ]
        x_q = torch.cat([self._cols(t.float()) for t in q_inputs], dim=0)
        if x.shape[0] > max_rows:
            idx = torch.linspace(0, x.shape[0] - 1, steps=max_rows).long()
            x = x[idx]
            x_q = x_q[idx]
        delta_x = x_q - x
        n = float(x.shape[0])
        sigma_xx = (x.T @ x) / n
        sigma_delta_x = (delta_x.T @ x) / n
        h = self.laplacian_projection(sigma_xx.shape[0])
        eye = torch.eye(sigma_xx.shape[0], dtype=torch.float32)
        structural_cov = h @ sigma_xx @ h.T
        residual_cov = sigma_delta_x @ h.T
        correction_right = torch.linalg.solve(structural_cov + lam * eye, residual_cov.T).T
        w_flat = self.weight.detach().cpu().float().reshape(self.weight.shape[0], -1)
        delta_w = -w_flat @ correction_right
        rel_norm = delta_w.norm() / (w_flat.norm() + 1e-12)
        if max_relative_norm > 0 and rel_norm > max_relative_norm:
            delta_w = delta_w * (max_relative_norm / rel_norm)
        with torch.no_grad():
            self.weight.add_(delta_w.reshape_as(self.weight).to(self.weight.device, dtype=self.weight.dtype))
            self.src_update_norm = float(delta_w.norm() / (w_flat.norm() + 1e-12))
            self.weight_lower.copy_(self.weight.detach().min())
            self.weight_upper.copy_(self.weight.detach().max())

    def abr_step_loss(self) -> torch.Tensor:
        if not self.inputs:
            return torch.tensor(0.0, device=self.weight.device)
        idx = random.randrange(len(self.inputs))
        x = self.inputs[idx].to(self.weight.device)
        y = self.outputs[idx].to(self.weight.device)
        s = self.scale.to(x.device).clamp(0.1, 10.0)
        x_q = quantize_ste(x / s, self.act_lower, self.act_upper, self.bits) * s
        w_q = quantize_ste(self.weight * s, self.weight_lower, self.weight_upper, self.bits) / s
        pred = F.conv2d(x_q, w_q, self.bias, self.stride, self.padding, self.dilation, self.groups)
        return F.mse_loss(pred, y)

    def project_bounds(self) -> None:
        with torch.no_grad():
            if self.act_upper <= self.act_lower + 1e-5:
                mid = (self.act_upper + self.act_lower) / 2
                self.act_lower.copy_(mid - 5e-3)
                self.act_upper.copy_(mid + 5e-3)
            if self.weight_upper <= self.weight_lower + 1e-5:
                mid = (self.weight_upper + self.weight_lower) / 2
                self.weight_lower.copy_(mid - 5e-3)
                self.weight_upper.copy_(mid + 5e-3)


HarmoQLayer = Union[HarmoQLinear, HarmoQConv2d]


def replace_quant_modules(module: nn.Module, bits: int, quantize_conv: bool = False) -> List[HarmoQLayer]:
    layers: List[HarmoQLayer] = []
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            q = HarmoQLinear(child, bits)
            setattr(module, name, q)
            layers.append(q)
        elif quantize_conv and isinstance(child, nn.Conv2d):
            q = HarmoQConv2d(child, bits)
            setattr(module, name, q)
            layers.append(q)
        else:
            layers.extend(replace_quant_modules(child, bits, quantize_conv=quantize_conv))
    return layers


def read_rgb(path: Path) -> torch.Tensor:
    arr = np.array(Image.open(path).convert("RGB")).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def save_rgb(tensor: torch.Tensor, path: Path) -> None:
    arr = tensor.squeeze(0).detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    Image.fromarray(np.round(arr * 255.0).astype(np.uint8)).save(path)


def load_model(checkpoint: Path, bits: int, device: torch.device, quantize_conv: bool = False) -> Tuple[nn.Module, List[HarmoQLayer]]:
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
    layers = replace_quant_modules(model, bits, quantize_conv=quantize_conv)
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


def collect_calibration(model: nn.Module, layers: Iterable[HarmoQLayer], lr_paths: List[Path], device: torch.device) -> None:
    for layer in layers:
        layer.collect_enabled = True
        layer.quant_enabled = False
    for path in lr_paths:
        _ = run_model(model, read_rgb(path), device)
    for layer in layers:
        layer.collect_enabled = False


def configure_quantization(
    layers: List[HarmoQLayer],
    mode: str,
    abr_iters: int,
    device: torch.device,
    src_max_relative_norm: float,
    hso_mode: str,
    clip_init: str,
) -> Dict[str, float]:
    for layer in layers:
        if isinstance(layer, HarmoQLinear):
            layer.init_minmax(hso_mode=hso_mode if mode == "harmoq" else "scalar", clip_init=clip_init)
        else:
            layer.init_minmax()
        if mode == "harmoq":
            layer.apply_src(lam=1e-2, max_relative_norm=src_max_relative_norm)
            if hso_mode != "channelwise_scale":
                layer.apply_hso()
        layer.quant_enabled = True

    if mode == "harmoq" and abr_iters > 0:
        params = []
        for layer in layers:
            params.extend([layer.act_lower, layer.act_upper, layer.weight_lower, layer.weight_upper])
        opt = torch.optim.Adam(params, lr=1e-2)
        for step in range(abr_iters):
            opt.zero_grad(set_to_none=True)
            sample = random.sample(layers, k=min(12, len(layers)))
            loss = sum(layer.abr_step_loss() for layer in sample) / max(1, len(sample))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            for layer in layers:
                layer.project_bounds()
                if hso_mode != "channelwise_scale" and (step + 1) % 5 == 0:
                    layer.apply_hso()

    src_norms = [layer.src_update_norm for layer in layers if layer.src_update_norm > 0]
    scales = [float(layer.scale.detach().cpu().float().mean()) for layer in layers]
    scale_stds = [
        float(layer.scale.detach().cpu().float().std(unbiased=False)) if layer.scale.numel() > 1 else 0.0
        for layer in layers
    ]
    linear_count = sum(isinstance(layer, HarmoQLinear) for layer in layers)
    conv_count = sum(isinstance(layer, HarmoQConv2d) for layer in layers)
    return {
        "quantized_layers": float(len(layers)),
        "quantized_linear_layers": float(linear_count),
        "quantized_conv_layers": float(conv_count),
        "mean_src_relative_update_norm": float(np.mean(src_norms)) if src_norms else 0.0,
        "src_max_relative_norm": float(src_max_relative_norm),
        "mean_hso_scale": float(np.mean(scales)) if scales else 1.0,
        "mean_hso_scale_std": float(np.mean(scale_stds)) if scale_stds else 0.0,
        "hso_mode": hso_mode if mode == "harmoq" else "none",
        "clip_init": clip_init if mode == "harmoq" else "none",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["fp32", "minmax", "harmoq"], default="harmoq")
    parser.add_argument("--bits", type=int, default=2)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "data/downloads/pretrained_models/SwinIR/002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth")
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/downloads/dataset/Set5")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/harmoq")
    parser.add_argument("--abr-iters", type=int, default=40)
    parser.add_argument("--src-max-relative-norm", type=float, default=0.03)
    parser.add_argument(
        "--hso-mode",
        choices=["scalar", "channelwise_scale", "channelwise_bounds"],
        default="scalar",
        help="HarmoQ scale mode for linear layers. channelwise_scale matches the released scale path with scalar clipping bounds.",
    )
    parser.add_argument("--clip-init", choices=["minmax", "mse"], default="minmax")
    parser.add_argument(
        "--quantize-conv",
        action="store_true",
        help="Also quantize convolution layers. The compact paper target follows the released SwinIR path and leaves this off.",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    lr_dir = args.dataset / "LR_bicubic" / "X2"
    lr_paths = sorted(lr_dir.glob("*.png"))
    if not lr_paths:
        raise FileNotFoundError(f"No LR png files found in {lr_dir}")

    model, layers = load_model(args.checkpoint, args.bits, device, quantize_conv=args.quantize_conv)
    if args.mode != "fp32":
        collect_calibration(model, layers, lr_paths, device)
        info = configure_quantization(layers, args.mode, args.abr_iters, device, args.src_max_relative_norm, args.hso_mode, args.clip_init)
    else:
        for layer in layers:
            layer.quant_enabled = False
        info = {"quantized_linear_layers": 0.0, "mean_src_relative_update_norm": 0.0, "mean_hso_scale": 1.0}

    image_dir = args.output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    for path in lr_paths:
        sr = run_model(model, read_rgb(path), device)
        save_rgb(sr, image_dir / path.name)

    meta = {
        "method": args.mode,
        "bits": args.bits if args.mode != "fp32" else 32,
        "scale": 2,
        "dataset": "Set5",
        "checkpoint": str(args.checkpoint),
        "algorithm": "HarmoQ SRC+HSO+ABR" if args.mode == "harmoq" else args.mode,
        **info,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
