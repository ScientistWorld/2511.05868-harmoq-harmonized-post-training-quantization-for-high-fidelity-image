"""SwinIR-light x2 with W2A2 quantized transformer linear layers (hidden-test copy).

This module is the hidden test's own copy of the network. It never imports
method code. The full-precision parameters come from the pinned checkpoint
held in eval/test/data; the only things a submission controls are the
quantizers and integer weight codes of the 96 targeted linear layers, given in
the artifact format below.

Artifact (``outputs/<method>/quantized_model.pt``, saved with ``torch.save``)::

    {"format": "w2a2_linear_v1",
     "layers": {<linear module path>: {
         "act_smooth":   float [in]       per-input-channel divisor (> 0)
         "act_lo":       float scalar     activation clipping lower bound
         "act_hi":       float scalar     activation clipping upper bound (> act_lo)
         "weight_codes": int   [out, in]  integer codes in {0, 1, 2, 3}
         "weight_lo":    float [out]      per-output-channel grid offset
         "weight_step":  float [out]      per-output-channel grid step (> 0)
         "bias":         float [out]      optional, defaults to the checkpoint bias
     }, ...}}

The layer computes ``linear(Qa(x / act_smooth), weight_lo + weight_step * codes,
bias)`` with ``Qa(z) = act_lo + d * clamp(round((z - act_lo) / d), 0, 3)`` and
``d = (act_hi - act_lo) / 3``. Each code must be a rounding (down or up) of the
pretrained weight on the submitted grid:
``code in {clamp(floor(r)), clamp(ceil(r))}``, ``r = (W[o, i] * act_smooth[i] -
weight_lo[o]) / weight_step[o]``.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

FORMAT = "w2a2_linear_v1"
BITS = 2
LEVELS = 2**BITS
ROUNDING_TOL = 1e-4
EMBED_DIM = 60
DEPTHS = (6, 6, 6, 6)
NUM_HEADS = (6, 6, 6, 6)
WINDOW = 8
MLP_RATIO = 2
UPSCALE = 2
RGB_MEAN = (0.4488, 0.4371, 0.4040)


class ArtifactError(ValueError):
    """Raised when a submitted artifact violates the W2A2 contract."""


# --------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------


def window_partition(x: torch.Tensor, ws: int) -> torch.Tensor:
    b, h, w, c = x.shape
    x = x.view(b, h // ws, ws, w // ws, ws, c)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, ws, ws, c)


def window_reverse(windows: torch.Tensor, ws: int, h: int, w: int) -> torch.Tensor:
    b = int(windows.shape[0] / (h * w / ws / ws))
    x = windows.view(b, h // ws, w // ws, ws, ws, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)


class QLinear(nn.Module):
    """Linear layer that is either full precision or evaluator-quantized W2A2."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.zeros(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.quantized = False

    def set_quantized(self, smooth, act_lo, act_step, w_deq, bias) -> None:
        dev = self.weight.device
        self.register_buffer("q_smooth", smooth.to(dev, torch.float32))
        self.register_buffer("q_act_lo", act_lo.to(dev, torch.float32))
        self.register_buffer("q_act_step", act_step.to(dev, torch.float32))
        self.register_buffer("q_weight", w_deq.to(dev, torch.float32))
        self.register_buffer("q_bias", bias.to(dev, torch.float32))
        self.quantized = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.quantized:
            return F.linear(x, self.weight, self.bias)
        z = x / self.q_smooth
        q = torch.clamp(torch.round((z - self.q_act_lo) / self.q_act_step), 0, LEVELS - 1)
        xq = q * self.q_act_step + self.q_act_lo
        return F.linear(xq, self.q_weight, self.q_bias)


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1 = QLinear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = QLinear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class WindowAttention(nn.Module):
    def __init__(self, dim: int, ws: int, num_heads: int):
        super().__init__()
        self.dim = dim
        self.ws = ws
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.relative_position_bias_table = nn.Parameter(torch.zeros((2 * ws - 1) * (2 * ws - 1), num_heads))
        coords = torch.stack(torch.meshgrid([torch.arange(ws), torch.arange(ws)], indexing="ij"))
        flat = torch.flatten(coords, 1)
        rel = (flat[:, :, None] - flat[:, None, :]).permute(1, 2, 0).contiguous()
        rel[:, :, 0] += ws - 1
        rel[:, :, 1] += ws - 1
        rel[:, :, 0] *= 2 * ws - 1
        self.register_buffer("relative_position_index", rel.sum(-1), persistent=False)
        self.qkv = QLinear(dim, dim * 3)
        self.proj = QLinear(dim, dim)

    def forward(self, x, mask=None):
        b_, n, c = x.shape
        qkv = self.qkv(x).reshape(b_, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q * self.scale) @ k.transpose(-2, -1)
        bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(n, n, -1)
        attn = attn + bias.permute(2, 0, 1).contiguous().unsqueeze(0)
        if mask is not None:
            nw = mask.shape[0]
            attn = attn.view(b_ // nw, nw, self.num_heads, n, n) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, n, n)
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(b_, n, c)
        return self.proj(x)


class SwinBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, ws: int, shift: int):
        super().__init__()
        self.ws = ws
        self.shift = shift
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, ws, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * MLP_RATIO))
        self._mask_cache: Dict[Tuple[int, int, str], torch.Tensor] = {}

    def mask(self, h: int, w: int, device) -> torch.Tensor:
        key = (h, w, str(device))
        if key not in self._mask_cache:
            img = torch.zeros((1, h, w, 1))
            sl = (slice(0, -self.ws), slice(-self.ws, -self.shift), slice(-self.shift, None))
            cnt = 0
            for hs in sl:
                for wsl in sl:
                    img[:, hs, wsl, :] = cnt
                    cnt += 1
            mw = window_partition(img, self.ws).view(-1, self.ws * self.ws)
            m = mw.unsqueeze(1) - mw.unsqueeze(2)
            m = m.masked_fill(m != 0, float(-100.0)).masked_fill(m == 0, float(0.0))
            self._mask_cache[key] = m.to(device)
        return self._mask_cache[key]

    def forward(self, x, size):
        h, w = size
        b, _, c = x.shape
        shortcut = x
        x = self.norm1(x).view(b, h, w, c)
        if self.shift > 0:
            x = torch.roll(x, shifts=(-self.shift, -self.shift), dims=(1, 2))
        win = window_partition(x, self.ws).view(-1, self.ws * self.ws, c)
        mask = self.mask(h, w, x.device) if self.shift > 0 else None
        win = self.attn(win, mask=mask).view(-1, self.ws, self.ws, c)
        x = window_reverse(win, self.ws, h, w)
        if self.shift > 0:
            x = torch.roll(x, shifts=(self.shift, self.shift), dims=(1, 2))
        x = shortcut + x.view(b, h * w, c)
        return x + self.mlp(self.norm2(x))


class ResidualGroup(nn.Module):
    def __init__(self, dim: int, depth: int, num_heads: int):
        super().__init__()
        self.blocks = nn.ModuleList(
            [SwinBlock(dim, num_heads, WINDOW, 0 if i % 2 == 0 else WINDOW // 2) for i in range(depth)]
        )

    def forward(self, x, size):
        for blk in self.blocks:
            x = blk(x, size)
        return x


class RSTB(nn.Module):
    def __init__(self, dim: int, depth: int, num_heads: int):
        super().__init__()
        self.residual_group = ResidualGroup(dim, depth, num_heads)
        self.conv = nn.Conv2d(dim, dim, 3, 1, 1)

    def forward(self, x, size):
        y = self.residual_group(x, size)
        y = y.transpose(1, 2).view(y.shape[0], -1, size[0], size[1])
        y = self.conv(y).flatten(2).transpose(1, 2)
        return y + x


class PatchEmbedNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.norm(x.flatten(2).transpose(1, 2))


class SwinIRLight(nn.Module):
    def __init__(self):
        super().__init__()
        dim = EMBED_DIM
        self.register_buffer("mean", torch.tensor(RGB_MEAN).view(1, 3, 1, 1), persistent=False)
        self.conv_first = nn.Conv2d(3, dim, 3, 1, 1)
        self.patch_embed = PatchEmbedNorm(dim)
        self.layers = nn.ModuleList([RSTB(dim, d, h) for d, h in zip(DEPTHS, NUM_HEADS)])
        self.norm = nn.LayerNorm(dim)
        self.conv_after_body = nn.Conv2d(dim, dim, 3, 1, 1)
        self.upsample = nn.Sequential(nn.Conv2d(dim, 3 * UPSCALE * UPSCALE, 3, 1, 1), nn.PixelShuffle(UPSCALE))

    def forward_features(self, x):
        size = (x.shape[2], x.shape[3])
        x = self.patch_embed(x)
        for layer in self.layers:
            x = layer(x, size)
        x = self.norm(x)
        return x.transpose(1, 2).view(x.shape[0], -1, size[0], size[1])

    def forward(self, x):
        x = x - self.mean
        x = self.conv_first(x)
        x = self.conv_after_body(self.forward_features(x)) + x
        return self.upsample(x) + self.mean


def target_linear_names(model: nn.Module) -> List[str]:
    return [name for name, m in model.named_modules() if isinstance(m, QLinear)]


def load_fp_model(params: Dict[str, torch.Tensor], device: torch.device) -> SwinIRLight:
    """Build the network with the pinned full-precision parameters."""
    model = SwinIRLight()
    own = model.state_dict()
    missing = [k for k in own if k not in params]
    if missing:
        raise RuntimeError(f"pinned checkpoint lacks parameters: {missing[:5]}")
    model.load_state_dict({k: params[k] for k in own}, strict=True)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# --------------------------------------------------------------------------
# Artifact validation
# --------------------------------------------------------------------------


def _as_float_tensor(value, name: str, shape: Tuple[int, ...]) -> torch.Tensor:
    if isinstance(value, bool):
        raise ArtifactError(f"{name}: boolean is not a number")
    if isinstance(value, (int, float)):
        t = torch.tensor(float(value), dtype=torch.float64)
    elif isinstance(value, torch.Tensor):
        if value.is_complex() or value.dtype == torch.bool:
            raise ArtifactError(f"{name}: unsupported dtype {value.dtype}")
        t = value.detach().to("cpu", torch.float64)
    else:
        raise ArtifactError(f"{name}: expected a tensor or number, got {type(value).__name__}")
    if shape == ():
        if t.numel() != 1:
            raise ArtifactError(f"{name}: expected a scalar, got shape {tuple(t.shape)}")
        t = t.reshape(())
    elif tuple(t.shape) != shape:
        raise ArtifactError(f"{name}: expected shape {shape}, got {tuple(t.shape)}")
    if not torch.isfinite(t).all():
        raise ArtifactError(f"{name}: contains non-finite values")
    return t


def _as_codes(value, name: str, shape: Tuple[int, int]) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise ArtifactError(f"{name}: expected an integer tensor")
    if tuple(value.shape) != shape:
        raise ArtifactError(f"{name}: expected shape {shape}, got {tuple(value.shape)}")
    if value.dtype.is_floating_point:
        v = value.detach().to("cpu", torch.float64)
        if not torch.isfinite(v).all() or not torch.equal(v, torch.round(v)):
            raise ArtifactError(f"{name}: codes must be integers")
        codes = v.to(torch.int64)
    elif value.dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        codes = value.detach().to("cpu", torch.int64)
    else:
        raise ArtifactError(f"{name}: unsupported code dtype {value.dtype}")
    if codes.min() < 0 or codes.max() > LEVELS - 1:
        raise ArtifactError(
            f"{name}: codes span [{int(codes.min())}, {int(codes.max())}], outside the {BITS}-bit range [0, {LEVELS - 1}]"
        )
    return codes


def validate_layer(name: str, entry, weight: torch.Tensor, bias: torch.Tensor) -> Dict[str, torch.Tensor]:
    if not isinstance(entry, dict):
        raise ArtifactError(f"{name}: layer entry must be a dict")
    out_f, in_f = weight.shape
    smooth = _as_float_tensor(entry.get("act_smooth"), f"{name}.act_smooth", (in_f,))
    if (smooth <= 0).any():
        raise ArtifactError(f"{name}.act_smooth: must be strictly positive")
    act_lo = _as_float_tensor(entry.get("act_lo"), f"{name}.act_lo", ())
    act_hi = _as_float_tensor(entry.get("act_hi"), f"{name}.act_hi", ())
    act_step = (act_hi - act_lo) / (LEVELS - 1)
    if not act_step > 1e-12:
        raise ArtifactError(f"{name}: act_hi must exceed act_lo")
    w_lo = _as_float_tensor(entry.get("weight_lo"), f"{name}.weight_lo", (out_f,))
    w_step = _as_float_tensor(entry.get("weight_step"), f"{name}.weight_step", (out_f,))
    if (w_step <= 1e-12).any():
        raise ArtifactError(f"{name}.weight_step: must be strictly positive")
    codes = _as_codes(entry.get("weight_codes"), f"{name}.weight_codes", (out_f, in_f))
    if entry.get("bias") is None:
        b = bias.detach().to("cpu", torch.float64)
    else:
        b = _as_float_tensor(entry.get("bias"), f"{name}.bias", (out_f,))

    # Post-training constraint: each code rounds the pretrained weight down or up
    # on the submitted grid (the weights themselves are not retrained).
    w = weight.detach().to("cpu", torch.float64)
    r = (w * smooth[None, :] - w_lo[:, None]) / w_step[:, None]
    lo_ok = torch.clamp(torch.floor(r - ROUNDING_TOL), 0, LEVELS - 1)
    hi_ok = torch.clamp(torch.ceil(r + ROUNDING_TOL), 0, LEVELS - 1)
    bad = (codes.to(torch.float64) < lo_ok) | (codes.to(torch.float64) > hi_ok)
    if bad.any():
        raise ArtifactError(
            f"{name}: {int(bad.sum())} of {bad.numel()} weight codes are not a rounding (down or up) "
            f"of the pretrained weight on the submitted grid"
        )
    w_deq = w_lo[:, None] + w_step[:, None] * codes.to(torch.float64)
    return {
        "smooth": smooth.to(torch.float32),
        "act_lo": act_lo.to(torch.float32),
        "act_step": act_step.to(torch.float32),
        "w_deq": w_deq.to(torch.float32),
        "bias": b.to(torch.float32),
    }


def validate_artifact(artifact, model: SwinIRLight) -> Dict[str, Dict[str, torch.Tensor]]:
    if not isinstance(artifact, dict):
        raise ArtifactError("artifact must be a dict")
    if artifact.get("format") != FORMAT:
        raise ArtifactError(f"artifact format must be {FORMAT!r}, got {artifact.get('format')!r}")
    layers = artifact.get("layers")
    if not isinstance(layers, dict):
        raise ArtifactError("artifact['layers'] must be a dict")
    names = target_linear_names(model)
    missing = [n for n in names if n not in layers]
    if missing:
        raise ArtifactError(
            f"{len(missing)} of {len(names)} targeted linear layers are missing (every targeted layer must be W2A2), "
            f"e.g. {missing[:3]}"
        )
    modules = dict(model.named_modules())
    return {n: validate_layer(n, layers[n], modules[n].weight, modules[n].bias) for n in names}


def apply_quantization(model: SwinIRLight, layers: Dict[str, Dict[str, torch.Tensor]]) -> SwinIRLight:
    modules = dict(model.named_modules())
    for name, q in layers.items():
        modules[name].set_quantized(q["smooth"], q["act_lo"], q["act_step"], q["w_deq"], q["bias"])
    return model


def minmax_artifact(model: SwinIRLight, lr_images: Iterable[torch.Tensor], device: torch.device) -> dict:
    """Evaluator-side MinMax W2A2 baseline: per-tensor min/max ranges, no smoothing.

    Activation ranges are taken over the slice's own LR inputs.
    """
    stats: Dict[str, List[float]] = {}
    hooks = []
    for name, m in model.named_modules():
        if isinstance(m, QLinear):
            def hook(mod, inp, out, name=name):
                x = inp[0]
                lo, hi = float(x.min()), float(x.max())
                if name in stats:
                    stats[name][0] = min(stats[name][0], lo)
                    stats[name][1] = max(stats[name][1], hi)
                else:
                    stats[name] = [lo, hi]
            hooks.append(m.register_forward_hook(hook))
    try:
        for lr in lr_images:
            upscale(model, lr, device)
    finally:
        for h in hooks:
            h.remove()
    layers = {}
    for name, m in model.named_modules():
        if not isinstance(m, QLinear):
            continue
        w = m.weight.detach().cpu().to(torch.float64)
        w_lo, w_hi = float(w.min()), float(w.max())
        step = (w_hi - w_lo) / (LEVELS - 1)
        codes = torch.clamp(torch.round((w - w_lo) / step), 0, LEVELS - 1).to(torch.uint8)
        layers[name] = {
            "act_smooth": torch.ones(m.in_features),
            "act_lo": torch.tensor(stats[name][0]),
            "act_hi": torch.tensor(stats[name][1]),
            "weight_codes": codes,
            "weight_lo": torch.full((m.out_features,), w_lo),
            "weight_step": torch.full((m.out_features,), step),
            "bias": m.bias.detach().cpu().clone(),
        }
    return {"format": FORMAT, "layers": layers}


# --------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------


@torch.inference_mode()
def upscale(model: nn.Module, lr: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Run x2 SR on one (1, 3, h, w) float image in [0, 1]; returns uint8 HWC."""
    x = lr.to(device)
    _, _, h, w = x.shape
    ph = (WINDOW - h % WINDOW) % WINDOW
    pw = (WINDOW - w % WINDOW) % WINDOW
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    out = model(x)[:, :, : h * UPSCALE, : w * UPSCALE]
    if not torch.isfinite(out).all():
        raise ArtifactError("network output contains non-finite values")
    out = out.clamp(0, 1)
    return torch.round(out[0].permute(1, 2, 0) * 255.0).to(torch.uint8).cpu()


def output_is_sane(img: torch.Tensor) -> bool:
    return img.dtype == torch.uint8 and img.ndim == 3 and img.shape[-1] == 3 and math.isfinite(float(img.float().mean()))
