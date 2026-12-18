#!/usr/bin/env python3
"""Check that refining same-shaped layers side by side (--abr-group G) gives the
same bounds as refining each layer alone (G = 1). Uses the runner's default
quantizer granularity (per-output-channel weight bounds)."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method"))
import harmoq_runner as hr  # noqa: E402


def make_layers(device):
    g = torch.Generator().manual_seed(0)
    layers = []
    for k in range(3):
        lin = torch.nn.Linear(60, 180)
        with torch.no_grad():
            lin.weight.copy_(torch.randn(180, 60, generator=g) * 0.1)
            lin.bias.copy_(torch.randn(180, generator=g) * 0.01)
        layer = hr.HarmoQLinear(lin, 2).to(device)
        x = torch.randn(4096, 60, generator=g) * (1.0 + torch.rand(60, generator=g) * 3)
        x[:, k] *= 8.0  # an outlier channel, different per layer
        layer.inputs = [x]
        layer.init_minmax(hso_mode="channelwise_scale", clip_init="mse")
        layer.apply_src(lam=1e-2, max_relative_norm=0.03)
        layers.append(layer)
    return layers


def bounds(layer) -> list:
    """All clipping bounds of a layer as a flat list (per-channel weight bounds included)."""
    return torch.cat(
        [layer.act_lower.detach().reshape(-1), layer.act_upper.detach().reshape(-1), layer.weight_lower.detach().reshape(-1), layer.weight_upper.detach().reshape(-1)]
    ).cpu().tolist()


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    base = make_layers(device)
    args = argparse.Namespace(seed=0, abr_iters=400, abr_lr=1e-2, abr_min_lr=1e-4, abr_warmup=40, abr_weight_decay=1e-5, abr_rows=0, bits=2, abr_group=1)
    res = {}
    for g in (1, 3):
        layers = copy.deepcopy(base)
        for l, b in zip(layers, base):
            l.inputs = list(b.inputs)
        args.abr_group = g
        info = hr.run_abr(layers, args, device)
        res[g] = (info, [bounds(l) for l in layers])
    diff = max(abs(a - b) for la, lb in zip(res[1][1], res[3][1]) for a, b in zip(la, lb))
    init = [bounds(l) for l in base]
    moved = max(abs(a - b) for la, lb in zip(res[1][1], init) for a, b in zip(la, lb))
    out = {"group1": res[1], "group3": res[3], "init": init, "max_abs_bound_diff": diff, "max_bound_move": moved}
    print(json.dumps(out, indent=1))
    if not diff <= 1e-3 * max(1.0, moved):
        print("grouped ABR differs from per-layer ABR", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
