"""MATLAB-compatible bicubic resize (``imresize(img, scale, 'bicubic')``, with
antialiasing and symmetric border handling), used to make the LR inputs.

Same kernel, coordinate mapping and boundary rule as the standard
``imresize`` used by SR benchmarks (e.g. BasicSR ``matlab_functions.imresize``),
written as two dense resampling matrices.
"""

from __future__ import annotations

import math

import numpy as np


def _cubic(x: np.ndarray) -> np.ndarray:
    ax = np.abs(x)
    ax2, ax3 = ax**2, ax**3
    return (1.5 * ax3 - 2.5 * ax2 + 1.0) * (ax <= 1) + (-0.5 * ax3 + 2.5 * ax2 - 4.0 * ax + 2.0) * ((ax > 1) & (ax <= 2))


def resize_matrix(in_len: int, out_len: int, scale: float) -> np.ndarray:
    kernel_width = 4.0
    if scale < 1:
        kernel_width /= scale
    x = np.arange(1, out_len + 1, dtype=np.float64)
    u = x / scale + 0.5 * (1.0 - 1.0 / scale)
    left = np.floor(u - kernel_width / 2.0)
    p = int(math.ceil(kernel_width)) + 2
    idx = left[:, None] + np.arange(p, dtype=np.float64)[None, :]
    dist = u[:, None] - idx
    w = scale * _cubic(dist * scale) if scale < 1 else _cubic(dist)
    w = w / w.sum(axis=1, keepdims=True)
    j = idx.astype(np.int64) - 1
    j = np.where(j < 0, -j - 1, j)
    j = np.where(j >= in_len, 2 * in_len - 1 - j, j)
    if j.min() < 0 or j.max() >= in_len:
        raise ValueError("image too small for the resize kernel")
    m = np.zeros((out_len, in_len), dtype=np.float64)
    np.add.at(m, (np.repeat(np.arange(out_len), p), j.ravel()), w.ravel())
    return m


def imresize_uint8(img: np.ndarray, scale: float) -> np.ndarray:
    """uint8 HxWxC -> uint8 resized image (MATLAB rounding and saturation)."""
    if img.dtype != np.uint8 or img.ndim != 3:
        raise ValueError("expected a uint8 HxWxC image")
    h, w = img.shape[:2]
    oh, ow = int(math.ceil(h * scale)), int(math.ceil(w * scale))
    mh, mw = resize_matrix(h, oh, scale), resize_matrix(w, ow, scale)
    x = img.astype(np.float64)
    out = np.einsum("oh,hwc->owc", mh, x)
    out = np.einsum("pw,owc->opc", mw, out)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def make_pair(hr: np.ndarray, lr_crop: int | None):
    """Mod-crop HR to even size, make LR = bicubic x0.5, optionally take the
    centred ``lr_crop`` LR window and the aligned HR window."""
    h, w = (hr.shape[0] // 2) * 2, (hr.shape[1] // 2) * 2
    hr = hr[:h, :w]
    lr = imresize_uint8(np.ascontiguousarray(hr), 0.5)
    lh, lw = lr.shape[:2]
    if (lh * 2, lw * 2) != (h, w):
        raise RuntimeError("LR/HR size mismatch")
    if lr_crop is not None:
        top, left = (lh - lr_crop) // 2, (lw - lr_crop) // 2
        if top < 0 or left < 0:
            raise RuntimeError("image smaller than the crop")
        lr = lr[top : top + lr_crop, left : left + lr_crop]
        hr = hr[2 * top : 2 * (top + lr_crop), 2 * left : 2 * (left + lr_crop)]
    return np.ascontiguousarray(lr), np.ascontiguousarray(hr)
