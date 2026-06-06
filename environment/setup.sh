#!/bin/bash
# Install Python packages into the container overlay.
# Python dependencies live here, not in container.def or runtime scripts.

set -e

command -v uv >/dev/null 2>&1 || python -m pip install uv

uv pip install --system --index-url https://download.pytorch.org/whl/cu121 \
    torch torchvision

uv pip install --system \
    einops \
    lmdb \
    numpy \
    opencv-python-headless \
    pillow \
    pyyaml \
    requests \
    scikit-image \
    scipy \
    tqdm
