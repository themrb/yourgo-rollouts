#!/usr/bin/env bash
# setup.sh : the GPU kernel compiler (NVIDIA's NVRTC, from PyPI) and numpy in .venv-gpu of this repository: 223 MB.
# Only bench_gpu.py (the net alone, through PyTorch) needs more: `torch`, 5 GB, not installed here.
# Nothing system-wide. Remove with: rm -rf .venv-gpu
set -euo pipefail
cd "$(dirname "$0")/.."
[ -x .venv-gpu/bin/python ] || python3 -m venv .venv-gpu
.venv-gpu/bin/pip install --no-cache-dir --no-deps nvidia-cuda-nvrtc==13.5.79 numpy==2.5.5
