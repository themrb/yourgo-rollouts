#!/usr/bin/env bash
# check.sh [OUTDIR] : says whether the GPU is usable now and, if it is, runs the GPU benchmark.
# nvidia-smi may fail while CUDA still works (it did on 2026-12-09, kernel module and user library being of different versions): the benchmark's own first line decides.
cd "$(dirname "$0")/.."
out=${1:-gpu-out}; mkdir -p "$out"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>&1 | tee "$out/nvidia-smi.txt"
[ -x .venv-gpu/bin/python ] || { echo "no .venv-gpu: run gpu/setup.sh first"; exit 1; }
[ -f build/libyg.so ] || make
.venv-gpu/bin/python gpu/bench_gpu.py "$out/gpu.json" | tee "$out/gpu.txt"
