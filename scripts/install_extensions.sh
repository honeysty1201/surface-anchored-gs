#!/usr/bin/env bash
# CUDA extensions (rasterizers, simple-knn, PyTorch3D) and the LangSplat fork of SAM, built in the pixi environment.
set -euo pipefail
cd "$(dirname "$0")/.."
install="python -m pip install -v --no-build-isolation --no-deps --no-cache-dir"
$install ./submodules/diff-plane-rasterization ./submodules/diff-plane-rasterization-topk ./submodules/simple-knn
$install git+https://github.com/minghanqin/segment-anything-langsplat.git@e5dbe4b5616e24f02f15ce5a439a5edf228b3a75
# torch 2.6 drops its own -gencode flag when PyTorch3D passes -ccbin=...aarch64..., so the target is given here.
NVCC_FLAGS="-gencode=arch=compute_90,code=sm_90" FORCE_CUDA=1 \
  $install git+https://github.com/facebookresearch/pytorch3d.git@7f8a8a142fa1383a7895ed01dd7082105f9a81fb
