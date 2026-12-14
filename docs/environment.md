# Environment

One pixi environment for training, the method, SAM / CLIP encoding, naming and evaluation: Python 3.10, PyTorch 2.6,
CUDA 12.6, linux-aarch64 (built on Miyabi, GH200).

- `scripts/activate.sh` removes `CPATH` / `LIBRARY_PATH` and selects the environment's GCC and nvcc; the cluster modules
  otherwise put NVHPC and CUDA 13 headers first.
- `scripts/install_extensions.sh` builds both rasterizers, simple-knn, PyTorch3D and the LangSplat fork of SAM for SM90
  (`TORCH_CUDA_ARCH_LIST=9.0`). For another GPU change the architecture there and in `activate.sh`; for x86_64 also the
  platform and compiler packages in `pixi.toml`.
- `pixi.lock` does not cover the packages of `install-extensions`; their revisions are pinned in the script.
- Submodule fixes for this toolchain: `<cstdint>` in `rasterizer_impl.h`, `<cfloat>` in `simple_knn.cu`.
