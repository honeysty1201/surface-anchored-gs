# Use pixi's GCC and CUDA 12.6 instead of module-provided NVHPC/CUDA headers.
unset CPATH LIBRARY_PATH
export CUDA_HOME="$CONDA_PREFIX"
export CC="$CONDA_PREFIX/bin/aarch64-conda-linux-gnu-gcc"
export CXX="$CONDA_PREFIX/bin/aarch64-conda-linux-gnu-g++"
export CUDAHOSTCXX="$CXX"
export TORCH_CUDA_ARCH_LIST="9.0"
export MAX_JOBS="${MAX_JOBS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MPLCONFIGDIR="$CONDA_PREFIX/var/matplotlib"
export PYCUDA_CACHE_DIR="$CONDA_PREFIX/var/pycuda"
mkdir -p "$PYCUDA_CACHE_DIR" "$MPLCONFIGDIR"
