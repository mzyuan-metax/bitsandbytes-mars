#!/usr/bin/env bash
# build_mars.sh — build bitsandbytes for the Mars HTHPCC stack (cu-bridge toolchain).
#
# Prerequisites (environment):
#   export HPCC_PATH=/opt/hpcc
#   export CUDA_HOME=$HOME/fa-cudir        # dir with bin/nvcc, bin/gnu -> cucc wrappers
#   export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/bin:$PATH
#   export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
#   export CUCC_TARGETS=htcore1000         # target architecture(s), comma-separated
#   export MAX_JOBS=16
#   (runtime/verify additionally needs:
#    export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib:$LD_LIBRARY_PATH
#    export HPCC_PATH=/opt/hpcc)
#
# Outputs:
#   bitsandbytes/libbitsandbytes_cuda116.so   (name follows torch.version.cuda="11.6"
#                                              of the Mars torch build; cextension.py
#                                              loads libbitsandbytes_cuda<ver>.so)
#   dist/bitsandbytes-<ver>-*.whl             (wheel, built with the repo's python)
#
# See AGENTS.md §4 for the full guide.

set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"
cd "$HERE"

: "${HPCC_PATH:?HPCC_PATH must point at the Mars HTHPCC SDK (e.g. /opt/hpcc)}"
: "${CUDA_HOME:?CUDA_HOME must point at the cu-bridge wrapper dir (bin/nvcc -> cucc)}"
export CUCC_TARGETS="${CUCC_TARGETS:-htcore1000}"
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT="${HTCC_TOOLCHAIN_PROGRAM_TIMEOUT:-1200}"
export MAX_JOBS="${MAX_JOBS:-16}"

PYTHON="${PYTHON:-python3}"
BUILD_DIR="$HERE/build_mars"
OBJ_DIR="$BUILD_DIR/obj"
COMPAT_DIR="$BUILD_DIR/compat"

rm -rf "$OBJ_DIR" "$COMPAT_DIR"
mkdir -p "$OBJ_DIR" "$COMPAT_DIR"

# 1) CUB compatibility: the SDK ships hccub (namespace cub preserved); upstream
#    includes <cub/...> — expose hccub as "cub".
ln -sfn "$HPCC_PATH/include/hccub" "$COMPAT_DIR/cub"

NVCC="$CUDA_HOME/bin/nvcc"
COMMON_FLAGS="-O3 -DNDEBUG -std=c++14 -fPIC -DBUILD_CUDA -I$HERE/csrc -I$HERE/include -I$COMPAT_DIR"

# 2) Compile CUDA translation units (device+host; -rdc=true for cross-TU kernel
#    launches, matching upstream CUDA_SEPARABLE_COMPILATION=ON).
echo "== compiling csrc/kernels.cu"
"$NVCC" $COMMON_FLAGS --use_fast_math -rdc=true -c csrc/kernels.cu -o "$OBJ_DIR/kernels.o"
echo "== compiling csrc/ops.cu"
"$NVCC" $COMMON_FLAGS --use_fast_math -rdc=true -c csrc/ops.cu -o "$OBJ_DIR/ops.o"

# 3) Compile host translation units (same toolchain; header chain resolves via
#    the SDK cu-bridge compatibility headers).
for f in common cpu_ops pythonInterface; do
    echo "== compiling csrc/$f.cpp"
    "$NVCC" $COMMON_FLAGS -c "csrc/$f.cpp" -o "$OBJ_DIR/$f.o"
done

# 4) Link the shared library. The cu-bridge nvcc driver appends the hpcc device
#    link step (-fgpu-rdc --hpcc-link) and runtime libraries automatically;
#    -lcublas/-lcublasLt/-lcusparse resolve to the hcBLAS/hcBLASLt/hcSPARSE
#    compatibility layer.
echo "== linking libbitsandbytes_cuda116.so"
"$NVCC" -shared -o bitsandbytes/libbitsandbytes_cuda116.so \
    "$OBJ_DIR/kernels.o" "$OBJ_DIR/ops.o" \
    "$OBJ_DIR/common.o" "$OBJ_DIR/cpu_ops.o" "$OBJ_DIR/pythonInterface.o" \
    -lcudart -lcublas -lcublasLt -lcusparse

# 5) Build the wheel (package-data already includes libbitsandbytes*).
echo "== building wheel"
"$PYTHON" -m pip wheel --no-index --no-build-isolation --no-deps -w dist .

echo "== done"
ls -la bitsandbytes/libbitsandbytes_cuda116.so dist/bitsandbytes-*.whl