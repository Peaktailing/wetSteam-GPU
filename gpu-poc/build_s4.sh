#!/bin/bash
# S4 scratch build: minimal object set (bypasses WIP src/turb.cu of other modules).
set -u
ROOT=~/ws/wsGpu
CUDA_HOME=/usr/local/cuda
NVCC="$CUDA_HOME/bin/nvcc"
CXX=g++
INC="-I$ROOT/include -I$ROOT/src"
NVFLAGS="-O3 -std=c++17 -arch=sm_90 --extended-lambda $INC -Xcompiler -fPIC"
CXXFLAGS="-O3 -std=c++17 -fPIC $INC"
LDFLAGS="-L$CUDA_HOME/lib64 -lcusparse -lcudart -Xlinker -rpath -Xlinker $ROOT/lib -Xlinker -rpath -Xlinker $CUDA_HOME/lib64"
mkdir -p "$ROOT/build/s4" "$ROOT/bin"
cd "$ROOT" || exit 1

"$NVCC" $NVFLAGS -c src/gpu_util.cu -o build/s4/gpu_util.o || exit 1
"$CXX"  $CXXFLAGS -c src/meshio.cpp -o build/s4/meshio.o || exit 1
"$CXX"  $CXXFLAGS -c src/ldu.cpp -o build/s4/ldu.o || exit 1
"$NVCC" $NVFLAGS -c src/ldu_kernels.cu -o build/s4/ldu_kernels.o || exit 1

case "${1:-}" in
  test_ldu)
    "$CXX" $CXXFLAGS -c tests/test_ldu.cpp -o build/s4/test_ldu.o || exit 1
    "$NVCC" -o bin/test_ldu build/s4/test_ldu.o build/s4/ldu.o build/s4/ldu_kernels.o \
            build/s4/meshio.o build/s4/gpu_util.o $LDFLAGS || exit 1
    ;;
  bench_spmv)
    "$NVCC" $NVFLAGS -c tests/bench_spmv.cu -o build/s4/bench_spmv.o || exit 1
    "$NVCC" -o bin/bench_spmv build/s4/bench_spmv.o build/s4/ldu.o build/s4/ldu_kernels.o \
            build/s4/meshio.o build/s4/gpu_util.o $LDFLAGS || exit 1
    ;;
  *) echo "usage: $0 {test_ldu|bench_spmv}"; exit 1 ;;
esac
echo "[done] $1"
