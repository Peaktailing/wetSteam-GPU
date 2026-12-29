#!/bin/bash
# Build script for wsGpu standalone GPU PoC (hpc-node, no cmake: gcc 11.4 + nvcc 12.8, sm_90)
# Usage:  bash build.sh [all|lib|tests|<name>...]
# Env:    WS_ROOT (default: script dir), CUDA_HOME (default: /usr/local/cuda)
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
NVCC="$CUDA_HOME/bin/nvcc"
CXX="g++"
INC="-I$ROOT/include"
NVFLAGS="-O3 -std=c++17 -arch=sm_90 --extended-lambda $INC -Xcompiler -fPIC"
CXXFLAGS="-O3 -std=c++17 -fPIC $INC"
LDFLAGS="-L$CUDA_HOME/lib64 -lcusparse -lcudart -Xlinker -rpath -Xlinker $ROOT/lib -Xlinker -rpath -Xlinker $CUDA_HOME/lib64"

mkdir -p "$ROOT/build" "$ROOT/lib" "$ROOT/bin"
cd "$ROOT"

LIB_SRCS=""
for f in src/gpu_util.cu src/meshio.cpp src/fv.cpp src/fv_kernels.cu \
         src/ldu.cpp src/ldu_kernels.cu src/thermo.cu src/turb.cu; do
    [ -f "$f" ] && LIB_SRCS="$LIB_SRCS $f"
done

OBJS=""
for f in $LIB_SRCS; do
    o="build/$(basename "${f%.*}").o"
    OBJS="$OBJS $o"
    if [ "$f" -nt "$o" ] || [ -n "$(find "$ROOT/include" "$ROOT/src" -name '*.h' -newer "$o" -print -quit 2>/dev/null)" ]; then
        echo "[cc] $f"
        case "$f" in
            *.cu) "$NVCC" $NVFLAGS -c "$f" -o "$o" || exit 1 ;;
            *.cpp) "$CXX" $CXXFLAGS -c "$f" -o "$o" || exit 1 ;;
        esac
    fi
done

echo "[ld] lib/libwsfv.so"
"$NVCC" -shared -o lib/libwsfv.so $OBJS $LDFLAGS || exit 1

build_exe() {   # $1 = source path (tests/test_x.cu or src/poc.cu)
    local f="$1"
    local n="$(basename "${f%.*}")"
    local o="build/exe_$n.o"
    echo "[cc] $f"
    case "$f" in
        *.cu) "$NVCC" $NVFLAGS -c "$f" -o "$o" || return 1 ;;
        *.cpp) "$CXX" $CXXFLAGS -c "$f" -o "$o" || return 1 ;;
    esac
    echo "[ld] bin/$n"
    "$NVCC" -o "bin/$n" "$o" -L"$ROOT/lib" -lwsfv $LDFLAGS || return 1
}

if [ $# -eq 0 ]; then set -- all; fi
for a in "$@"; do
    case "$a" in
        all)
            for t in tests/test_*.cu tests/test_*.cpp; do [ -f "$t" ] && build_exe "$t"; done
            [ -f src/poc.cu ] && build_exe src/poc.cu
            ;;
        lib) : ;;
        test_*) build_exe "tests/$a.${WS_TEST_EXT:-cu}" || build_exe "tests/$a.cpp" ;;
        wsgpu_poc) build_exe src/poc.cu ;;
        *) echo "unknown target $a" ;;
    esac
done
echo "[done]"