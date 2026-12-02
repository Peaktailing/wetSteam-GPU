#!/bin/bash
# 用法: bash wsgpu_check.sh <caseDir>
# 读网格单元数与分解份数，给出 GPU 开/关建议（阈值 5000 单元/rank）
case=$(readlink -f "${1:-.}")
cells=$(checkMesh -case "$case" 2>/dev/null | grep -m1 "    cells:" | grep -o "[0-9]\+")
np=$(foamDictionary -entry numberOfSubdomains -value "$case/system/decomposeParDict" 2>/dev/null)
[ -z "$np" ] && np=1
per=$(( cells / np ))

echo "case        : $case"
echo "cells       : $cells"
echo "subdomains  : $np"
echo "cells/rank  : $per"

if [ "$per" -ge 9000 ]; then
    echo "建议        : WSGPU=1   (预期 1.3~1.8x，rank 越少越快)"
elif [ "$per" -ge 5000 ]; then
    echo "建议        : WSGPU=1   (预期 1.2~1.3x，收益有限但为正)"
elif [ "$per" -ge 2500 ]; then
    echo "建议        : WSGPU=auto 或 0（临界区，实测接近 1.0x，建议先用 0 保守跑）"
else
    echo "建议        : 不设 WSGPU（纯 CPU 更快；此规模 GPU 只会增加开销）"
fi
