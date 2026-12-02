# python-hem

纯 NumPy 的 HEM 湿蒸汽求解器，显式格式，直接读 OpenFOAM 的 `polyMesh` 文件，不链接任何 OpenFOAM 库。

和 `../openfoam/` 的关系：同一个物理模型（HEM + IAPWS 物性）、两种实现。这一支走显式时间推进，适合大规模、简单几何；`openfoam/` 那一支走隐式稳态，适合 TVR 这类需要收敛到定常的算例。

## 跑起来需要三样东西

1. **物性表** — `python3 make_hem_table_v2.py` 生成，求解器启动时 `np.loadtxt` 读它
2. **初场** — `python3 init1d.py <case>`，产出一维解作为 `INITF`（`.npy`）
3. **算例目录** — 含 `constant/polyMesh/`、`constant/hemDict`、边界条件

```bash
HEM_NT=64 taskset -c 0-63 python3 hem_solver8.py <case> <tag> <tEnd> <tSnap> <maxStep>
```

## 文件

| 文件 | 用途 |
|---|---|
| `hem_solver2.py` | 基线（163 ms/步 @33k），要复现 166× 从它开始 |
| `hem_solver8.py` | 生产版（0.98 ms/步 @64 核） |
| `hemfast_par.py` | 八段循环的并行版，`hemfast_gpu.py` 照它逐字移植 |
| `hemfast_gpu.py` | numba.cuda 版，5 个 kernel |
| `make_hem_table_v2.py` | 物性表生成 |
| `init1d.py` | 一维初场 |
| `_prof.py` | cProfile 封装 |

## 开关

`HEM_NT` 线程数、`HEM_RESTART` 续跑、`HEM_PAD` / `HEM_RENUM` / `HEM_FTOUCH` 三个实验开关。后三个都是**负优化或无效**，保留只为复现当时的结论：`HEM_PAD`、`HEM_RENUM` 掉速，`HEM_FTOUCH` 对 NUMA 无影响。

优化过程、负面结果、GPU 数值对账见 `../docs/python-hem.md`。
