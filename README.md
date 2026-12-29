# wetSteam-GPU

两条湿蒸汽 HEM 求解器的实现，加上把它们推到 v2412 和 GPU 上的全过程记录：

- **`openfoam/`** — ESI OpenFOAM 的 `wetSteamFoam`（隐式稳态），移植到 v2412，并给逐单元物性链加了可选 GPU 后端
- **`python-hem/`** — 纯 NumPy 的显式 HEM 求解器，从 163 ms/步 优化到 0.98 ms/步，附 numba.cuda 版
- **`gpu-poc/`** — 下一代单卡全 GPU 求解器 PoC（`wsGpu`，2026-12-23 起）：35,200 单元真实湿蒸汽算例上把整个 PIMPLE 外迭代（meshio + FV 算子 + LDU 求解器 + 物性 + k-ω SST）搬进显存，逐层与 OpenFOAM-7 CPU 参考对账

两者物理相同（HEM + IAPWS 物性），瓶颈不同，所以「GPU 值不值得」的答案也不同。这个仓库的重点不是代码量，而是**把这两条判定线量出来**：什么时候该开 GPU、什么时候纯 CPU 更快、哪些优化方向看着对其实是负收益。

> **许可**：`openfoam/` 是 Fürst & Halama (2021) 的派生副本，继续适用 GPL-3.0（见 `GPL-3.0.txt`），再分发须沿用同一许可；`python-hem/`、`docs/`、`bench/` 等自有部分采用 PolyForm Noncommercial 1.0.0（见 `LICENSE`），非商业使用免费、商业使用需事先取得授权，并附加 `LICENSE-ADDENDUM.md`（版本 1.0）与 `SANCTIONS-LIST.md`。完整说明见 `NOTICE.md`。

---

## 目录

| 路径 | 内容 |
|---|---|
| `openfoam/of7/` | OpenFOAM-7（ESI v1912）分支，含 GPU 宿主钩子，产物 `wetSteamFoamGPU` + `libwetSteamSystemGPU.so` |
| `openfoam/v2412/` | 同源代码在 ESI v2412（conda 版）上的移植分支，产物名保持 `wetSteamFoam` |
| `openfoam/gpu/` | GPU 后端：`kern.cu`、`wsgpu.h`、`wsgpu_check.sh`、`gpu_patch.py` |
| `openfoam/patch/of7-gpu-hooks.patch` | 相对上游的完整改动（6 文件 / 520 行），`of7/` 就是它的落地结果 |
| `python-hem/` | 显式 HEM 求解器七件套 + 自己的 README |
| `docs/PORT-2412.md` | v1912 → v2412 移植记录：真实根因、三个坑、算例三处必改、运行验证 |
| `docs/GPU-report-2026-12-02.md` | GPU 那一轮的完整实验报告（373 行）：精度对账、计时、三个并行方案 A/B |
| `docs/python-hem.md` | 显式分支的优化史：166× 怎么来的、哪些方向被实测否掉 |
| `bench/results.csv` | OpenFOAM 分支的实测数，机读版 |
| `gpu-poc/` | 单卡全 GPU 求解器 PoC 源码、子系统报告与验收脚本（见下「三、单卡全 GPU PoC」与 `gpu-poc/README.md`） |

不含：编译产物（`*.o` / `*.so` / `Make/linux64*`）、算例网格与场、服务器日志。

---

## 一、OpenFOAM 分支

### 1. v2412 移植：源码零改动

曾判断「2412 是重构分支，要重写模块引用」，实测推翻：conda 版 v2412 与 v1912 同属 ESI 家族，`pimpleControl`、`fvOptions`、`TurbulenceModels` 的访问器一致，v1912 上打过的 4 处 API 补丁在 v2412 上原样编过。

真正卡住的是编译环境，根因只有一行：

```
rules/General/Gcc/c++:8    CC := $(GXX)$(COMPILER_VERSION) -std=c++17
```

conda 包里 `GXX`、`COMPILER_VERSION` 都没定义，`CC` 退化成 ` -std=c++17`，shell 把它当变量赋值、把下一个词 `-m64` 当命令执行。设 `export GXX=g++ COMPILER_VERSION=` 即通。注意 `export CC=g++` 无效——规则文件用 `:=` 立即展开，会覆盖环境变量。

源码层面只加了一行：`createFields.H` 里把 `transportProperties` 注册进 objectRegistry。其余两处是算例字典：`alphat` 的壁面函数名、`constant/transportProperties` 补 `Pr`。详见 `docs/PORT-2412.md`。

### 2. GPU 后端：只替换最贵的那一块

每步成本结构是反直觉的——**不是线性求解贵，是每次求解后那遍逐单元物性刷新贵**（约 75%）。压力方程链只占 12%，`Ts(p)` 的牛顿反解 13%。所以 GPU 做的是「逐单元、不读邻居、纯标量超越函数」，而不是替换 400+ 次 Gauss-Seidel 扫描（每次都要 halo 交换，Amdahl 上限只有 4 倍）。

`kern.cu` 覆盖 IAPWS `(p,h)→T` 反解、`Cp`、饱和曲线 `ps(T)/dpsdT(T)/Ts(p)`（照抄算例在用的 IAPWS95 牛顿，不是 IF97 闭式）、湿相代数修正 `rho=rho_g/(1-w)`、`S=S_g-wL/Ts`、`L=Cp_g(T-Ts)+dpsdT·Ts/rho_g`、以及 `correct()` 里的 psi 有限差分，做成 5 个 C 入口的 `libwsgpu.so`。

54,144 个真实单元逐点对账：

| 量 | 最大相对误差 |
|---|---|
| Cp | 8.8e-16 |
| T = TH(h,p) | 6.9e-16 |
| Tsat | 3.4e-16 |
| L | 9.1e-15 |
| S | 1.2e-15 |
| rho | 1.4e-5（中位）/ 3.4e-4（最大）|

`rho` 那点残差不是公式差：它是压力循环里被滞后更新的量，不是 `(p,T,w)` 的瞬时函数。整步等价性（同二进制、同起点同步数）：串行 20 步 T/rho/muGas 逐位相同，p 相对差 3e-8；np=8 落盘再重建后 p/T/rho/mu/alpha 同样一致。

### 3. 判定规则：只看「每 rank 单元数」

收益不在「有没有卡」，在「每个进程分到多少单元」。同一个算例（54k）在 8 核上是 1.31×，在 30 核上只有 0.6~0.7×——30 个 rank 各建一个 CUDA 上下文，每步 4 趟同步、每趟 30 个进程排队，省下的物性时间全被上下文切换吃掉。

| 单元/rank | 配置 | CPU | GPU | 加速 |
|---|---|---|---|---|
| 154,857 | 串行 | 174.18 s | 93.03 s | **1.87×** |
| 19,357 | np=8，155k | 24.95 s | 18.49 s | **1.35×** |
| 6,768 | np=8，54k | 23.53 s | 17.77 s | **1.31×** |
| 1,804 | np=30，54k | 30~46 s | 33~57 s | 无稳定收益 |

**≥62k 稳定获益，5k–9k 小幅正收益，3k 以下亏损**。默认阈值 5000 单元/rank。

### 构建与运行

```bash
# 编 GPU 后端（H200 是 sm_90；不要开 fast-math，逐位对齐靠它）
cd openfoam/gpu && nvcc -O3 -arch=sm_90 -cubin kern.cu -o kern.cubin

# 把钩子打进源码树（幂等）
python3 gpu_patch.py ~/ws/wetSteamFoam

# 编求解器
cd ~/ws/wetSteamFoam && ./Allwmake
```

```bash
bash wsgpu_check.sh <caseDir>                    # 先看规模，给出建议
WSGPU=1 mpirun -np 8 wetSteamFoamGPU -parallel   # 每 rank 各自算
WSGPU=2 mpirun -np 8 wetSteamFoamGPU -parallel   # rank0 代算 + 广播
WSGPU=auto mpirun -np 8 wetSteamFoamGPU -parallel
```

`WSGPU`：不设 / `0` = 纯 CPU，`1` = 每 rank GPU，`2` = 主进程代算，`auto` = 按 `WSGPU_MINCELLS`（默认 5000）逐 rank 判定。启动第一行会打印走了哪条路：

```
wetSteamSystem: WSGPU=auto -> GPU(per-rank)  (6162 cells/rank)
wetSteamSystem: WSGPU=auto -> CPU  (1056 cells/rank)
```

---

## 二、Python 显式分支

33k 单元、起点 163 ms/步（`hem_solver2.py`），终点 0.980 ms/步（`hem_solver8.py`，64 核），累计 **166×**，末态 945 步 md5 逐位不变。

三个关键结论：

1. **32 核 → 64 核 1.37×，零代码改动**。之前所有计时都绑在 node1 的 32 个核，node0 的那 32 个一直空着。
2. **NUMA first-touch 无效**。64 核只拿到 68.4% 效率，怀疑跨 socket 远端访问（74% 内存确实落在 node0），做了显式并行 first-touch 后速度一点没变、分布反而更偏——**那 31% 不是 DRAM 延迟**，于是直接砍掉原计划里最贵的双 socket 域分解（省 2–3 天）。
3. **GPU 版（`hemfast_gpu.py`）数值可信、性能未标定**。945 步后 rho maxrel 2.3e-4、p 2.0e-4、T 1.5e-5、V 完全一致，属 1 ulp 经混沌放大；但当时 GPU 被别的任务占 92% SM，实测 8.1 ms/步全是排队，至今没有干净窗口重测。

被实测否掉的方向（都写进了 `docs/python-hem.md`）：网格换 binary 格式（单算例净亏 0.43 s，回本点 12 次读取）、CSR 缓存 `.npz`（省 0.09 s）、划完网格不写文件（省的是最便宜的一半）、AMR（dt 反而更小，正解是 local time stepping）。

---

## 三、单卡全 GPU PoC（`gpu-poc/`）

`openfoam/gpu/` 只把「逐单元物性刷新」搬到 GPU（宿主循环仍在 CPU）；`gpu-poc/` 是下一步：把 **整条 PIMPLE 外迭代**做成设备常驻（网格读入 → FV 算子 + LDU 装配 → SpMV/symGS/PBiCGStab+DILU → 湿蒸汽物性/凝结 → k-ω SST 湍流 → 边界与 PIMPLE 外循环），在真实 35,200 单元单域网格上与 OpenFOAM-7 CPU 参考逐层对照、分段计时，按规划文档的 M0/M1 门禁判定（M1：≤30 ms/外迭代立项，>100 ms 放弃）。

- 数据模型与接口：`gpu-poc/include/wsfv.h`、`wsthermo.h`、`wsturb.h`，口径逐条对照 OpenFOAM-7 源码（`makeWeights/makeDeltaCoeffs`、非正交修正、`linearUpwind`、`cellLimitedGrad`、`fvMatrix::relax`、`smoothSolver` 等），S1 探针把 CPU 侧几何/初态场/算子/矩阵/求解结果全部 dump 成 float64 裸二进制做逐元素对账（算子与矩阵目标 ≤1e-10）。
- 报告：`gpu-poc/docs/PoC_M1.md`（集成与计时）、`num_ladder.md`（数值阶梯）、`time_ledger.md`（分段计时账本）、`status_onepage.md`（2026-12-28 验收现状单页）、`S1_refdump.md` / `S3_fvops.md` / `S4_ldu.md` / `S5_thermo.md`、`wetSteamFoam-GPU求解器规划.md`（M0–M4 规划与门禁）。
- 验收：`gpu-poc/tools/run_accept.sh <tag>` → `accept_metrics.py` 固定 golden 末态映射，把 `w` 阈值/跳变双稳格（ext15：2678 格 / 0.2029% 体积）单列，只看主统计 relL2/p50/p95/p99、湿/干单元数、凝结水量与质量/能量守恒残差，不以单点 maxRel 或近似反推驱动修改。
- 现状（2026-12-28，ext15，t=0.0019617331，1 步 4 outer）：主统计 relL2 — p 1.46e-4、T 2.86e-4、rho 1.18e-4、U 5.44e-4、he 7.48e-5、k 3.50e-4、w 3.15e-3、psi_wet 4.31e-4、mu 1.00e-3、alpha 8.28e-4、omega 1.16e-2（94.3% 来自 cell 4912 单点，只记录不驱动修改）；湿/干分支不一致 1 cell（属双稳格）；凝结量 relDiff 3.67e-4；质量 relDiff 2.5e-11，质量守恒残差 ours 1.6e-13 vs golden 4.7e-11。**M1 维持 HOLD**：20 步口径（1 步 20 outer vs 20 步×4 outer）与多步 golden 待拍板，数值核对优先、计时结论后置。
- 不含：golden dump 与网格（约 1 GB 二进制，由 `gpu-poc/refdump/` 探针在冻结副本上自行生成）、编译产物。

---

## 状态

| 分支 | 状态 |
|---|---|
| OF7 + GPU | 完成。已嵌进求解器并逐位验收；三个快照 v0（每 rank）/ v2（主进程代算）/ v3（auto） |
| v2412（CPU） | 编译零错误，串行实跑到 `Time = 1`，物理链路通；`mpirun -np 32` 未实测 |
| v2412 + GPU | 移植中。`kern.cu` / `libwsgpu.so` 与版本无关可直接复用；要重打的是 `wetSteamSystem.C` 的宿主钩子（两棵树这个文件有 90 行差异）和 `Make/options` 三行 |
| Python 显式（64 核） | 生产可用，`hem_solver8.py` |
| Python 显式（GPU） | 跑通、数值可信，缺干净窗口的性能标定 |

跑通 ≠ 正确：v2412 的 `hePsiThermo` 与物性调用和 7 有差异，接上 GPU 后必须重做一轮 `WSGPU=0 vs 1` 的逐场比对，不能拿 1912 的结论套过去。

---

## 已知边界

- **不要指望 GPU 救线性求解**。symGaussSeidel 每步 400+ 次扫描、每次 halo 交换，只占 12–20%，替换成 AmgX 或多色块 Jacobi 的收益上限不够。
- **不要为 GPU 换掉隐式稳态推进**。显式版能全程常驻显存，但 TVR 激波收敛会更难。
- **30 核想吃 GPU，只有换架构**：整求解器常驻 GPU、每步只做一次 halo 交换。调通信是无效功——每 rank 1805 单元、100 KB 数据，瓶颈不是带宽。
- 阈值是在**单机、共享 GPU、机器 load 100~150** 条件下量的。独占整机时阈值会低一些；GPU 被别人占满时，串行也可能反而更慢（见过 8 ms/步的排队）。
