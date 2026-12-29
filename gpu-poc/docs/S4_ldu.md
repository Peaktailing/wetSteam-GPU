# S4 LDU 线性求解器 + SpMV 微基准模块

## 1. 任务归属与文件

wetSteamFoam 单卡 GPU 移植（H200 NVL, sm_90, CUDA 12.8，无 cmake）。S4 负责 OF7 口径的 LDU 线性求解器（symGaussSeidel 光滑器、PBiCGStab + DILU 预条件）、LDU→CSR 镜像，以及 SpMV / 面环 gather 吞吐微基准。归属文件：

| 文件 | 内容 |
|---|---|
| `src/ldu_internal.h` | S4 内部寻址结构 `LduAddr`（owner/neighbour 分组面序、losort 序）与全部 kernel launcher 声明（不对外） |
| `src/ldu_kernels.cu` | 设备 kernel：SpMV（对角/面原子散射/行 gather）、GS 前向/后向、DILU 前代回代、残差/sumA/normFactor/L1/dot 归约、向量算子、跨步 gather/scatter |
| `src/ldu.cpp` | host 编排：地址构建、`spmvLdu`、`solveSmoothSymGS`、`solvePBiCGStabDILU`、`solveSmoothSymGSV`、`lduToCsr`、求解后 psiBnd 刷新 |
| `tests/test_ldu.cpp` | 合成链矩阵 known-solution 自测 + S1 dump 对照预留（按 `ref/dump_step1` 是否存在守卫） |
| `tests/bench_spmv.cu` | cuSPARSE CSR ALG1/ALG2、自写行 gather、自写面原子散射、面环 gather 代理；warmup 20 / 200 次 cudaEvent 计时，双口径带宽 |

并行边界：S2（`src/meshio.cpp`）网格/场 I/O；S3（`src/fv*.cu`）算子与装配；S5（`src/thermo.cu`）物性。S4 不耦合他人内部实现。

## 2. 编译与运行

规范入口（待 S6 在途 `src/turb.cu` 修复后可用）：

```bash
cd ~/ws/wsGpu
bash build.sh test_ldu        # 合成矩阵自测
bash build.sh bench_spmv     # SpMV / gather 微基准
```

当前服务器上 `src/turb.cu` 编译未过（其他模块在途），`build.sh` 会在该文件 `exit 1`。S4 验证使用最小对象集手工脚本 `~/ws/build_s4.sh`（仅编 gpu_util / meshio / ldu / ldu_kernels + 目标测试，跳过 turb/fv）：

```bash
bash ~/ws/build_s4.sh test_ldu
bash ~/ws/build_s4.sh bench_spmv
```

vm 本机无 CUDA 工具链；编译与运行只能在服务器（hpc-rhel.example）完成。

## 3. 接口契约对齐（主 agent 12-23 口径）

### 3.1 矩阵已自足，不再处理 boundaryCoeffs

S3 装配函数（`fvmDdt/fvmDiv*/fvmLaplacianCorrected/relaxMatrix`）已把 OF7 边界贡献折进 LDU 的 `diag`（internalCoeffs）与 `source`（boundaryCoeffs）。求解器只解 `A ψ = source`，`diag/upper/lower/source` 直接可用，内部不含 boundaryCoeffs 接口耦合逻辑。`relaxMatrix` 的“D+sumOff 修正 source”口径由 S3 完成。

### 3.2 网格事实与 cyclic 处理

冻结算例：35,200 cells、69,770 internal faces、141,430 faces、71,662 points、13 patches；cyclicMinus/cyclicPlus 各 35,200 面（2.5° 薄楔形 1 cell 厚、绕 x 轴周向周期）。为不改数据模型，cyclic 不做隐式耦合：driver 把 cyclic 当“滞后耦合 Dirichlet”，每次算子调用前刷新 `f.b` 并置 `BC_FIXED_VALUE`，边界贡献按固定值折进 diag/source。因此 S4 的 LDU 矩阵只有 69,770 条非对角，无接口/耦合逻辑。symGS 扫掠在内部面上按 OF7 单元序做前向 + 后向。

### 3.3 psiBnd 刷新语义

` solveSmoothSymGS / solvePBiCGStabDILU` 结束后刷新 psiBnd：

- `BC_ZERO_GRADIENT / BC_SYMMETRY`（symmetryPlane / symmetry）：`psiBnd = psiCell[faceCell]`；
- 其余（fixedValue / calculated / inletOutlet / cyclic 滞后 Dirichlet 等）：保留 driver 给的 `f.b`（边界贡献已折进矩阵，f.b 即边界值）。

实现按 `Mesh.patches` 的 patch 类型字符串匹配（symmetryPlane/symmetry/zeroGradient）；Cyclic 面保留 f.b。

### 3.4 OF7 求解器细节口径

逐条对照服务器 OF7 源码（`~/OpenFOAM/OpenFOAM-7/src/OpenFOAM/matrices/lduMatrix/`）：

- **symGaussSeidelSmoother.C**：一个 sweep = 前向 cell 0→nCells-1 + 后向 nCells-1→0；`bPrime` 先拷 `source`，前向/后向公式相同：`psii = bPrime[c] − Σ upper·ψ[nb]`，`psii /= diag[c]`，再把 `bPrime[nb] −= lower·psii` 回写。`bPrime` 在前向→后向同一 sweep 内保持连续。
- **smoothSolver.C**：先算 `Aψ`、normFactor、初始残差；`minIter_>0 || !checkConvergence` 时进入 do-while：`smoother->smooth(ψ, source, nSweeps)` 后重算残差；终止条件 `(nIterations += nSweeps) < maxIter && !converged || nIterations < minIter`。
- **PBiCGStab.C**：`r = source − Aψ`；`r0 = r`；每轮 `r0r0 = dot(r0, r)`；首轮 `p = r`，否则 `β = (r0r0/r0r0old)(α/ω)`，`p = r + β(p − ω·AyA)`；`y = M⁻¹p`；`AyA = A·y`；`r0AyA = dot(r0, AyA)`；`α = r0r0/r0AyA`；`s = r − α·AyA`；以 `‖s‖₁/normF` 判收敛，收敛则 `ψ += α·y`；否则 `z = M⁻¹s`，`t = A·z`，`tAtA = dot(t,t)`，`ω = dot(t,s)/tAtA`；`ψ += α·y + ω·z`；`r = s − ω·t`。
- **DILUPreconditioner.C**：`calcReciprocalD` 自然面序 `rD[neigh] −= upper·lower/rD[owner]` 后取倒数；precondition 先 `w[i] = rD[i]·r[i]`，losort 序前代 `w[neigh] −= rD[neigh]·lower·w[owner]`，自然序回代 `w[owner] −= rD[owner]·upper·w[neigh]`。
- **normFactor**（`lduMatrixSolver.C`）：`sumA = diag + offdiag`；`tmpField = sumA · gAverage(ψ)`；`normFactor = gSum(|Aψ − tmpField| + |source − tmpField|) + small_`（`small_ = 1e-20`，`SolverPerformance.H`）。
- **收敛判据**（`SolverPerformance.C::checkConvergence`）：`finalRes < tolerance` 或（`relTol > small_` 且 `finalRes < relTol·initRes`）。

### 3.5 寻址约定

与 OF7 `lduAddressing` 对齐：`lowerAddr() = owner`（`Mesh.owner[f]`），`upperAddr() = neighbour`（`Mesh.neighbour[f]`）；`upper[f]` 乘 owner 行的 `ψ[neighbour]`，`lower[f]` 乘 neighbour 行的 `ψ[owner]`。SpMV：`y[owner] += upper·x[nb]`；`y[nb] += lower·x[o]`。

## 4. 实现清单

### 4.1 host 编排（`src/ldu.cpp`）

| 函数 | 说明 |
|---|---|
| `lduBuildAddr / lduFreeAddr` | 构建 owner 分组面序（`ownStart/ownList`）与 neighbour 分组 losort 序，设备驻留 |
| `spmvLdu` | `y = diag·x + 面散射`（对角 kernel + 面原子 kernel） |
| `solveSmoothSymGS` | 标量 smoothSolver + symGaussSeidel；内部 `smoothSymGSScalar` 完成 normFactor、初始残差、nSweeps 前向+后向、收敛判据 |
| `solvePBiCGStabDILU` | PBiCGStab 外迭代 + DILU 预条件；r0/r/p/y/AyA/s/z/t/rD 等设备缓冲；收敛判据照 OF7 |
| `solveSmoothSymGSV` | 向量变体：三分量交错存储，逐分量去交错、标量求解、回写；边界按分量刷新 |
| `lduToCsr` | 宿主侧构建 CSR（对角先行，再上/下三角），含重复 cell 对检查（`unordered_set`，告警 stderr） |
| `refreshPsiBnd` | 见 3.3；零梯度/对称面刷新为 ψ_cell，其余保留 f.b |

### 4.2 设备 kernel（`src/ldu_kernels.cu`）

| Launcher | Kernel | 说明 |
|---|---|---|
| `kSpmvDiag` | `spmvDiagKernel` | `y[i] = diag[i]·x[i]` |
| `kSpmvFaceAtomic` | `spmvFaceAtomicKernel` | 面并行 `atomicAdd`：`y[o] += upper·x[nb]`，`y[nb] += lower·x[o]` |
| `kSpmvRowCsr` | `spmvRowCsrKernel` | CSR 行 gather：`y[i] = Σ vals[k]·x[colIdx[k]]` |
| `kGsForward` | `gsForwardKernel` | 严格 OF 单元序前向扫掠（单线程，保证顺序） |
| `kGsBackward` | `gsBackwardKernel` | 严格 OF 单元序后向扫掠（单线程） |
| `kDiluPrecond` | `diluPrecondKernel` | DILU 前代（losort）+ 回代（自然序）；rD 预计算倒数 |
| `kResidual` | `residDiagKernel` + `residFaceAtomicKernel` | `r = source − Aψ`（对角部分 + 面散射） |
| `kSumA` | `sumAKernel` | `sumA[i] = diag[i] + 本行/本列 offdiag` |
| `lduNormFactor` | `normFactorKernel` | 3.4 口径 normFactor；`gAverage(ψ)` 由宿主归约 |
| `lduNorm1` / `kDot` | `norm1Kernel` / `dotKernel` | L1 范数 / 点积，块归约 + atomicAdd |
| `kCopy / kAxpy / kAxpby / kSub` | 同名 kernel | 向量拷贝 / `y+=αx` / `y=αx+βy` / `r=a−b` |
| `kGatherStride / kScatterStride` | 同名 kernel | 交错阵列单分量去交错 / 回填（stride=3） |

串行段（GS 前向/后向、DILU 前代回代）用单线程 kernel 严格复现 OF 单元/面序；35.2k cells 规模下顺序依赖无法并行，吞吐在 bench 中单独观察。

## 5. 合成矩阵自测结果（test_ldu）

6 单元链：`diag=4`，offdiag=`-1`，解 `x[i] = sin(i·0.7)+0.3`，右端 `source = A·x`（host 参考 SpMV）。零初值。阈值 `tol=1e-10`。

| 检查项 | 结果 |
|---|---|
| SpMV vs host 参考 | maxAbs 4.441e-16，maxRel 1.625e-16 |
| PBiCGStab+DILU | iters=1，initRes=1.000e+00，finalRes=2.750e-16；maxAbs(x)=4.441e-16，maxRel(x)=3.818e-16 |
| symGS（nSweeps=1，maxIter=1000） | iters=10，finalRes=9.185e-11；maxAbs(x)=1.115e-10，maxRel(x)=9.940e-10 |
| symGS 1-sweep 与 host 串行 GS 奇偶 | maxAbs=0.000e+00（位级一致） |
| symGS-vector（三分量） | finalRes=9.185e-11；maxAbs(x)=1.115e-10，maxRel(x)=9.940e-10 |
| CSR 镜像 | nnz=16（= nCells + 2·nFaces = 6+10），rows=6；行和 maxAbs=0.000e+00 |

说明：symGS 为光滑器，10 轮后残差 9.2e-11（归一化），解偏差 1.1e-10，满足 tol=1e-10 口径；PBiCGStab+DILU 单轮收敛到机器精度。

## 6. SpMV / 面环 gather 微基准（bench_spmv）

### 6.1 算例规模（从 ref/case polyMesh 解析）

| 量 | 值 |
|---|---|
| nCells | 35,200 |
| nInternalFaces | 69,770 |
| nFaces | 141,430 |
| CSR nnz | 174,740（= 35,200 + 2·69,770） |
| bytes/SpMV（full 口径） | 2,800,884 B（vals·8 + colIdx·4 + rowPtr·4 + x·8 + y·8） |
| bytes/SpMV（task 口径） | 2,242,720 B（nnz·8 + 3·nCells·8） |

### 6.2 三轮计时中位数（H200 NVL, sm_90, CUDA 12.8）

warmup 20、200 次 cudaEvent；下表为 3 轮中位数（单轮噪声约 ±5%）。

| 方法 | µs/SpMV | ns/face | GB/s（full） | GB/s（task） |
|---|---:|---:|---:|---:|
| cuSPARSE CSR ALG1 | 15.96 | 0.2 | 175.47 | 140.51 |
| cuSPARSE CSR ALG2 | 21.01 | 0.3 | 133.34 | 106.77 |
| 自写行-CSR gather | 7.83 | 0.1 | 357.76 | 286.46 |
| 自写面原子散射（atomicAdd double） | 10.58 | 0.2 | 263.51 | 210.99 |
| 面环 gather 代理 | 10.58 | 0.2 | 264.67 | 264.67 |

正确性核对：cuSPARSE ALG1 与自写行-CSR 结果 maxAbs = 1.776e-15（三轮一致）。

### 6.3 外迭代耗时折算

按单次外迭代 SpMV 次数折算（µs × 次数 / 1000）：

| 内核基准 | 40 SpMV | 60 SpMV |
|---|---:|---:|
| cuSPARSE ALG2 | 0.84 ms | 1.26 ms |
| 自写行-CSR SpMV | 0.31 ms | 0.46 ms |

### 6.4 口径备注

- 面原子散射基准每次先 `cudaMemset(y,0)` 再叠加 upper/lower，**不含对角项**；其带宽口径与 CSR SpMV 不完全等价，表中 full/task 按面算子访问量计。
- 面环 gather 代理：每面读 owner/neighbour 场 + weight，散射累加到两胞；对应 `fvc::div(phi)` / 面插值的间接访存代理。
- 自写行-CSR 在 35.2k 胞规模下高于 cuSPARSE 两算法；问题规模小、行内平均 ~5 非零，cuSPARSE 通用内核有固定开销。M1 风险点（面基间接访存）数据：面环 gather 约 265 GB/s，面原子散射约 211 GB/s（task 口径），均未打满 H200 显存带宽，间接访存未成为瓶颈。

## 7. 与 OF7 的差异 / 未移植项

| 项 | 现状 | 说明 |
|---|---|---|
| `minIter` | 固定 0 | `wsfv.h` `SolveCtrl` 未暴露 `minIter` 字段；OF 默认 0。如需非零 minIter，须先改 `wsfv.h`（主 agent 签名）。 |
| `checkSingularity` | 未移植 | OF 在 `r0r0`、`omega`、`wApT` 接近零时判奇异退出；S4 仅做分母保护（`kVSmall=1e-30`），未做显式奇异检测。 |
| 归约归约方式 | 块归约 + atomicAdd | 与 OF gSum 数值口径一致；多次原子加顺序差异在 double 精度内（自测误差 ~1e-16）。 |
| GS / DILU 串行段 | 单线程 kernel | 严格复现 OF 单元/面序；未做并行重排（如 echelon/着色）。当前规模顺序耗时见 bench。 |
| normFactor 简写口径 | 按源码公式实现 | 主 agent 口述的“`1/2·gSum(|Aψ|+|source|)`”是收敛时的等价简写；实现严格按 `lduMatrixSolver.C` 源码公式（sumA·avg(ψ) 基准）。两者在收敛态等价，中间迭代步不同。 |
| 并行接口 | 无 | cyclic 按滞后 Dirichlet 处理（见 3.2）；无 processor coupling / interfaceBouCoeffs 逻辑。 |

## 8. 未解决点 / 阻塞

1. **S1 矩阵 dump 已就绪，对照待 S2 加载修复后回跑**：`ref/dump_step1/` 共 320 文件，矩阵分量与金解均已产出。对照 tag：`pEqn_c1_n0`（PBiCGStab+DILU 与 symGS 各一次，金解 `pEqn_c1_n0_p.c`）、`rhoEqn`（symGS，金解 `rho_after_rhoEqn.c`）；SpMV 对照 `<tag>_Apsi.c`，缺则跳过。`test_ldu.cpp` 的 S1 段已按文件存在性守卫。
2. **meshio 阻塞 S1 加载（S2 在途）**：当前服务器 `src/meshio.cpp` 在标量边界面值大小校验处失败（`scalar boundary value size mismatch on motive_inlet`，meshio.cpp:564）；此前边界字典解析还存在把 FoamFile 头字典键误当 patch 的问题（`expected '{' in patch`）。属 S2 问题，S4 未改动 meshio。注意 `WS_CHECK` 用 `std::_Exit(1)` 硬退出，try/catch 无法拦截：`loadMesh` 失败时 S1 段会直接终止进程（stdout 缓冲一并丢弃），合成矩阵自测在 S1 段之前已跑完。S2 修复后回跑 `./bin/test_ldu` 即可补 S1 对照（owner/neighbour 可由 dump 的 `owner.allf`/`neighbour.f` 复核）。
3. **规范 build.sh 依赖**：`build.sh` 收集全部 LIB_SRCS，当前 `src/turb.cu`（S6 在途）编译未过，会阻塞 `bash build.sh test_ldu/bench_spmv`。S4 验证走 `~/ws/build_s4.sh` 最小对象集；turb 修复后规范入口即可用。
4. **cuSPARSE API 版本**：bench 按 CUDA 12.8 头文件使用 `cusparseCreateCsr`（双 index 类型 + base + valueType）、`cusparseSpMV_bufferSize`、`cusparseCreateConstDnVec / cusparseCreateDnVec`、`cusparseDestroySpMat / cusparseDestroyDnVec`；旧版 cuSPARSE 旧接口（`cusparseCreateMatDescr` 等）未兼容。
5. **DILU rD 宿主构建**：`calcReciprocalD` 在宿主串行完成后上传；35.2k 胞规模开销可忽略，未做设备端并行分解。

## 9. 改动文件清单

| 文件 | 状态 |
|---|---|
| `src/ldu.cpp` | 新增：host 编排与公共 API |
| `src/ldu_kernels.cu` | 新增：device kernel 与 launcher |
| `src/ldu_internal.h` | 新增：内部寻址与 launcher 声明 |
| `tests/test_ldu.cpp` | 新增：合成矩阵自测 + S1 dump 对照预留 |
| `tests/bench_spmv.cu` | 新增：SpMV / gather 微基准 |
