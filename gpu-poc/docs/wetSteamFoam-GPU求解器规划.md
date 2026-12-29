# wetSteamFoam 全 GPU 求解器：规划

2026-12-23。基线算例：`case_TVR_v9_open_D492_sst`（35,200 六面体单元，13 个 patch，4 层 PIMPLE 外迭代）。
服务器 `hpc-rhel.example`（hpc-node，RHEL 9.4，128 核，H200 NVL 143 GB）。

## 一、结论

1. 最贵的一块已经有 GPU 版。逐单元物性链（IF97 物性、h→T 反解、平衡态 psi 有限差分、液相混合）在 `~/ws/gpuThermo/kern.cu` 里已经写成 CUDA，H200 上实测 303 M 单元/s（3.3 ns/单元），与 CPU 场值几乎逐位一致。要做的是按 12-16 版源码对齐三处口径，不是重写。
2. 真正要新写的是 OpenFOAM 那一层：有限体积离散算子、矩阵装配、线性求解、13 个 patch 的边界条件、SST k-ω、Wilson 闭合、PIMPLE 驱动循环。公式全部可从 OF7 源码逐行对照，难度在核对不在推导。
3. 机器现在 128 核满载（两个生产算例各 64 进程），GPU 空闲（用 52.9 GB / 143 GB，利用率 0%）。工具链齐：nvcc 12.8、gcc 11.4、cuSPARSE。缺 cmake、AmgX、perf（有 gprof）。
4. 先做 2 天的 PoC，用实测判据决定要不要继续：GPU 单外迭代 ≤30 ms 立项，>100 ms 放弃。

## 二、现状核查（实测）

| 项 | 实测值 |
|---|---|
| 网格 | 35,200 cells（全六面体），内部面 69,770，总面 141,430 |
| 网格质量 | 非正交 max 64.2 / 平均 4.6；最大长宽比 259.8；最大偏斜 1.85 |
| patch | 13 个：motive_inlet(40)、suction_inlet(24)、outlet(76)、7 个壁面、axis_rod(symmetryPlane)、cyclicMinus/Plus |
| 时间推进 | dt 固定 1e-7（maxDeltaT 限制），maxCo 0.3，每步 4 个 PIMPLE 外迭代 × 2 次压力修正 × 1 次非正交修正 |
| 当前进度 | 10,893 步，t = 1.084 ms，ClockTime 4,522 s → 0.415 s/步，约 104 ms/外迭代（64 核 wall） |
| 核时口径 | 0.415 s × 64 = 26.6 核秒/步 → 6.6 核秒/外迭代 → 188 µs/单元/外迭代 |
| 已有写出 | `processor*/0.00099788464`（第 10,000 步），可重构出一份发展了的场当基准输入 |
| GPU | H200 NVL，52,961 MiB 已用（两个 python 进程），90 GB 空闲，利用率 0% |
| 求解器 | `/home/hpcuser/bin_wf/wetSteamFoam03`（Dec 16 12:29，964,984 B），源码 `~/ws/wetSteamFoam`，未链接任何 GPU 库 |
| 已有 GPU 物性层 | `~/ws/gpuThermo/{kern.cu 44.9 KB, wsgpu.h, libwsgpu.so}`，接口 `wsgpu_calc / wsgpu_patch / wsgpu_psi / wsgpu_hem / wsgpu_mix / wsgpu_props / wsgpu_invertT` |
| 已有 GPU 求解器树 | `~/ws/wetSteamFoamGPU`（Dec 2 编）、`~/ws/wetSteamFoam2412GPU`；与现行树只差 `wetSteamSystem.C` 的 WSGPU 块、`createFields.H` 的 4 个参考场、`Make/options` 三行 |

## 三、需要的东西

### 3.1 数据与基准

| 东西 | 用途 | 怎么来 |
|---|---|---|
| 冻结算例副本 | 全部对照的输入，避开正在跑的生产算例 | `cp -r` 现有 case（120 MB）到 `~/ws/wsGpu/ref/`，只读不动原件 |
| 单份发展了的场 | golden 输入（w>0、流场已发展，比 0/ 初场有代表性） | 在冻结副本里 `reconstructPar -latestTime`（t≈0.998 ms） |
| CPU 参考运行 | 逐步对照的基准 | 在冻结副本上用 `wetSteamFoam03` 跑固定 dt 的若干步，逐阶段导出中间量 |
| refdump 探针程序 | 导出 OF 的算子级中间结果（`fvc::grad(p)`、`fvc::interpolate(rho)`、UEqn 的 diag/upper/lower/source、pEqn 矩阵、phiHbyA 等） | 从 `~/ws/wetSteamFoam` 复制一份源码加导出代码，独立编译，不碰生产二进制 |
| 时间剖析 | 知道物性、装配、求解各占多少，决定优化优先级 | 冻结副本上跑 20 步，用 gprof（`-pg` 重编）或分段计时 |

### 3.2 可以直接复用的

| 东西 | 状态 | 还要做什么 |
|---|---|---|
| IF97 物性、T 反解、混合、psi 的 CUDA 内核 | 已写好，逐位一致 | 按 12-16 版对齐三处口径（见第五节） |
| `WSGPU` 分流框架（按 rank 单元数判是否上卡） | 已写好 | 全 GPU 版里不再需要（单卡无 MPI） |
| 网格与场的对照脚本 | 12 月初写过一批 | 改成读新程序的输出格式 |

### 3.3 必须新写的

| 模块 | 内容 | 难度 |
|---|---|---|
| 网格/场装载器 | 读 polyMesh（points/faces/owner/neighbour/boundary）与场文件，转 device SoA；预计算 Sf、magSf、面权重、deltaCoeffs、非正交修正系数、单元体积与中心、面中心 | 低 |
| 离散算子内核 | 面插值 linear；`linearUpwind` + `limitedGauss` 梯度限制；Green-Gauss 梯度 + `cellLimited`；`laplacian` 正交部 + 非正交修正；Euler `ddt`（隐式/显式）；`flux`、`A()/H()`、`rAU` | 中 |
| 矩阵装配 | `diag[nCells]`、`upper/lower[nFaces]`、`source[nCells]`；面到单元的 scatter-add（原子加或按 owner 排序 gather） | 中 |
| 线性求解 | SpMV；BiCGStab + 预条件（Jacobi / ILU0 / 图着色 GS）；标量方程的 smoothSolver 替代方案 | 中 |
| 边界条件 | p：`fixedValue`/`totalPressure`(γ=1)/`zeroGradient`/`symmetryPlane`/`cyclic`；U：`pressureInletVelocity`/`pressureInletOutletVelocity`/`noSlip`/`symmetryPlane`/`cyclic`；T、w：`fixedValue`/`inletOutlet`/`zeroGradient`；k、ω、nut、alphat：`kqRWallFunction`/`omegaWallFunction`/`nutkWallFunction`/`compressible::alphatWallFunction`(Prt 0.85)/`inletOutlet`/`calculated` | 中（杂） |
| 湍流 | k-ω SST（含壁面函数配套）、wallDist（静态网格离线算一次上传） | 中 |
| 湿蒸汽闭合 | `wetSteamSystem::correct()`（含平衡态 psi 有限差分）、`L()`、`TSat()`、Wilson 凝结、`w` 输运方程 | 中 |
| PIMPLE 驱动 | `rhoEqn`、`UEqn`、`EEqn`、`pEqn`（transonic 分支、pMin/pMax、relax、constrainHbyA、constrainPressure、correctPhi、`correctRho(psi*p−psip0)`）、时间步自适应与 Co 数归约 | 中偏高 |
| 输出 | 场写回（foam 或 VTK），供对照与后处理 | 低 |

### 3.4 验证脚手架（最关键，决定工期）

四层对照，每层不过不进下一层：

1. 单算子：同一输入场，OF 算一份、GPU 算一份，差 ≤1e-12；
2. 矩阵：diag/upper/lower/source 逐元素比；
3. 单外迭代：U、h、p、w、phi 的差；
4. 整步与长跑：20 步不发散，物理量（μ、动力汽/抽汽/出口流量）一致。

外加一条命令跑完全部对照并出报告的回归脚本。

### 3.5 环境缺口

| 缺 | 影响 | 处理 |
|---|---|---|
| cmake | 不影响，用 Makefile 或直接 nvcc | 自己写构建脚本 |
| AmgX | 线性求解只能手写 | p 方程每次只 1–3 次迭代，手写 BiCGStab 足够 |
| perf | 剖析只能用 gprof | `-pg` 重编一份副本 |

## 四、里程碑与门禁

| 阶段 | 内容 | 产出 | 门禁 | 时间（串行） |
|---|---|---|---|---|
| M0 | 冻结算例 + 重构 golden 场 + refdump 探针 + 20 步剖析 + nvcc/sm_90 与 cuSPARSE 跑通 + 目录骨架与接口约定 | 基准数据、剖析表、可编译骨架 | 剖析表出得来；golden 场能用 CPU 复现 | 0.5 天 |
| M1 | PoC：真实 35k 网格上一个完整外迭代（装配 + 求解 + 物性 + BC）搬上卡，分段计时 | ms/外迭代实测 | ≤30 ms 立项；>100 ms 放弃 | 1–2 天 |
| M2 | 四层对照逐层打通到单外迭代与 20 步 | 对照报告 | 单外迭代各场差 ≤1e-10；20 步不发散 | 3–5 天 |
| M3 | 完整求解器（BC 全族、SST、Wilson、w 输运、PIMPLE 全循环、输出） | 能跑 20 ms 物理时间的 GPU 求解器 | 跑完 20 ms 不崩，抽汽方向与 CPU 一致 | 1–2 周 |
| M4 | 物理验证与文档 | 与 CPU 算例的对比报告 + 使用说明（含 GPU/CPU 开关条件） | μ 与三个流量与 CPU 差在可解释范围 | 3–5 天 |

串行合计约 3–4 周。多 agent 分工（1 主 + 2–3 子）主要压 M1/M3 的"写内核、抄公式、写单测"，M2 的集成与数值核对必须串行，GPU 计时也必须独占设备跑。

## 五、开工前必须纠正的三个口径

1. CPU 基线是 64 核 wall（104 ms/外迭代），不是单核。折成核时是 6.6 核秒/外迭代、188 µs/单元/外迭代，比早前 54k 算例上测的 75–86 µs/单元/外迭代高约 2.2 倍（transonic 压力方程、2 次修正、非正交修正、SST、Wilson、平衡态 psi 每单元 8 次 IF97 求值）。后面所有提速倍数都按这个口径算，不再混用。
2. 已有 GPU 内核与 12-16 版 CPU 源码有三处口径差，必须先对齐再谈"逐位一致"：
   - `Tsat`：GPU 用 IF97 闭式，算例用 IAPWS95 牛顿反解，差约 1.1e-5（0.006 K）；
   - `k_eqpsi`：缺 CPU 版里的 `[psiG, 20·psiG]` 截断；
   - 混合修正：rho/S 的湿份修正在不同时期版本里口径不同，要按 12-16 版重核。
3. 提速预估要按扫场次数重算，而不是沿用旧文档的"10–30 ms/步"。按 303 M 单元/s 与每外迭代的扫场次数（算子约 10–20 趟，线性求解约 30–60 个 SpMV 等价趟，加上 150–300 次 kernel 启动），估计 5–20 ms/外迭代（中等置信），悲观情形（面基间接访存掉到 1/5 吞吐）30–100 ms。对应每步 20–80 ms，相对现在 0.415 s/步是 5–20×。

## 六、风险排序

1. 面基间接访存（owner/neighbour gather）吞吐 —— 唯一能否决整个方案的一项，M1 直接量出来；
2. 数值可归因性 —— 必须靠四层对照脚手架，不靠"流场对不上"猜；
3. 边界与耦合抄漏 —— `constrainHbyA`、`constrainPressure`、`correctPhi`、`correctRho`、`setField` 的 patch 拷贝这类顺手做的步骤最容易漏；
4. 双栈维护 —— CPU 版继续演进（现在还在改），GPU 版要定期对齐；
5. 规模锁定 —— 网格或 patch 变了要重新装载，写成可配置的装载器而不是硬编码。


1. **架构形态：先 offload 再搬独立。** 第一版在 OpenFOAM 进程内做 GPU offload（保留 OF 主机循环与边界条件，把算子、求解、物性换成 GPU 调用），用它把对照与验证脚手架搭起来、确认数值口径，之后逐步搬成不链接 OpenFOAM 的独立单卡程序。
2. **第一阶段范围：先做 M0 + M1，再慢慢铺开。** M1 门禁（≤30 ms/外迭代立项，>100 ms 放弃）不过就不进 M2。
3. **分工：1 主 + 4–5 子。** 子 agent 分领可切块的工作（数据基准、探针程序、编译链与微基准、算子内核、线性求解、验证脚本），主 agent 守接口约定、集成与数值核对。集成、核对、GPU 计时必须串行。
4. **CPU 计时基线后补。** 机器 128 核满载，先做 GPU 侧与对照脚手架，干净的 CPU wall 基线等机器空闲再补；此期间 CPU 侧只用少量核、只比数值不比时间。

对 M0 的相应调整：

- 时间剖析只跑 20 步、1–4 个核、用 CPU 时间口径，不追求干净 wall；
- 编译链验证里加一项 **SpMV 微基准**：用本算例的真实稀疏结构（35,200 行、69,770 条非零对的 CSR）跑 cuSPARSE SpMV，直接量出"面基间接访存"的吞吐，提前预判 M1 的最大风险；
- 所有产物落在服务器 `~/ws/wsGpu/`，文档与脚本同步到本地项目目录；不改动正在跑的两个生产算例与 `~/bin_wf/wetSteamFoam03`。
