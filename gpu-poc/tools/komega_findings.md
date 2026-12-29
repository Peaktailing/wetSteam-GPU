# k / omega 偏差分析（probe2 ours o3 vs 冻结 golden o4）

> 只读分析任务：未修改 `src/*.cu`、`include/*`、`docs/*`；本文为独立结论文件。
> 数据来源：服务器只读 `python3` 读取 `results/probe2/`、`ref/dump_perouter/`、`results/ctx1/`；
> 代码审计对照本地 `src/turb.cu`、`src/poc.cu`、`include/wsfv.h` 与知识库 OF7 源码
> `kOmegaSSTBase.C/H`、`omegaWallFunctionFvPatchScalarField.C`。
> 口径标注：**[已核实]** 直接由快照/文件比对得到；**[审计]** 代码逐项对照 OF7 得到；
> **[推断]** 证据不足、需下一轮诊断验证。

---

## 0. 数据口径与前提

- 网格 nCells=35200，nBnd=71660，nInternal=69770；13 个 patch：
  7 壁面（nozzle_wall/nozzle_out/chamber_wall/mix_wall/diff_wall/cav_wall/lip_wall）、
  2 cyclic（cyclicMinus/Plus）、1 symmetryPlane（axis_rod）、motive_inlet、suction_inlet、outlet。
- 对照快照：ours `o3_turb_*`（第 4 个 outer）vs golden `o4_*_after_turb`（golden 第 5 个 outer 快照）；
  fvSolution `nOuterCorrectors=4`，ours 4 个 outer，口径一致。
- **[已核实]** 初值（init k/omega/nut）ours 与 golden o0 在全部目标格一致；偏差是在 4 个 outer 推进中产生的。
- **[已核实]** 壁面距离 y：目标格 ours 与 golden o4 一致（5763/3520 等）；全场 maxAbs 1.12e-4（近壁邻层），
  y 不是这些大偏差的直接原因。
- **[已核实]** 求解器口径与 `system/fvSolution` 一致：k/omega smoothSolver/symGS，tol 1e-9、relTol 0.05、
  nSweeps 2；`(k|omega)Final` tol 1e-8；`relaxationFactors` 只松弛 U/e/h/w/p/rho，**k/omega 无松弛**，
  本地 `TURB_RELAX` 默认 a=1.0（relax no-op）与之一致。
- **[已核实]** 全场 k 最小值 5.691、omega 最小值 5.63e3，远离 `kMin=omegaMin=1e-10` 下限，
  `kBound` 钳制未参与这些格的偏差。
- **注意**：`results/ctx1/` 是 1224 旧跑的诊断快照，其 c_k/c_om/nut 与 probe2 不一致（流态不同），
  本次只复用其中与流态无关的拓扑/几何数据（g_cellC、b_bndFaceCell、b_bndPatch、b_wallPatch 等），
  不引用其 diag/source/中间场数值。probe2 未导出最终 GbyNu/S2/grad/diag/source 快照，
  涉及矩阵逐项贡献的结论均为 **[推断]**。

### 偏差分布概览 **[已核实]**

| 量 | rel>0.1 格数 | 位置特征 |
|---|---|---|
| k | 48 | 两簇内部剪切层带状区：5761–5767（x≈0.070–0.077, y≈0.009）、8487–8938（x≈0.102–0.110, y≈0.007–0.008）；仅 2 格邻壁 |
| omega | 1 | 仅 c3520（邻壁角点）；c1517 rel 0.073 次之 |

k 高偏差格 nut 相对误差与 k 近似 1:1，omega 相对误差 ≈0；omega 高偏差格集中在壁面角点附近。

---

## 1. 问题一：5763/5764 k 与 3520/1517 omega 的 ~40–45% 偏差根因排序

### 1.1 k 主带：c5763 / c5764（k -42.8% / -41.2%），同带共 48 格

**实测事实 [已核实]**

| 格 | 坐标 | y | k ours/gold | omega ours/gold | nut ours/gold | dU |
|---|---|---|---|---|---|---|
| 5763 | (0.072, 0.009) | 8.28e-3 | 53.32 / 93.13 | 1.455e5 / 1.449e5（+0.4%） | 3.66e-4 / 6.43e-4 | 0.44 m/s |
| 5764 | (0.074, 0.009) | 9.45e-3 | 45.90 / 78.09 | 1.568e5 / 1.529e5（+2.6%） | 3.40e-4 / 5.67e-4 | 0.27 m/s |

- 邻居同带同向偏低：5762 k -39.7%、5765 -36.8%、5766 -31.2%；8487/8492/8497/8929/8933/8938 同量级。
- ours k 逐 outer 单调衰减：5763 为 93.13(init)→82.87→72.83→62.97→53.32，每 outer 约 -10；gold 终态 93.13 持平。
- 同格 omega 基本吻合，U 差仅 0.1–0.6 m/s（U≈1020 m/s）。

**代码审计 [审计]**：k 方程各端口逐项对照 OF7 `kOmegaSSTBase::correct()` 的 kEqn：

| 端口 | 本地 kernel | 对照 OF7 | 结论 |
|---|---|---|---|
| 瞬态 | `kDdt` | `fvm::ddt(alpha,rho,k)` | 形式一致 |
| 对流 | `kDivLU`（linearUpwind 显式修正 + 迎风隐式） | `fvm::div(alphaRhoPhi,k)` Gauss linearUpwind | 一致；梯度为 Gauss linear，**未做 cellLimited**（见 1.1 候选 C） |
| 扩散 | `kGammaCell`/`kFaceInterpolate`/`kGammaBnd`/`kLapCorr` | `fvm::laplacian(alpha rho DkEff,k)` | 一致；边界 gamma 用 nutB |
| 生产 | `kProdG`(G=nut·GbyNu) → `kKProd` | `rho·Pk(G)`，Pk=min(G, c1 β* k ω) | 一致 |
| 膨胀 SuSp | `kSuspDivU`(false) + `kSuSp` | `SuSp((2/3)rho divU, k)` | 一致 |
| 消耗 Sp | `kBetaStarOmega` + `kSp` | `Sp(rho β* ω, k)` | 一致 |
| 限制/下限 | `kBound` kMin | `max(k, kMin)` | 未触发 |

**根因排序（按可能性）**

1. **k 方程某一装配/源项端口存在端口偏差，使剪切层内 k 逐 outer 单调流失 [推断，首要]**。
   症状（带状、单调衰减、omega 不受影响、nut 随 k 联动）说明问题在 k 方程自身，而非 U 场输入。
   尚未排除的具体候选：
   - **A. 生产 G 的 nut 时序/取值**：G 用上一 outer 结束时的 nut（首 outer 用 init nut）；
     代码顺序与 OF 一致，但缺少 gold o1/o2/o3 中间快照，无法在首 outer 直接对照 G。
   - **B. k 扩散面系数/边界 gamma**：`kGammaCell`/`kFaceInterpolate`/`kGammaBnd` 面插值或壁面 nutB 口径；
     扩散偏强会在剪切层把 k 向低 k 邻格抹平，呈带状偏低。
   - **C. 对流梯度限制口径**：fvSchemes 为 `linearUpwind limitedGauss`（梯度 = cellLimited Gauss linear 1），
     本地 `kGradSAccum` 用无限制 Gauss linear；高剪切带梯度被放大/缩小都会改变显式对流修正。
   - **D. divU SuSp 符号/幅值**：`kSuspDivU(false)` 的 susp=(2/3)ρ divU；压缩/膨胀区符号翻转会系统性加/减源。
2. **U 场小偏差经 k 输运/生产放大 [推断，次要]**。omega 同受 GbyNu 影响却基本吻合，且 dU 很小，
   故 U 梯度偏差不是主因；1714/1517 一类近壁格才更像 U 侧连带（见 §2）。
3. **求解器/容差/松弛/下限 [已排除]**：口径与 fvSolution 一致；残差 1 轮 GS 即进入 relTol 区间；
   kMin/omegaMin 未触发；无 k/omega 松弛（本地 no-op 与配置一致）。

### 1.2 c3520（omega -45.1%）：邻壁双补丁角点

**实测事实 [已核实]**

- 接触 patch：nozzle_out + chamber_wall（另带 2 张 cyclic 面）；y=1.067e-3，仅 2 个内部邻居 3521/3523。
- k ours/gold 12.18 / 12.18（一致）；nut ours 8.36e-4 / gold 4.59e-4（1.82×）；
  omega ours 1.456e4 / gold 2.650e4。
- 邻居 omega：3521 4.696e4、3523 2.364e4；gold 3520 夹在二者之间，**表现为内部求解值而非纯壁面值**。
- 对全部 640 个邻壁格用 gold 的 k/y/μ/ρ 复算 OF7 壁面函数解析值：**639/640 格 gold/解析比值 = 1.000，
  唯一例外 c3520 比值 1.820**。即壁面函数公式系数在本端口径下对其余壁面格全部吻合，问题是该格特有。

**代码审计 [审计]**：`kOmegaWallAccum`（visc/log 两支、G0）、`kOmegaWallApply`、`kOmegaWallFace`、
`kNutWall` 公式对照 OF7 `omegaWallFunction` / `nutkWallFunction` 一致：
- visc：ω_w = 6ν/(β1 y²)；log：u*=√(√Cμ·k)，ω_w = u*/(√Cμ·κ·y)；
- 角点按 1/wallCnt 加权平均；`kOmegaPinOff` 清零壁面行 off-diag，`kOmegaPinRow` 强制 ω=ω_wall0。

**根因排序（按可能性）**

1. **壁面行钉扎语义与 OF `fvMatrix::setValues` 不一致 [推断，首要]**。
   本地 `kOmegaPinOff` 把壁面行 upper/lower 清零、`kOmegaPinRow` 把 source 置为 diag·ω，求解后该行严格等于 ω0；
   OF `setValues` 语义为 diag=1、source=val，**off-diag 保留**，壁面行仍与邻居耦合（行内仍参与邻点贡献）。
   gold 3520 介于两邻居之间的取值正是这种耦合的结果；本地被钉成纯解析值 1.456e4，丢掉了邻格耦合。
2. **壁面输入量取 cell 标量而非 face 级量 [推断，次要]**。本地壁面函数用单元 k/ν/yCell；
   OF 用壁面 face 级 νw/面距离/k-face；角点同时贴两张壁面，两面的 face 级量可能不同。
   本地把 cell 标量代入后再按面数平均，与 OF 逐面算 ω_w 再平均的顺序不同。
3. **wall/cyclic 角点的面–单元归属 [推断，需排查]**。3520 同时持有壁面与 cyclic 面，
   需对照 polyMesh owner/neighbour/faceCells 逐面核对 `b_bndFaceCell` 在该角点是否错配。
4. **[已排除]** y（与 gold 一致）、k（一致）、壁面函数系数（其余 639 格全对）、kMin/omegaMin、求解容差。

### 1.3 c1517（omega -7.3%）

- 坐标 (0.007, 0.005)，y=1.69e-4，内部 cyclic 格；k -0.9%、nut -5.6%，omega -7.3%；
  邻居 1519 omega -4.4%（dU=5.13 m/s）、1516 -3.3%。
- **[推断]** 位于 suction 侧高梯度剪切层，omega 偏差随 U 梯度/GbyNu 偏差传入；量级与连片邻居一致，
  归属 U 侧/近壁梯度连带，优先级低于 1.1 的 k 主带与 1.2 的 3520。

### 1.4 已统一排除的候选（两个大偏差方向均不成立）

- 近壁 y：目标格与 gold 一致；
- kMin/omegaMin 钳制：全场远未到下限；
- 求解容差/迭代轮数/松弛：与 fvSolution 同口径；
- 边界 fixedValue/inletOutlet 面值：motive/suction/outlet 的 k/omega 面值 ours/gold 相对误差 ≈0；
- 壁面 k（kqR zeroGradient）：k 壁面格无独立钉排行，与 OF 一致。

---

## 2. 问题二：1714 omega +2.7%、15290 k -2.6% 等小偏差候选来源

| 格 | 坐标 | y | k | omega | nut | dU | 判读 |
|---|---|---|---|---|---|---|---|
| 1714 | (0.009, 0.004) | 1.49e-4 | +8.1% | +2.7% | +5.3% | 2.00 m/s | 近壁高梯度格；邻居 1717 k +15.6%/om +6.0%（dU=11.5） |
| 15290 | (0.250, 0.001) | 2.60e-2 | -2.6% | +0.1% | -2.7% | 0.046 m/s | 内部；邻居 15289/15291/15294 同向 -1.7~-3.2% |
| 7829 | (0.089, 0.060) | 2.46e-3 | ≈0 | -5e-4 | ≈0 | 0.026 m/s | 正常数值噪声 |

- **1714 [推断]**：近壁高 U 梯度格，U 偏差经 GbyNu → omega/k 生产项传入，nut–k 环耦合放大；
  同簇 1717 偏差更大。不是壁面函数问题（该格非邻壁），与 §1.3 同类。
- **15290 [推断]**：内部一小片同向小幅 k 偏低，量级小，与 §1.1 k 方程装配微小负偏同源；
  omega 已吻合，说明该格 omega 路径无独立问题。
- **7829**：残差范围内，无需处理。

---

## 3. 问题三：可直接执行的源码修改建议（函数名 + 伪代码/公式）

> 原则：先做只读诊断定位端口，再改物理口径；不要在 fvSolution 未配松弛的情况下自行加 k/omega 松弛。

### 3.1 诊断先行（建议先做，不改物理口径）

在 `turbCorrect()` 现有 `dstage(...)` 基础上，把 k/omega 矩阵逐项 diag/source 快照补齐并与
`ref/dump_step1` 同名矩阵对照（`results/ctx1` 陈旧，不可用）。

- 位置：omega 装配段 `turb.cu` 1870–1918；k 装配段 2013–2046。
- 已有 `dstage("01_ddt",...)`…`"08_pin"` 框架；对 5763/5764/3520/1517/1714/15290 逐格输出
  各阶段累积的 diag/source，单项贡献 = 阶段差值：
  ```
  prod_i(k)   = source(04_prod)  - source(03_lap)   // omega 生产 / k 生产
  suspDivU_i  = source(05_susp)  - source(04_prod)
  spBeta_i    = diag(06_spBeta)   - diag(05_susp)
  lap_i       = diag(03_lap)     - diag(02_div)
  div_i       = diag(02_div)    - diag(01_ddt)
  ```
- 判定：哪一项 ours/gold 比值偏离 1，即定位到对应 kernel。

### 3.2 壁面钉扎语义对齐 OF `setValues`（针对 c3520，候选首要）

文件 `src/turb.cu`，kernel `kOmegaPinOff`（967 行）、`kOmegaPinRow`（977 行）。

现状：清零壁面行 off-diag，强制 ω_i = ω0_i。
建议改为 OF `fvMatrix::setValues` 语义（先导出 gold 3520 行 off-diag 验证后再落地）：

```cuda
// kOmegaPinRow 对齐 setValues：diag=1, source=val；off-diag 保留（不再在 kOmegaPinOff 清零）
__global__ void kOmegaPinRowSet(const int nC, const int* wallCnt,
                                const double* omega, double* diag, double* source)
{
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= nC) return;
    if (wallCnt[i] > 0) { diag[i] = 1.0; source[i] = omega[i]; }
}
// 配套：删除/停用 kOmegaPinOff 对壁面行 upper/lower 的清零；
// 其余行 off-diag 保持装配值。
```

校验点：求解后壁面格 ω_i 应 = source_i − Σ(L_ij·ω_j + U_ij·ω_j)，与 OF 同式；
gold 3520 介于邻居之间的取值应能复现。

### 3.3 壁面函数输入改 face 级（针对 c3520 候选次要项）

文件 `src/turb.cu`，kernel `kOmegaWallAccum`（793 行）、`kNutWall`（855 行）。

现状：`nu = nuC[c]`、`y = yCell[c]`、`k = kC[c]`，单元标量代入；多壁面格按 1/wallCnt 平均 ω0。
建议：逐面取 face 级量，逐面算 ω_w 后再平均（对齐 OF `omegaWallFunction::updateCoeffs`）：

```cuda
// 每面 bi：
//   nuw = muB[bi]/rhoB[bi]            // 壁面 face 动力黏度/密度（已有 in.mu->b / in.rho->b）
//   yf  = face 级壁面距离（若 meshio 已有面距；否则保留 yCell 但先记录差异）
//   ypl = Cmu^0.25 * yf * sqrt(kC[c]) / nuw
//   ω_w,face = ypl<yplLam ? 6 nuw/(β1 yf²)
//                         : sqrt(sqrt(Cmu) kC[c])/(sqrt(Cmu) κ yf)
// 累加：atomicAdd(&omegaWall0[c], ω_w,face);  // 权重 w=1/wallCnt 不变
```

G0 分支同步把 `nu` 换成 `nuw`；`kNutWall` 的 nutw 同理用 face 级 νw。

### 3.4 k 方程待核端口（按 3.1 诊断结果择一改）

- **扩散 gamma（`kGammaCell`/`kFaceInterpolate`/`kGammaBnd`）**：核对面插值权重与壁面 nutB；
  若诊断显示 lap 项偏强，检查 `kGammaBnd` 边界 `gammaB = αK·ρB·nutB + μB` 是否漏 ρB 或用错 nutB。
- **divU SuSp（`kSuspDivU` false 分支 → `kSuSp`）**：核对 susp 符号；压缩区 divU<0 时
  `source -= V·min(susp,0)·k` 的释放方向与 OF `SuSp` 一致（本地代码形式已一致，诊断确认幅值即可）。
- **对流梯度限制（`kGradSAccum`）**：fvSchemes 为 cellLimited Gauss linear 1；
  若诊断定位到 div/显式修正，补 cell 限制（limiter 限梯度分量，不改变对角/迎风主格式）：
  ```
  g_lim = cellLimited(g, 1.0, gradPrev?)  // OF limitedGauss: 按上下游限制
  ```
  该项在 docs 已记为未做项，属口径补齐而非纠错。

### 3.5 生产项时序核对（备选）

- `turbProductionG`（1226 行）与 `kProdG`：确认送入 G 的 nut 是上一 outer 结束值，
  与 OF `nut()*GbyNu` 同序；首 outer 对照 gold o1（需补中间快照）。

### 3.6 不要做的事

- 不要给 k/omega 加默认松弛（fvSolution 未配；`TURB_RELAX` 仅调试用）。
- 不要动 `kMin/omegaMin`；当前全场未触下限。
- 不要在 4-outer 内 k 主带与 3520 未收敛前推进正式 20 步多时间步。

---

## 4. 待补诊断/验证清单

1. 补 gold o1/o2/o3 中间 k/omega/nut 快照，定位首 outer 偏差端口（首 outer 最能区分装配错误 vs 累积耦合）。
2. 补 k/omega 矩阵逐项 diag/source 快照（3.1），对照 `ref/dump_step1` 的 `k.c/omega.c/nut.c` 同级矩阵。
3. 对照 polyMesh 逐面核对 c3520 的 wall/cyclic 面–单元归属（`b_bndFaceCell`）。
4. 复核 fvSchemes 梯度/对流方案名称，确认 `kGradSAccum` 是否需要 cellLimited 1。
5. 复跑后复核目标格：5763/5764/3520/1517/1714/15290/7829 的 k/omega/nut 相对误差与全场 rel>0.1 格数。

---

## 附：目标格明细（ours o3 / gold o4）**[已核实]**

| 格 | 类型 | k ours | k gold | k 相对 | omega ours | omega gold | omega 相对 | nut ours | nut gold |
|---|---|---|---|---|---|---|---|---|---|
| 5763 | 内部 cyclic | 53.32 | 93.13 | -42.8% | 1.455e5 | 1.449e5 | +0.4% | 3.66e-4 | 6.43e-4 |
| 5764 | 内部 cyclic | 45.90 | 78.09 | -41.2% | 1.568e5 | 1.529e5 | +2.6% | 3.40e-4 | 5.67e-4 |
| 3520 | 双壁角点 | 12.18 | 12.18 | 0.0% | 1.456e4 | 2.650e4 | -45.1% | 8.36e-4 | 4.59e-4 |
| 1517 | 内部 cyclic | 119.5 | 120.6 | -0.9% | 3.025e5 | 3.263e5 | -7.3% | 1.57e-4 | 1.67e-4 |
| 1714 | 内部近壁 | 235.31 | 217.67 | +8.1% | 9.366e5 | 9.121e5 | +2.7% | 2.51e-4 | 2.39e-4 |
| 15290 | 内部 | 1.387e4 | 1.424e4 | -2.6% | 1.372e5 | 1.371e5 | +0.1% | 1.011e-1 | 1.039e-1 |
| 7829 | 内部 | 73.81 | 73.81 | 0.0% | 4.586e4 | 4.589e4 | -0.1% | 1.132e-3 | 1.133e-3 |
