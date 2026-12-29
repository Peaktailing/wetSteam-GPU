# cyclic / EEqn / k-omega 残余偏差分析（probe2 最新快照）

> 只读分析任务：**未修改** `src/*.cu`、`include/*`、`docs/*`；本文为独立结论与待办文件。
> 数据口径：ours `results/probe2/`（o0–o3，4 outer），golden `ref/dump_step1/`（OF7 单步，post-relax）；
> 几何/算子对照用 `ref/dump_perouter/o0_*`。服务器只读 `python3`（无 numpy，纯 `array`）。
> 标注：**[已核实]** 快照比对；**[审计]** 源码逐项对照；**[推断]** 证据不足，待诊断。

---

## 0. 快照事实（本轮实测）

### 0.1 EEqn 内圈（r = √(y²+z²) < 4.1e-3）

- 带内 8265 格，带外 26935 格；o0 未折叠口径：
  - 带内 diagR 中位 1.210（q90 1.709），srcR 中位 1.229（q90 1.756）；带外 1.010 / 1.010。
  - 最差 12 格（c16352/16353/16201/17569/17720/17568/17721/17417…，r=7.11e-4）diagR≈1.97、srcR≈1.98，
    **全部贴 `axis_rod`（symmetryPlane）+ cyclicMinus/cyclicPlus**；带内另含 motive_inlet 9 格、outlet 17 格。
- pre-relax 快照：最差格 pre_diag≈0.00375、pre_source≈1.03e4；golden post 对应 0.003801 / 1.042e4，
  即 **ours pre ≈ 2× golden pre**（golden post 也是其 pre 的 2×，松弛因子 αH=0.5 统一作用）。
- 松弛后/前 diag 比值带内=带外=2.000；source 2.106/2.083 → **2× 不是 relax 引入的，装配阶段已存在**。
- fold/unfold 中位比 1.0000；upper/lower 中位 |x| 与 golden 差 ≤2%（见 0.2）。

### 0.2 已排除的几何/矩阵项（本轮直接对照 golden）

| 项 | 实测（golden / ours） | 结论 |
|---|---|---|
| cyclic `deltaCoeff` | 中位 1.0001，最大 1.0002；面心弦长口径与 golden 一致 | 排除 |
| cyclic 面权 `weight` | golden 恒 0.5000（max 偏差 1.4e-8），ours 0.5 | 排除 |
| cyclic `corr` 非正交向量 | golden 中位模 3.97e-9，ours 0 | 量级可忽略 |
| 内部面 dc/weight/corr（贴 axis 条带 955 面） | 比值中位 1.0000；|corr| 1.13e-16 vs 1.11e-16 | 排除 |
| EEqn upper/lower（贴 axis 面） | o/g 中位 1.001 / 1.000 | 内部 lap  off-diag 排除 |
| 边界 phi_b（cyclic 通量） | 前序已核 ≤2.41e-11，对流贡献可忽略 | 排除 |

### 0.3 k / omega 目标格（ours o3 vs golden after_turb，init=golden）

| 格 | r | 接触 patch | k o/g | om o/g | nut o/g | 判读 |
|---|---|---|---|---|---|---|
| 8924 | 6.63e-3 | cycM/cycP | 0.377（34.9/92.5） | 0.906 | 0.416 | k 单调流失，om 正常 |
| 8925 | 6.63e-3 | cycM/cycP | 0.468（59.9/128） | 0.904 | 0.518 | 同上 |
| 8055 | 8.12e-3 | cycM/cycP | 0.279（18.1/65.0） | 1.001 | 0.279 | 同上 |
| 1519 | 5.24e-3 | nozzle_wall+cyc | 0.733（186/254） | 0.858 | 0.663 | k/om 连带，贴壁 |
| 15290 | 7.11e-4 | axis_rod+cyc | 0.898 | 1.000 | 0.898 | 小幅 k 偏低 |
| 4912 | 8.96e-3 | cycM/cycP | 0.973 | **1.759**（4.56e6/2.59e6） | 0.553 | om 偏高簇，内部条带 |
| 4913 | 8.96e-3 | cycM/cycP | 0.978 | **1.673** | 0.585 | 同上 |
| 4921 | 9.45e-3 | cycM/cycP | 1.066 | **1.474** | 1.213 | 同上 |
| 1714 | 4.43e-3 | cycM/cycP | 1.384 | 1.448 | 0.956 | k/om 双高连带 |
| 4920 | 9.45e-3 | lip_wall+cyc | 1.185 | 1.087 | 1.132 | 轻微，贴壁 |

- 4912 邻居 3519/4904/4913/4920；4913 邻居 4905/4912/4914/4921；4921 邻居 4913/4920/4922/4929 —— 连续内部条带。
- 全部目标格 y_o/y_g=1.000；y 不是这些偏差的直接原因。

### 0.4 y 距离偏差（53 格 rel>1e-3，前序记 69 格为阈值更宽口径）

- 最大相对偏差 0.50%；25 格 ours>gold、28 格 ours<gold（**双向混合，非系统性高估**）。
- 全部邻 cyclic（其中 c5450 另贴 axis_rod）；`y_corr == y_wave`；多边形最近点 `y_exact` 比 ours/golden 都略小。

---

## A. EEqn 内圈 ~2× 归因审查

### A.1 源码现状（审计定位）

| 位置 | 行为 | 对照 OF7 |
|---|---|---|
| `src/poc.cu` 582–627 `cyclicSetup` | 配对索引 `mCM=own[plus]`、`mCP=own[minus]`；dc=1/|Cf_p−Cf_m|；weight=0.5；corr=0；半旋转仅用于矢量 U 刷新 | dc/w 与 golden 一致（0.2 表）；corr 置零影响可忽略 |
| `src/poc.cu` 110 `kCycS` | 标量 cyclic 面值=配对格 `c[cell]` | 待核 golden `he.b` cyclic 数值（A.3 候选 2） |
| `src/fv_kernels.cu` 672–680 对流边界 cyclic | `diag+=φ_b·w`；`bndCoupled+=φ_b·w`；`bndOff+=|φ_b(1-w)|`；`source-=φ_b(1-w)·f.b` | 耦合 off-diag 未写 upper/lower，仅记账；φ_b≈0，量级不敏感 |
| `src/fv_kernels.cu` 812–821 扩散边界 cyclic | `diag-=Kb`；`bndOff+=Kb`；`bndCoupled-=Kb`；`source-=Kb·f.b`；再显式 `-cf` | **耦合系数口径待核**（A.2 候选 1） |
| `src/fv_kernels.cu` 806–809 扩散边界 kind1（zeroGradient/symmetry） | 只加显式 `-cf`，不动 diag/source 系数 | symmetryPlane 在 OF laplacian 中的边界系数口径待核 |
| `src/fv_kernels.cu` 920–933 `kRelaxKernel` | `D1=diag−bd+bdAbs`；`so=sumOff+bndOff`；`D2=max(|D1|,so)`；`D3=D2/α`；`source+=(D3−diag)·f`；`diag=D3` | 公式形式与 OF7 `lduMatrix::relax` 一致；**`bndCoupled` 未进 D1/so**（候选 4） |
| `include/fv_internal.h` 19–28 | `FvPatchDev` 无耦合格索引字段；配对格只出现在面值刷新 | 矩阵层耦合 off-diag 完全不参与求解 |

### A.2 结论：能不能用 cyclic 解释 2×？

**几何系数（dc/w/corr）与内部 off-diag 已排除；2× 集中在 axis_rod 条带的装配边界项，当前证据不足以直接归到 cyclic。**

阶段拆分（ours 侧中位，axis 条带 / 其他）：ddt 0.039、div 0.092、K1 0.061、**lap 12.8**、**stress 18.8**；
最差格逐项：lap 增量 9.6e3–1.30e4 占 source 绝对主导，stress 仅 −1～−11，ddt≈170，div/K1≈0。
内部 lap K 已与 golden 吻合（upper/lower 1.000），故 lap 增量只可能来自**边界贡献**：扩散边界 `-Kb·f.b`（cyclic/Dirichlet）或边界显式 `-cf`。

可疑代码排序（按可能性）：

1. **[推断] 扩散边界 coupled / symmetryPlane 系数口径**：`kFvmLapBndKernel` 812–821。
   OF7 `gaussLaplacianScheme` 对 coupled patch 的 internalCoeffs/patchCoeffs 带面权拆分，
   symmetryPlane 边界在 laplacian 中是否有对角贡献需对照 `symmetryPlaneFvPatchField`；
   我们把 cyclic 的整支 Kb 计入 `bndCoupled`，且不进 relax 的 D1。
2. **[推断] 边界面值 `f.b` 或边界 gamma 面值**：`kInterpolateS` 边界直接取 `f.b`；
   cyclic 标量刷新 `kCycS` 若配对索引错位（`dCM/dCP`），或 axis 条带 `he.b` 取本格值口径与 OF 不同，
   `-Kb·f.b` 与边界 gammaF 会同步偏差。
3. **[推断] 边界 gamma（alphaEffF）**：带内 alpha/alphat 单元场 ours/gold=1.000，但面插值边界取值未核对；
   若 `alphaEff.b` 口径错，Kb=gammaMagSf·dc 同步放大。
4. **[审计] relax 口径细节**：`bndCoupled` 是否应进入 OF7 `sumMagOffDiag` / D1 需对照源码；
   现有 `bndOff` 记账与 OF coupled boundary pCoeff 幅度是否一致。
5. **[已排除]** 内部面权/dc/非正交 corr、内部 lap off-diag、松弛因子本身、fold/unfold 口径、对流 cyclic 通量。

### A.3 待补诊断 dump（tools 侧探针，不改物理口径）

LduMatrix 已分配 `bndDiag/bndDiagAbs/bndSrc/bndCoupled/bndOff`，直接补导出即可：

- 每格：`bndDiag, bndDiagAbs, bndSrc, bndCoupled, bndOff`（o0 EEqn，与 `diag/source` 同快照）。
- 每边界面：`patch, kind, Kb=gammaMagSf·dc, gammaF, f.b, w, dc, |corr|`；
  重点 axis_rod 478 面 + cyclicMinus/Plus 各 35200 面。
- golden 侧补逐算子阶段 diag/source（ddt / div / lap / stress 后各存一份），定位 2× 落在哪个边界项；
  现状 golden 只有最终 `EEqn.{diag,source,upper,lower}`，无法阶段拆分。
- 配对校验：用 golden owner 表核对 `dCM[k]=own[plus_k]`、`dCP[k]=own[minus_k]` 索引一致；
  导出 cyclic 上 `he.b` ours/golden 逐面对比。

### A.4 修复方向（待 A.3 数据确认后落地，先不改 src）

- 若边界 Kb 偏大：按 OF coupled 面权拆分 iCoeff/pCoeff，`bndCoupled` 口径对齐 `coupledFvPatchField`。
- 若 `f.b` 错位：核对 `kCycS` 配对索引与半旋转；标量不旋转，矢量 `kCycV` 半旋转角度方向。
- 若 symmetryPlane 边界缺对角贡献：补 `symmetryPlane` 专用 laplacian 分支（对照 OF，勿按 zeroGradient 一刀切）。

---

## B. 69/53 格 y 偏差：meshWave 跨片传播 vs 距离口径

### B.1 语义对照

- OF7 `wallDist`（meshWave / FaceCellWave）：波在**含 coupled cyclic** 的面图上传播；`cyclicFvPatch` 跨片传 origin。
- OF7 `nearWallDist`：面级法向投影距离；`y` 单元场取到壁面的投影距离。
- 本地 `src/turb.cu` 1406–1642 `wallDistY`：
  - 波图仅由内部面 + owner 边界面构成（1419–1427），**未建 cyclic 跨片邻接**；
  - 1523–1619 修正段只遍历 wall 片，非壁邻格保持 wave 值；
  - `faceNearest`（1554–1565）为多边形最近点三角距离，仅用于壁面邻格修正。

### B.2 判断

**当前 53 格偏差更像 wave 容差/队列顺序与距离口径差异，不是缺 cyclic 跨片传播。**

- 若是缺跨片传播：切片另一侧有更近壁面的格应**系统性高估** y；实测 ours/gold 双向混合（25 高 / 28 低），
  最大仅 0.50%，不符合单向高估特征。
- `y_exact`（多边形最近点）比 ours/golden 都略小 → golden 本身也是 wave 口径（非精确投影），
  二者小差异来自 `tol=0.01` 波前收敛与遍历顺序。
- 但本地实现**确实缺 OF 语义中的 cyclic 跨片边**，属口径补齐项；当前量级不足以解释 EEqn 2× 或 k/omega 目标格偏差。

### B.3 补齐伪码（turb.cu `wallDistY`，待排期；当前不改）

```
# 1. 建 cyclic 配对表：cycMinus 面 k <-> cycPlus 面 k'（与 poc.cu cyclicSetup 同索引）
# 2. 波图邻接：对每格 c，除内部面/边界面外，增加跨片边
#    changed cell c 经 cyclic 面 f_c -> 配对面 f' -> 配对格 c'
# 3. 传播步（changedCells -> faces）：
#    若 f 是 cyclic 面，同步把 origin 写到配对面 f'，并标记 f' 入 changedFaces
#    （wedge 绕 x 轴，跨片坐标按半角旋转；标量距离直接取同值）
# 4. 面->格步：配对面 f' 的 origin 更新其 owner 格 c'
# 5. 保持 tol=0.01 队列顺序与 OF7 propagationTol 一致；yWall 面级 nearWallDist 口径不变
```

### B.4 影响量级

- 53/35200 ≈ 0.15%，y 偏差 ≤0.5%；y 只进壁面函数 / nut·y+ 与近壁湍流生产，不直接进 EEqn 装配。
- 本轮 k/omega/EEqn 目标格 y_o/g=1.000；**不要把 EEqn 内圈 2× 挂到 y 上**。
- 补齐跨片传播的预期收益：消除切片两侧少数格 <1% 的 y 偏差，对全场 k/omega 均值影响在噪声级。

---

## C. k 偏低 / omega 偏高机制复核与最小验证实验

### C.1 排序

**第一优先：omega 偏高簇 4912/4913/4921（内部 cyclic 条带，无壁面）**
- 事实：om init=golden，o3 1.76/1.67/1.47；k 正常（0.97/0.98/1.07）；nut 0.55/0.59/1.21 方向不一。
- 机制：om 高而 k 正常 → 生产 `G=nut·GbyNu` 偏高，或耗散 `β*·k·ω` 偏低；
  不是壁面函数（不贴壁），也不是 k 侧连带。1714（k+38%/om+45%）同簇梯度连带。
- 待核端口：`kProdG/kKProd` 的 G 与 GbyNu 梯度、`kBetaStarOmega` 消耗项、nut 送入时序。

**第二优先：k 偏低簇 8924/8925/8055（剪切层条带）**
- 事实：k init=golden，o3 0.38/0.47/0.28，逐 outer 单调流失；om 基本吻合，nut 随 k 联动。
- 与前两轮 §1.1 同一剪切带模式；机制：k 方程生产不足 / 扩散抹平偏强 / 对流梯度未做 cellLimited。
- 待核端口：k 生产 G、扩散 gamma 面系数/壁面 nutB、`kGradSAccum` 梯度限制（fvSchemes 为 limitedGauss）、divU SuSp 符号。

**第三优先：贴壁连带 1519 / 4920**
- 1519 贴 nozzle_wall：k 0.733、om 0.858，与剪切层相邻；4920 贴 lip_wall：om+8.7%，幅度小。
- 复核壁面行钉扎语义（前轮 §3.2：OF `setValues` 保留 off-diag，本地 `kOmegaPinOff` 清零）与 face 级壁面量；
  不抢前两簇的诊断资源。

### C.2 最小验证实验（按顺序，先只读诊断）

1. **补 k/omega 逐 outer × 逐阶段 diag/source 快照**（沿用现有 `dstage`/`Es_*` 框架）：
   `ddt / div / prod / lap / susp / spBeta` 后各存一份；golden 侧补 o1–o4 同级快照。
   单项贡献 = 相邻阶段差值，对照定位偏离 1 的端口。
2. 首 outer 即对照：区分装配错误（首 outer 就偏）vs 累积耦合放大（逐 outer 拉大）。
3. 导出 `G, GbyNu, nut, divU, S2` 在 4912 簇与 8924 簇的值与邻居；
   核对 G 所用 nut 是否为上一 outer 结束值（与 OF `nut()*GbyNu` 同序）。
4. 复核 fvSchemes 梯度/对流方案名，确认 k/omega 梯度是否需要 cellLimited 1。
5. 复跑后复核目标格：8924/8925/8055/1519/15290/4912/4913/4921/1714/4920 的 k/om/nut 相对误差与全场 rel>0.1 格数。

### C.3 不要做

- 不给 k/omega 加默认松弛（fvSolution 未配；`TURB_RELAX` 仅调试）。
- 不动 `kMin/omegaMin`（全场远未触下限）。
- 不在 EEqn 内圈 2× 与 k/omega 簇定位前，推进正式 20 步多时间步。

---

## 附：遗留阻塞 / 待补数据

| # | 项 | 状态 | 阻塞什么 |
|---|---|---|---|
| 1 | golden 侧 EEqn/k/omega 逐阶段 diag/source 快照 | 缺 | A.2 边界项定位、C.1 端口定位 |
| 2 | ours 侧 `bndDiag/bndSrc/bndCoupled/bndOff` 导出 | 缺（数组已分配） | 区分 cyclic vs symmetry 边界贡献 |
| 3 | golden `he.b/omega.b/k.b` 边界面值对照 | 缺 | 核对 `kCycS/kCycV` 配对与刷新口径 |
| 4 | OF7 `lduMatrix::relax` 与 `coupledFvPatchField` 系数源码复核 | 待查 | relax D1/sumOff 与耦合拆分口径 |
| 5 | wallDistY cyclic 跨片边补齐 | 未排期 | B.3；当前量级不阻塞主线 |
