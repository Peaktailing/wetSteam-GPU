# 数值逐级对照账本（case_TVR_v9_open_D492_sst, 35,200 hex）

> **当前真实状态与同口径验收指标见 [`docs/status_onepage.md`](status_onepage.md)（2026-12-28）。** 本页为历史逐级对照账本；当前验收统一用 `tools/accept_metrics.py` 的 1 步同物理时刻/同 outer 相位口径。

口径：GPU `results/probe2/`（2026-12-24 修正版：保留读入 rho、psi=psiG/(1-w)、kFvmDiv upper/lower 对齐 OF7 LDU）对 OF7 golden `ref/dump_perouter/`（前缀 o0 初场, o1 = outer0）。
运行日志：`logs/poc_probe2.log`；对比日志：`logs/cmp_stage0_fix1.log`。

## 1. 已对齐（初场）
| 量 | maxAbs | maxRel | 结论 |
|---|---|---|---|
| init p/T/U/he/w/mu/alpha/phi | 0 | 0 | 精确一致 |
| init rho | 0 | 0 | 保留读入 rho 后精确一致（旧版 2.6e-2 已消除） |
| init psi (wet) | 2.5e-21 | 5.7e-16 | 精确一致（psiG/(1-w)） |
| init psiG | 2.5e-21 | 4.3e-16 | 精确一致 |
| init nut/alphat | 6.2e-6 / 3.4e-6 | 7.6e-4 | 360/296 单元，初场已存在的小差（不阻断主链） |

## 2. 首个坏步骤（outer0，按顺序）
1. `rhoEqn`：diag 3e-14；**source 7.06e-3（165 bad），rho 后 7.06e-3（1976 bad）**。原因高度指向 OF7 `rhoEqn.relax()`（fvSolution rho relax 0.05）在 GPU 侧未实现或口径不同；待核 rhoEqn 装配后移除/补齐。
2. `UEqn`：upper/lower 范围与 golden 完全一致，maxAbs 1.31e-5（来自 nut/muEff 初场小差），对流 upper/lower 互换已修复。
   但 `UEqn.diag` 偏差 maxAbs 2.18e-2（34711 bad），**仅集中在边界邻近单元**（cell0 dD=+0.02179，cell10 +0.01488，bulk cell1000 2.8e-5）。
   `UEqn.source` maxAbs 2.195 且 `dS/dD == U_old_x`（cell0: 0.437558/0.021789 = 20.08；cell1 20.22；cell2 20.44；cell10 21.5；cell100 20.9）→ **source 偏差 100% 是 relax 项 (D-D0)*U 被 diag 偏差乘出来的**。
   根因：OF7 `fvMatrix::relax()` 对 **coupled 边界（cyclicMinus/cyclicPlus cyclic、axis_rod symmetryPlane 的 U）** 把 iCoeff/pCoeff 计入 D 与 sumOff（D+=component(iCoeff,0), sumOff+=|component(pCoeff,0)|）；GPU `fvBuildPatches` 仅 ZERO_GRADIENT/SYMMETRY 为 kind=1，其余含 cyclic 按滞后 Dirichlet 处理（且 symmetry 按 zeroGrad 无 Kb），boundary 贡献 `bndDiag` 仅 2.8e-6，而 OF7 在 cell0 贡献 0.0218。这是 UEqn 矩阵/solve 偏 108 m/s 的直接根因。
3. `U after UEqn solve`：maxAbs 108.7（38726 bad）→ 由 (2) 的 diag/source 差导致。
4. `EEqn`：diag/source 同 (2)，he after solve 爆炸（-2.04e11）→ 继承 UEqn 坏解 + 同一 relax 口径差。
5. `wEqn / steam.correct`：w after cond 4.3e3、T/psi_wet/mu/alpha 全坏 → 继承上游。
6. `pEqn`：rAU maxRel 36.5、rhorAUf 仍有负值（-4.22e-5..2.02e-5）且量级 ~1e3× golden（7e-10..5e-8）→ 由 UEqn diag 过小（rAU=V/diag 被放大 4×~）及上游坏场导致；不是独立 bug，待 UEqn 修后重判。

## 3. 下一步
- 实现 cyclic/symmetryPlane 的 coupled 边界在 relax（D/sumOff）与矩阵装配中的等价贡献（OF7 `fvMatrix::relax` coupled 分支）。
- 核对 rhoEqn relax 0.05。
- 修后重跑 probe2 → 直至 outer0 U after solve / he / w 收敛到 golden，再跑 20 步。

## 2026-12-24 续做（coupled 边界 / rho·nut·alphat calculated BC / 20-step 正式测试）
- 已实现：wsfv.h/fv.cpp 增加 bndOff/bndCoupled；fvBuildPatches 支持 BC_CYCLIC→kind=2；fv_kernels.cu 的 kFvmLapBnd/kFvmDivBnd/kFvmDivBndV 增加 cyclic coupled 分支、非耦合 Laplacian Dirichlet 源项改为 -Kb*f.b、kRelaxSumOff 改为 sumOff[owner]+=|upper| / sumOff[neighbour]+=|lower|、kRelax 加 bndOff；poc.cu 的 rho/nut/alphat md 改为 MZERO（calculated BC）并在 init/rhoEqn后/pEqn prep/steamCorrect前/turbCorrect后调用 refreshS；kLduSubOff 同步扣减 Lc/Lh/Lp 的 bndOff/bndCoupled；kHbyAV 纳入 bndCoupled。
- rhoEqn relax：冻结 RefDump 源码 rhoEqn.H 实无 rhoEqn.relax()（fvSolution 有 rho 0.05 但探针版本未调用），实测加 0.05 relax 使 outer0 rho 偏差从 1976 bad 增至 18250 bad，故保持无 relax plain solve 与 golden 对齐。
- probe2 重跑（logs/cmp_stage0_fix3.log）：init 全字段与 golden 精确一致；rhoEqn.diag 3e-14、source 165 cells 7.05e-3；UEqn.diag maxAbs 2.21e-2（34975 bad，上限 0.227 与 golden 0.227 一致）、source 2.08；U after UEqn maxAbs 108.7→8.53；EEqn.diag 仅 golden 一半（0.113 vs 0.227），source/he 爆炸（-2.83e6 / ±1.75e11），w 8e3，T 278，mu/alpha 爆炸 → 首个坏步骤钉在 outer0 EEqn；rhorAUf 仍 -4.1e-5..2.3e-5 是下游；rho after steam 与 golden 精确一致（1e-15）。
- 正式 20 步（5×4 outer，results/poc_20step/run1..5）：5/5 exit 0，无 NaN/Inf；run1 cmp_golden vs ref/dump_step1：T [273,623] vs [297,508]、p [1e4,2e6] vs [1.05e4,9.1e5]、rho [0.001,1220] vs [0.075,4.75]、he ±2.97e12、w 2.25e6、U ±2.4e4、k 3.1e6、om 4.8e14 → 能完整跑完但数值随 outer 发散，M1 维持 HOLD。
- 计时：nvidia-smi NVIDIA H200 NVL 0% / 4 MiB（本次 gdm 不占 GPU）。正式 run1: OUTER_LOOP_WALL 109.785 ms / per-outer 27.446 ms；TOTAL(all incl load) 293.318 ms / per-outer 73.330 ms。probe2 版 TOTAL 375.245 ms / per-outer 93.811 ms。

## 2026-12-25 outer0 EEqn 专项定位（已完成主根因修复）
- 首先纠正比较口径：refdump 的 EEqn.H 是在 `EEqn.relax()` 之后 `dumpScalarMatrix`，因此 golden `o1_EEqn.diag/source` 是 post-relax；此前把 GPU pre-relax dump 直接比较导致“diag 仅一半”的假象。已把 poc 的 EEqn dump 移到 relax 后并另存 `o0_EEqn_pre_diag/pre_source`。修正后 post-relax diag 范围 [1.62e-5,2.266e-1]，上限与 golden 2.266e-1 完全一致。
- 逐项拆源（新增 `o0_Es_ddt/div/K1/ddtdivK/lap` dump + `tools/cmp_eeqn.py`）：EEqn.source 的 -2.832e6 爆点来自 `fvc::div(phi,K)` 项。代码原写 `interpolateS(K)->KF; divPhi(KF, tmpN2)`，把 K_face 当作通量直接求散度，漏乘 phi；且 divPhi 已含 /V，数值等价于 div(K)/V，使 K~7e5 的微小楔形单元 7840（V=6.78e-12，U=1191.7 喷口）产出 -2.832e6 / he=-1.75e11 的单点爆炸。
- 修复：`LK(kMulElem, nF, phi.f, KF.f, rhoF.f); divPhi(m, rhoF.f, tmpN2);` 即 face flux=phi*interpolate(K)。同时把 alphaEff=alpha+alphat 在 init refresh 后和每次 EEqn 装配前重算（原先仅 init 算一次）。
- 修复后 probe2（logs/cmp_stage0_fix4.log）：EEqn.source [38.57,6.014e5] vs golden [32.79,6.014e5]，maxAbs 由 2.83e6 降至 7.30e4；he after EEqn [2.465e6,2.872e6] 两侧一致，maxRel 2.07e-3（此前 ±1.75e11）；w after cond maxAbs 2.9e-2（此前 8e3）；T after steam maxAbs 23.2K（此前 278K）；mu/alpha 回到 1e-5 量级；rhorAUf 已转为正区间 7.28e-10..5.00e-8（golden 7.19e-10..5.02e-8），pEqn n0.source max 6.88e-3（golden 1.13e-1）—— pEqn prep 的负值/量级问题已随 EEqn 修复消失。
- 仍存在的一致性问题：alphaEff 边界值 2649 faces 偏差 maxAbs 0.204（golden [1.126e-5,0.2434] vs GPU [5.97e-5,0.2284]）；alphat 文件墙面上是 `compressible::alphatWallFunction`（8 个 wall patch）+ symmetryPlane + cyclic，而当前 poc 把 alphat/nut 全部设 MZERO(calculated=cell value)，未实现墙面 wallFunction 值，导致 EEqn 的 alphaEff 边界通量/对角仍有偏差、EEqn diag 35198 cells bad (maxAbs 2.63e-2)、source 在 cell0 差 7.3e4。下一个修复点应为墙面 alphatWallFunction（及 nut 相应的墙面 BC）。
- 正式 20 步复跑（修复后，5×4 outer）：5/5 exit 0、无 NaN；per-outer 31.36 ms，TOTAL 309.5 ms。终态较修复前改善但仍在发散：he ±1.28e7（原 ±2.97e12）、w max 1380（原 2.25e6）、U ±2.32e4（原 2.4e4）、T max 285.5K、p max 2e6、rho 触及 1e4 clamp；M1 仍 HOLD，首个剩余不一致为 outer0 EEqn 的墙面 alphaEff/alphat BC。


## 2026-12-25 墙面 alphat/nut 边界 + meshWave 精确化
- 边界处理：墙 patch（nozzle_wall/nozzle_out/chamber_wall/mix_wall/diff_wall/cav_wall/lip_wall，均为 type wall）的 `alphat` 保持 `compressible::alphatWallFunction` 面值（alphat_b=rho_b*nut_b/Prt，Prt=0.85），不再被 MZERO/cell 值覆盖；`nut` 墙 patch 保持 nutkWallFunction 面值；inlet/outlet calculated patch 保留文件非均匀 b；symmetryPlane/cyclic patch 在 alphat.c 重算后同步 b=cell 值（新增 kCopyBFromC）。
- 关键根因：init `alphaEff_c` 的 9.27e-3 残差来自壁面距离 `yCell`。原 GPU 壁面波（Jacobi、80 步、无传播容差）与 OpenFOAM-7 `patchWave/FaceCellWave<wallPoint>` 不等价（OF 为事件队列 BFS + propagationTol=0.01，非凸几何下最近墙面并非全局欧氏最近面）。改为 host 端按 OF7 FaceCellWave 语义逐事件复刻（tol=0.01、队列顺序、wallPoint 保留 origin 与 distSqr；iters=100），再对壁面邻接单元做 correctBoundaryFaceCells 平面距修正（correctBoundaryPointCells 的壁面点邻层尚未做，剩余 y maxAbs 3.60e-4 @4968）。内部单元 y 与 golden 达 1e-16（14793=0.025601539504470434 完全一致）。
- probe2 结果（logs/poc_probe2.log、logs/cmp_stage0_fix5.log）：
  - init_alphaEff_c：maxAbs 9.27e-3 → **4.461e-6**，maxRel 0.830 → **1.270e-3**，bad(>1e-6|y|+1e-12) 1778，worst=575；init_nut_c 同量级收窄（nut 相对残差与 worst cell575 的 6.95e-5 一致，对应 alphaEff maxAbs 4.46e-6）。
  - init_alphaEff_b：maxAbs 0.204 → 4.461e-6；7 个 wall patch 逐 patch maxAbs ≤3.34e-10（多数 1e-12），symmetry/cyclic 已与 cell 值同步（残余同 cell 残差），非 wall 的 inlet/outlet calculated ≤6.4e-9。
  - 残余 4.46e-6 定位：worst cell575 y 已与 golden 完全一致、F23=1，nut 相对差 6.95e-5，等价 sqrt(S2) 相对差 7e-5（S2=8.897962e6 vs golden 推断 8.896725e6），来自 gradU/S2 的微小口径差，不是 wall BC；下一步可查 gradU 面插值权重/非正交。
  - EEqn：upper/lower maxAbs 1.54e-5（bad 10742/951）；he after EEqn maxRel 2.068e-3（maxAbs 5268，worst 4914），he 范围 [2.465e6,2.872e6] vs golden [2.465e6,2.872e6]。EEqn.diag 仍报 34894 bad (maxAbs 2.633e-2 @cell0)，但已确认是表示差：GPU dump 为已折叠 diag（含 boundaryDiag），golden `M.diag()` 为 OF fvMatrix 未折叠 diag；cell0 差值 2.633e-2 恰为该单元边界 diag。source 同理（maxAbs 7.3e4，cell0 边界源折叠差）。需在 cmp 中扣 bndDiag/边界源或 dump unfolded 后再判收敛。

## 20 步正式复跑（当前修复后，5×4 outer，无调试开关）
- 5/5 exit 0、无 NaN/Inf；run1 计时 OUTER_LOOP_WALL total=106.738 ms per-outer=26.684 ms；TOTAL(all incl load)=300.194 ms per-outer=75.049 ms（较上轮 31.363/77.375 ms 略降，主要来自 turbCorrect 10.88ms/4=2.72）
- cmp_golden run1 vs ref/dump_step1 关键场 maxRel/maxAbs（logs/cmp_golden_20step_fix5.log）：
  | 场 | ours min..max | golden min..max | maxRel | maxAbs |
  |---|---|---|---:|---:|
  | T | 273.1..623.1 | 297.8..508.6 | 0.7961 | 276.2 |
  | p | 1e4..2e6 | 1.045e4..9.114e5 | 54.41 | 1.964e6 |
  | rho | 0.001..5549 | 0.0759..4.753 | 3034 | 5545 |
  | he | -1.284e7..4.803e6 | 2.465e6..2.872e6 | 5.744 | 1.554e7 |
  | w | -23.89..78.07 | -0.00344..0.0526 | 6.288e13 | 78.05 |
  | U | -3901..2.333e4 | -226.3..1192 | 1.868e5 | 2.215e4 |
  | k | 5.457..3.183e4 | 5.694..3.541e4 | 2.157 | 1.943e4 |
  | omega | 2418..2.842e10 | 5627..4.052e6 | 7889 | 2.841e10 |
- 结论：单外迭代 init/EEqn/he 已到 1e-3 量级，但 4 outer 后仍发散（he/w/U/T/omega 全超物理量级）；首个发散迹象在初始化 turbCorrect 的 k/omega solve（日志 `[turbSolve] res=3.660e+02->4.685e+08`，iters=19），需下一步查 turbCorrect 的 k/omega 装配与 wall omega 边界/松弛，而不是继续改 alphaEff。M1 维持 HOLD。

## 2026-12-25 补充（M1 HOLD）
- kEqn 梯度限制：step1 k maxrel 0.4275@5763 → 0.2144@8924；omega@3520 不变（0.4506）。kEqn/omegaEqn/EEqn dump 已改未折叠口径（diag−bndDiag、source−bndSrc），待 bndSrc 版 probe2 逐项重对照。
- 20 步（5×4 outer）终态未收敛：T 21.5 K、p 3715 Pa、rho 0.020、k rel 0.72、omega rel 0.76。

## 2026-12-27 nonOrthDeltaCoeff 修正 + EEqn/pEqn 口径与 psi 阈值格
- **修正**：`include/wsfv.h` / `src/meshio.cpp` 为内部面新增 `Mesh::nonOrthDeltaCoeff = 1/max(delta & n, 0.05*|delta|)`（与 `corr = n - delta*nonOrthDeltaCoeff` 同源，对齐 OF7 `surfaceInterpolation::nonOrthDeltaCoeffs`）；`src/fv_kernels.cu` 的 corrected snGrad（`kSnGradIKernel`）、corrected Laplacian 隐式系数（`kFvmLapIKernel`）及 pEqn 拉普拉斯通量（`kFvmLapFluxIKernel`）由正交 `deltaCoeff=1/|delta|` 改用 `nonOrthDeltaCoeff`。边界 patch 的 `p.deltaCoeff` 原本已按法向投影（cyclic 由 `poc.cu` 用 `1/|dCf|` 覆盖、corr=0），保持不动。
- **pEqn c1 diag 验证**（`results/probe_nonorth1/` vs `ref/dump_step1/pEqn_c1_n0.diag`）：
  | cell | 修正前 ours / gold (rel) | 修正后 ours / gold (rel) |
  |---|---|---|
  | 1437 | 1.3618e-9 / 1.5478e-9 (-12.0%) | 1.5478e-9 / 1.5478e-9 (+4.4e-5) |
  | 1435 | 1.3248e-9 / 1.4943e-9 (-11.3%) | 1.4943e-9 / 1.4943e-9 (+3.2e-5) |
  | 1357 | 2.1949e-9 / 2.4639e-9 (-10.9%) | 2.4639e-9 / 2.4639e-9 (-2.1e-6) |
  | 1696 | 1.2201e-9 / 1.3045e-9 (-6.47%) | 1.2201e-9 / 1.3045e-9 (-6.47%)（非拉普拉斯项；c1 psi 低 7.1%，Wilson 簇） |
  | 15805 | 3.7637e-8 / 3.2095e-8 (+17.3%) | 3.7637e-8 / 3.2095e-8 (+17.3%)（w 阈值跳变，见下） |
  非正交近轴格 diag/source 由 ~12% 收窄到 <1e-4；修正后 pEqn c1 diag 全局最大偏差为 15805 17.3%，其后 1696 6.5%、1600 6.4%、1603 6.3%、1705 6.1%、1693 5.8%，均为 1600–1700 Wilson/T-w 簇，不是矩阵装配。
- **EEqn 口径复核**：未折叠后 `o3_EEqn_diag/source` vs golden 多数格 0.1%–1.3%，max 1.67% @15289；先前“EEqn 内圈 ~2×”确定为 folded/unfolded 口径假象，不是 EEqn 装配错误。
- **psi@15805 根因**：golden `wetSteamSystem::correct()` 的 psi 有硬分支：`w > 1e-3` 用沿饱和线有限差分 `psiNum=d(rhoEq)/dp`（再由 `[psiG,20*psiG]` 截断），否则 `psiG/(1-w)`。15805 ours `w=0.00100465` vs golden `0.000999073`：ours 刚越过 1e-3 被放大到 5.8077e-6，golden 走 `psiG/(1-w)=4.9466e-6`（+17.4%），正好对应 pEqn diag/source +17.3%/+17.4%。相邻 15801/15806/15800/15802 等格两侧同处 `w>1e-3` 分支，psi 同为 5.8077e-6 附近。属阈值悬崖，不是 psi 公式或 cyclic 映射 bug。
- **下游**（step1，`results/poc_nonorth1` vs 旧 `results/poc_prewil3`）：全局 maxRel p 1.249%→1.248%，rho 2.410% 不变，T 5.831%、U 16.62 不变；局部非正交格收敛，如 p@1435 rel -4.1e-4→-5.7e-5、rho@1435 0.052%→0.0016%、rho@1437 -9e-6。step5（`POC_NSTEPS=5`，`results/poc_nonorth5` vs 旧 `results/poc_hbfix2`）：p 最大变化 0.62%@1711、rho 2.26%@1708、T 4.79%@1708、k 21%@5763、omega 4.1%@1834、U maxAbs 1.41@1630；仍由 1600–1700 阈值簇主导。
- **meshWave**：未改 wallDistY；53/69-cell y 偏差不变，仍不挂到 pEqn/EEqn/k/omega 目标格。
- **正式 20 步**：`POC_NSTEPS=20` 无 probe、exit 0、无 NaN；结果 `results/formal20_nonorth/`。但同机 gmx（PIDs 1956299/1956300/1956301/1956306，各 574 MiB，GPU util 99%）占用，计时为污染值：OUTER_LOOP_WALL 101827.6 ms /80 outer（1272.8 ms/outer），97_writeStep 9651.5 ms /20 步（482.6 ms/步），TOTAL 108362.8 ms；干净 20 步计时待 GPU 空闲重测。
- **M1 判定**：仍 **HOLD**。pEqn/EEqn 矩阵口径已基本对齐；剩余主项是 1600–1700 Wilson/T-w 阈值簇（psi 分支与 w 阈值耦合）、15805/1696 类阈值格、k/omega 簇 4912/4913/4921 与 8924/8925/8055、53-cell y，以及缺干净 20 步计时。

### 2026-12-27 补充：turb.cu 同类 nonOrthDeltaCoeff 修正（结果 `results/probe_nonorth2/`）
- 同源发现：`src/turb.cu` 的 `kLapCorrV`（muEff*U 的动量湍流应力隐式拉普拉斯）与 `kLapCorr`（kEqn/omegaEqn 扩散项）内部面仍传 `m.deltaCoeff`（正交 1/|delta|），已三处调用（行 1909/2119/2302）改为 `m.nonOrthDeltaCoeff`；边界 `bndDeltaCoeff` 保持（cyclic 为 1/|dCf|、corr=0；wall 为法向投影）。
- 重编后 1 步 probe：pEqn/EEqn 口径保持；k/omega 场有小幅移动（new-old maxRel：k 5.3%@8925 邻域、omega 2.8%@~1834；T maxAbs 0.50 K@1696），但全局最差格不变：
  - k 最差 rel 0.2196@8924（ours 72.16 vs gold 92.47；旧 0.2166@8924），其次 0.2047@5767、0.1994@8055、0.1251@7621；
  - omega 最差 0.4159@4912（ours 3.6666e6 vs gold 2.5895e6；旧 0.4148），其次 0.2108@4913、0.1106@4921、0.0694@5765。
  说明 turb.cu 非正交系数修正本身必要且已对齐 OF7 口径，但 k/omega 簇主因仍是生产/耗散/壁面/上下文项（4912 簇 omega 高、8924 簇 k 低），不是此处矩阵系数。
- 最新 20 步（`results/formal20_nonorth2/`，含 turb 修正、无 probe、exit 0）：gmx 仍占 GPU 99%，污染计时 OUTER_LOOP_WALL 101088.451 ms/80 outer（1263.606 ms/outer），97_writeStep 9651.713 ms/20 步，TOTAL 107873.472 ms；数值推进正常无 NaN。

## 2026-12-28 golden 扩展快照 + PIMPLE turb 时机 / 梯度限制器修正
### 1. golden 扩展快照（frozen refdump，不改变 golden）
- 在 `refdump/wetSteamFoamRefDump/` 复制 OF7 `kOmegaSSTBase/H` + `kOmegaSST/H` 为 `kOmegaSSTDump*`，仅加只读 dump，不动方程；`ref/case` 的 golden 仍是标准 `kOmegaSST`（`logs/ref_perouter.log:62`），不是自定义 `kOmegaWilcox06`。验证：新模型 1 步输出与原始 `ref/dump_step1` 的 `k_after_turb`/`omega_after_turb`/`omega` md5 完全一致。
- 新快照 `ref/dump_step1_ext4/`（golden 第 4 outer）包含：
  - 壁面函数逐面：`wall_ypatch_o4.b`（nearWallDist ypatch）、`wall_nuw_o4.b`（`nu(patchi)=mu_b/rho_b`）、`wall_k_o4.b`、`wall_omega_o4.b`、`wall_nut_o4.b`，以及 `pre_k/pre_omega/pre_nut_o4.{c,b}`（`omega_.boundaryFieldRef().updateCoeffs()` 之后、omega solve 前）；
  - k/omega 方程与中间量：`omegaEqn_o4.*`（relax 后、`boundaryManipulate` 前）、`omegaEqn_pin_o4.*`（`omegaWallFunction::manipulateMatrix` 后）、`kEqn_o4.*`；`mid_{divU,S2,GbyNu,G,CDkOmega,F1,F23,gamma,beta,gradU}_o4.c`。
- OF7 事实核对：`pimpleControl::turbCorr()` 默认 `turbOnFinalIterOnly=true`，`refdump/case1step/system/fvSolution` 未覆盖；golden 日志每时间步只有 1 次 `Solving for omega`/`Solving for k`。即 golden 的 `turbulence->correct()` 只在 **最后一个 PIMPLE outer** 执行，此前 1–3 outer 沿用上一步的 `nut/alphat` 和 `k/omega`。

### 2. 修正 A：poc turbCorrect 只在本时间步最后一个 outer 调用（`src/poc.cu`）
- 原实现每个 outer 都调 `turbCorrect`（4 次/步，前 3 次 ctrlTurb 较松），与 golden 时机不符；这是前几轮 k/omega 簇和 outer 间 T/w 相位差的共同上游根因。改为 `if (final)`（`final=(ko==nOuter-1)`）后 `13_turbCorrect n=1`。
- 1 步 probe（`results/probe_ext3`，同时含下面修正 B）vs `ref/dump_step1`：
  - k maxRel 0.2196@8924 → **0.0636@8924**（ours 86.59 vs gold 92.47）；omega 0.4159@4912 → **0.1437@4912**（2.9616e6 vs 2.5895e6）；nut maxRel 0.1189@4912。
  - k/omega 其它点：k 8925 -2.28%、8055 -4.61%、5767 -6.07%、4913 +1.31%、4921 +0.10%；omega 4913 +2.81%、4921 +2.63%、8924 -0.38%、8055 +0.30%。
  - 下游：p maxRel 1.2485%@1621；rho maxRel 2.410% → **0.6935%@1708**；T 仍 5.831%@1696；U maxAbs 16.62 不变；15805 w 1.0046e-3 vs gold 0.9991e-3（阈值 +0.56% 仍跨支）。

### 3. 修正 B：gradK/gradOmega 限制器只用于 linearUpwind，`CDkOmega`/corrected-laplacian 用无限制 Gauss linear（`src/turb.cu`）
- OF7 `fvSchemes`：`gradSchemes { default Gauss linear; limitedGauss cellLimited Gauss linear 1; }`；`div(phi,k/omega)` 是 `Gauss linearUpwind limitedGauss`（需要 limited 梯度），但 `CDkOmega`、F1、corrected laplacian 的 `fvc::grad(k/omega)` 用默认 **无限制 Gauss linear**。原有代码把限制后的 `gradK/gradOmega` 同时用于 CDkOmega/Laplacian 修正，导致 8924 簇 `CDkOmega` 错 67%（5.15e8 vs 1.58e9）及 F1 极小值区的差异。
- 修改：保留 `ctx->gradK/gradOmega` 为无限制 Gauss linear；另分配 `gradKlim/gradOlim` 仅给 `kDivLU`/omega divLU；拉普拉斯修正与 `kCDkOmega` 仍用无限制梯度。
- 对照 golden o4（同 outer）：
  - `mid_CDkOmega` maxRel **6.3e-4**、rms 3.5e-6；4912/8924/8925/8055/5763 相对差 ≤2.5e-14（与 golden 逐位一致）；`F1/F23/gamma/beta` 在同格也到机器精度。
  - 拉普拉斯/矩阵：`omegaEqn_pin.diag` rms 3.71e-4，4912 -0.54%、4913 -0.54%、4921 +0.06%、8924 -0.08%；`kEqn.diag` rms 7.67e-4，4912 -0.75%、4913 -1.13%、1696 -0.43%；`omegaEqn_pin.source` 4912 -2.25e-4、8924 -2.83e-3（其余目标 <3.5e-3）；`kEqn.source` 8924 -7.10%、8925 -2.26%、8055 -5.15%、5767 -6.92%，其余目标 <9e-4。upper/lower 除极小值格相对放大外 rms ~3e-3~4e-3。

### 4. omega 面级 wallFunction 快照验证
- `pre_k/pre_omega` 与 golden 逐单元完全一致（maxRel 0/1.5e-13）。
- 仅 wall patch（642 faces，nozzle_wall/nozzle_out/chamber_wall/mix_wall/diff_wall/cav_wall/lip_wall）：
  - `ypatch` maxRel 1.5e-13（逐面一致）；`wall_omega` 1.6e-16；`wall_k` 2.2e-16；`wall_nuw` maxRel **7.23e-3**@nozzle_wall（最大 abs 7.06e-7，仅个别墙面；原因是 muB/rhoB 用的边界 rho 与 golden `rho.b` 的微小差，待查，不影响 y/ω 主值）。
  - 邻壁单元 wallFunction 覆盖后的 `G`（`mid_G`）maxRel 15.85%@4920，主要来自 `G0` 里 `magGradUw` 受邻壁 U 误差影响；非壁格 G 差异来自 S2/GbyNu。
- 结论：面级 ypatch / nuw / omega_wall 主体已对齐；4912/4913/4921 与 8924/8925/8055 的 `wallfaces=0`，其剩余偏差不经 wallFunction 直接产生。

### 5. k/omega 簇剩余根因：上游 U 场误差放大到 gradU/S2/GbyNu
- 同 outer 输入 `pre_k/pre_omega` 已完全一致；`mid_S2/GbyNu` 差异（4912 -4.7%、8924 -11.6%、8925 -19.4%、8055 +5.8%、5767 +1.9%）在 Python 用双方 `gradU` 复算 S2/GbyNu 与 `mid_*` 完全相等，证明是 `gradU` 差，不是 S2/GbyNu 公式差。
- `gradU` 对称部分差来自 U 邻域误差：U 中心值在目标格仅 0.04%–0.6%，但邻域最大相对差 **4912 12.97%（maxAbs 16.7 m/s）、8925 11.44%、8924 2.86%、8055 0.25%**；U 全局 maxRel 37.97@cell1852 分量1、maxAbs 16.72@4920。高剪切区梯度 ~8e5 1/s，邻域 U 的少量误差即可造成 S2/GbyNu 5–20% 差异。
- 因此当前 k/omega 簇（k 6.4%@8924、ω 14.4%@4912）不是 kΩ 方程/矩阵/壁面函数剩余 bug，而是先要收窄 UEqn/pEqn 给的 U 场误差；`divU` 的差异同源（`fvc::div(phi)` 在局部是通量相消，phi 0.1% 差异可放出大相对差；但在 k/omega 源项中量级小，non-critical）。

### 6. Wilson/T-w 阈值簇：外层振荡与验收口径建议
- 对 1696/1975/15805/1600/1603/1621/1708 等格，golden 与 ours 的 `w` 均在 outer 间在 ~0.001 与 ~0.03 两态跳变（Wilson 凝结平衡双稳），且 ours 的切换相位与 golden 相差 1 个 outer；例如 golden o1..o4 @1696 = 1.729e-3, 1.431e-3, 0.03016, 1.344e-3；ours o0..o3 = 0.03037, 2.204e-3, 1.812e-3, 0.03079。1975 golden = 0.03004, 0.01460, 0.01459, 0.03003；ours = 0.03011, 0.01462, 0.03010, 0.01462。
- `T` 随 `w` 分支同步跳变（~380–423 K，单格 ~23 K）；pEqn 的 15805 偏差是所有 outer 都在 `w=1e-3` 阈值不同侧（golden 0.0009991 vs ours 0.0010046 → psi +17.4%、diag/source +17.3%），属离散分支悬崖，不是矩阵公式。
- 建议 M1 验收口径（需用户拍板）：按 golden final 与前一 outer 的 w 跳变/跨 `w=1e-3` 标记“阈值双稳格”，单独列表报告；主统计（不含阈值格）按 maxRel/abs 验收，阈值格只要求跟踪到同量级/分支不越界，不要求 final 相位逐个一致。若要求严格相位一致，需先消除 1e-3 级 w/psi 残差，当前不现实。
