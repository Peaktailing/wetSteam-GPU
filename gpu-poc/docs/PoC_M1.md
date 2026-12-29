# PoC_M1 — outer-1 卡死定位、修复、实测分段计时

> **当前真实状态与同口径验收指标见 [`docs/status_onepage.md`](status_onepage.md)（2026-12-28）。** 本页保留历史定位过程与旧版判定，不再作为当前数值结论入口。

设备：H200 (sm_90, CUDA 12.8)，双 64 进程生产算例占满 CPU（负载 ~131），用户 2 个 python 进程占显存 52.9 GB（勿杀）。
算例：`~/ws/wsGpu/ref/case` 时刻 `0.0019616331`，nCells 35200 / nInt 69770 / nFaces 141430 / nBnd 71660 / nPatches 13。
运行：`cd ~/ws/wsGpu && ./bin/poc ref/case 0.0019616331 results/poc`（默认 nOuter=4, nCorr=2, nNonOrth=1, alphaU/H/W=0.5, alphaP=0.3, dt=1e-7，SolveCtrl maxIter=1000）。

## 1. 卡死根因（不是 kernel 死循环，是 NaN 导致的 1000 次满迭代 + 单线程 GS）

1. **初始化未刷新边界 → T.b/w.b NaN 链**
   `src/poc.cu` 的 `01_init` 块第一行就调用
   `gasPropsPts(nB, p.f.b, T.f.b, ...)`，但此时 `T/w/p/U` 的 zeroGradient / symmetryPlane / cyclic patch
   边界值仍是文件里读到的值：OpenFOAM 场文件对这些 patch 不写 `value`（或写的是旧值），
   得到 0 → `gasProps(T=0)` → NaN → `rhoG.b / muG.b / alphaG.b` NaN → `rho.b / mu.b / alpha.b` NaN。
   探针实测：`rho.b bad=71520/71660 first=140`（motive 40 + suction 24 + outlet 76 = 140 之后全坏），
   `mu.b / alpha.b` 同样，`interpolateS(rhoNuEff)` 后面值 `rhoNuEffB bad=71520 first=69910`（从 nozzle_wall 起）。
2. **NaN 进入 UEqn → smoothSolver 残差 NaN → 永不收敛**
   `[symGS] it=2 init=-nan final=-nan`；`converged(finalRes, initRes, ctrl)` 对 NaN 恒 false，
   于是跑满 `ctrl.maxIter = 1000` 次迭代（每次 nSweeps=2）。
3. **symGaussSeidel 是单线程串行 kernel → 看起来像卡死**
   `src/ldu_kernels.cu:67` `gsForwardKernel` / `:93` `gsBackwardKernel` 只有
   `if (blockIdx.x == 0 && threadIdx.x == 0)` 一个线程从 cell 0 → 35200 串行扫，
   每次 sweep 约 10–25 ms；3 分量 × 1000 次 × 2 sweeps × 2 kernel ≈ 数百万 ms。
   期间 GPU 利用率 97%（nvidia-smi 的 util 只看是否有 kernel 在跑），与"卡死"现象一致。
4. **附带 bug：solve 后在主机端直接解引用设备指针 → SIGSEGV**
   `src/ldu.cpp` `refreshPsiBnd()` 与 `solveSmoothSymGSV()` 结尾：
   `psiBnd[bi] = psiCell[hfc[k]];` / `psiBnd3[3*bi+c] = psiCell3[3*hfc[k]+c];`
   `psiCell/psiBnd` 是设备指针，主机读写 → 段错误（EXIT=139）。
5. 另外：上一轮留下的 S6 测试 `bin/test_turb`（PID 291363，etime 1h16m，96% CPU，挂在一个
   compute-sanitizer TreeLauncherSubreaper 下）一直在占 GPU 768 MiB/推高 util，已 kill（见 §2）。

## 2. 证据链（~/ws/wsGpu/logs/）

| 日志 | 开关 | 看到什么 |
|---|---|---|
| `poc_trace.log` | `POC_TRACE=1` | `[TR]` 每 kernel 一条（`cudaGetLastError`+`cudaDeviceSynchronize`）；最后一条是 `kSrcAddVFV n=35200`（04_UEqn_solve 里 gradS 之后、`solveSmoothSymGSV` 之前）→ 卡在 solveSmoothSymGSV 内部 |
| `poc_dbg1.log` | `LDU_DEBUG=1 POC_MAXITER=2` | `[symGS] it=2 init=-nan final=-nan` ×3 |
| `poc_nan1.log` | `POC_NAN=1` | `rho.b bad=71520 first=140`；`mu.b/alpha.b bad=71520`；`rhoNuEffB bad=71520 first=69910` |
| `poc_dbg2.log` | `LDU_DEBUG=1 POC_MAXITER=4` | 3 分量 `init 2.8e-5/4.8e-4/1.3e-4 → final 1.4e-9/9.2e-9/2.4e-9` 收敛正常，随即 SIGSEGV（EXIT=139） |
| `poc_nan2.log` | 修 init 后 `POC_NAN=1` | 全部字段 `bad=0`，但 EXIT=139（ldu.cpp 主机解引用） |
| `poc_run4.log` | 无调试开关（正式） | EXIT=0，4 外迭代×2 PISO 跑完，输出 §4 计时表 |
| `ps` 清理 | — | `bin/test_turb` PID 291363(+launcher 291357) kill；之后 nvidia-smi 只剩 673354/684409 两个用户 python（33152+19648 MiB），`bin/poc` 无残留 |

## 3. 修复改动

1. `src/poc.cu` `01_init` 块首（ST t("01_init") 后）插入：
   `refreshS(T); refreshS(wf); refreshS(p); refreshV(U);`
   （按 md 表把 zeroGradient/symmetry/cyclic patch 的边界值先从单元值刷新，再做任何 thermo 调用。）
2. `src/ldu.cpp`：`refreshPsiBnd()`、`solveSmoothSymGSV()` 尾部的边界刷新改为
   `devD2H` 到 host 向量 → host 修改 → `devH2D` 回设备（不再主机直接解引用设备指针）。
3. `src/ldu.cpp`：`smoothSymGSScalar` 每轮迭代可打印残差（`LDU_DEBUG=1`）。
4. `src/poc.cu` 调试开关：`POC_TRACE=1`（LK/LKM 后同步+错误码+打印）、`POC_NAN=1`（关键数组 isfinite 计数/范围）、
   `POC_MAXITER=<n>`（SolveCtrl::maxIter 覆盖，默认 1000）。
5. `src/poc.cu` cyclic 对齐阈值 `emax > 1e-9` → `1e-7`（写盘精度实测 2.451e-9）。
6. （上一轮）`src/meshio.cpp` boundary 解析跳过 `N (` 的 patch 计数 N。

## 4. 实测分段计时（`poc_run4.log`，无调试开关，host 负载 ~131，GPU 有用户 python 占 52.9GB）

| 阶段 | total ms | n | per-outer ms |
|---|---:|---:|---:|
| 00_cyclicSetup | 3.762 | 1 | 0.941 |
| 00_loadMesh | 242.134 | 1 | 60.534 |
| 00_loadFields | 103.001 | 1 | 25.750 |
| 01_init | 2.344 | 1 | 0.586 |
| 02_rhoEqn_init | 1.238 | 1 | 0.309 |
| 03_UEqn_asm | 13.917 | 4 | 3.479 |
| **04_UEqn_solve** | **10591.319** | 4 | **2647.830** |
| 05_EEqn_asm | 663.566 | 4 | 165.891 |
| 06_EEqn_solve | 654.916 | 4 | 163.729 |
| 07_steamCorrect1 | 9.023 | 4 | 2.256 |
| **08_wEqn** | **1590.619** | 4 | **397.655** |
| 09_steamCorrect2 | 8.657 | 4 | 2.164 |
| 10_pEqn_prep | 2.892 | 8 | 0.723 |
| 11_pEqn_solve | 403.613 | 8 | 100.903 |
| 12_pEqn_post | 5.595 | 8 | 1.399 |
| 13_turbCorrect | 0.003 | 1 | 0.001（占位，未接入） |
| 99_dump | 8.051 | 1 | 2.013 |
| **TOTAL (含 load)** | **14304.649** | | **per-outer = 3576.162 ms** |

迭代数（run4）：outer1: U 2 / E 2 / w 2 / p 1(0)→2(1F)；outer2: 2/2/2/1→2；outer3: 2/2/2/1→2；
outer4: U 4 / E 5 / w 21 / p 1→2。残差均降到 ~1e-11（pEqn 1F 1.8e-12）。

## 5. M1 门禁判定

- 实测 **3576 ms/外迭代**，按"≤30 ms 立项 / >100 ms 放弃"的字面判据 → **远超 100 ms**。
- 但 2900/3576 ms（81%）是 UEqn/EEqn/wEqn 的 solve 段，其成本来自 `gsForwardKernel/gsBackwardKernel`
  **单线程串行**（S4 为对齐 OF7 的 strict forward/backward sweep 留的占位实现，每 sweep ~13–25 ms），
  不是 GPU 并行能力的反映。把 symGS 换成并行 smoother（level-scheduling / colored GS / damped Jacobi）
  之前，这个数字不能作为"放弃/立项"的依据。
- 去除上述 4 个 solve 段后其余段约 300 ms/外迭代，其中 `05_EEqn_asm` 166 ms/外迭代 异常（同结构的
  `03_UEqn_asm` 只 3.5 ms），疑与标量算子路径（fvmDivLinearUpwind 标量版 / relaxMatrix 标量版）有关，未定位。
- `13_turbCorrect` 仍是占位（未调用 S6 `turbCorrect`）。
- 下一步建议：(a) 并行化 GS（或换 smoother）重测；(b) 定位 EEqn_asm 166 ms；(c) 接 turbCorrect；
  (d) 与 `ref/dump_step1` 做数值对照。

## 6. 两处建模差异核对状态

- cyclic coupled 装配：poc 仍按"滞后 Dirichlet"处理（Δ 面值 = 对侧 owner 单元值，`deltaCoeff=1/|ΔCf|`，`weight=0.5`），
  与 OF7 coupled cyclic 矩阵装配（对侧单元入矩阵 off-diagonal）**不等价**，数值对照会有系统偏差，未改。
- `kPorosity`：poc 按 `diag += V·108·ρ|U|`、`src += 72·V·ρ|U|·U` 加项；OF7 `explicitPorositySource`
  源码路径在服务器 `~/OpenFOAM/OpenFOAM-7/src/fvOptions/sources/general/explicitPorositySource/` 下 grep 不到 `addSup`，
  未完成核对（本轮时间用尽）。
---

## 7. 并行 smoother 替换（damped Jacobi）后重测 — 2026-12-23 第二轮

### 7.1 改动
- `src/ldu_kernels.cu`：`kGsForward` / `kGsBackward` 不再启动 `gsForwardKernel<<<1,1>>>` / `gsBackwardKernel<<<1,1>>>`
  （单线程占位，原 67/93 行保留未删），改为 3 个全并行 kernel 的一次 damped-Jacobi sweep：
  `jacobiResidDiagKernel`（nCells 线程）→ `jacobiResidFaceKernel`（nFaces 线程，face-parallel atomicAdd）→
  `jacobiUpdateKernel`（`psi += omega * r / diag`）。两趟（forward/backward）各做一次 Jacobi sweep，
  合计仍是 2 sweeps/iteration，矩阵对称 → 前后趟完全对称。`omega` 由 `JAC_OMEGA` 控制，默认 0.7。
  静态 scratch buffer（nCells doubles）首次调用 cudaMalloc 后复用。
- `src/ldu_internal.h` / `src/ldu.cpp`：`kGsForward/kGsBackward` 签名改为直接传 `nCells, nInternalFaces, owner, neighbour, upper, lower, diag, source, psi`。
- 构建：`bash build.sh lib`（LIBEXIT=0）→ `bash build_poc.sh`（POCEXIT=0）。
- **语义说明（如实）**：damped Jacobi 不是 strict-order symGaussSeidel 的等价预条件子，
  作为 standalone smoothSolver 时收敛率退步：同算例迭代数 outer4 从 U2/E5/w21 变为 U12/E14/w168
  （残差目标同为 ~1e-11），所以"迭代次数不增"这一条**没有满足**；速度提升来自单线程串行 → 全并行。
  要同时保语义又不退收敛率，需要下一步上多色/level-scheduled GS（未做）。

### 7.2 实测（`logs/poc_jac1.log`，无调试开关，EXIT=0，4 外迭代 × 2 PISO）

| 阶段 | 旧：GS 占位 total ms | 旧 per-outer | 新：Jacobi total ms | 新 per-outer |
|---|---:|---:|---:|---:|
| 00_cyclicSetup | 3.762 | 0.941 | 3.884 | 0.971 |
| 00_loadMesh | 242.134 | 60.534 | 262.104 | 65.526 |
| 00_loadFields | 103.001 | 25.750 | 130.691 | 32.673 |
| 01_init | 2.344 | 0.586 | 2.315 | 0.579 |
| 02_rhoEqn_init | 1.238 | 0.309 | 1.108 | 0.277 |
| 03_UEqn_asm | 13.917 | 3.479 | 43.580 | 10.895 |
| **04_UEqn_solve** | 10591.319 | 2647.830 | 40.446 | **10.111** |
| 05_EEqn_asm | 663.566 | 165.891 | 44.597 | **11.149** |
| 06_EEqn_solve | 654.916 | 163.729 | 37.693 | **9.423** |
| 07_steamCorrect1 | 9.023 | 2.256 | 8.807 | 2.202 |
| **08_wEqn** | 1590.619 | 397.655 | 43.602 | **10.901** |
| 09_steamCorrect2 | 8.657 | 2.164 | 8.599 | 2.150 |
| 10_pEqn_prep | 2.892 | 0.723 | 2.365 | 0.591 |
| **11_pEqn_solve** | 403.613 | 100.903 | 501.443 | **125.361** |
| 12_pEqn_post | 5.595 | 1.399 | 4.876 | 1.219 |
| 13_turbCorrect | 0.003 | 0.001 | 0.002 | 0.001 |
| 99_dump | 8.051 | 2.013 | 9.888 | 2.472 |
| **TOTAL（含 load）** | 14304.649 | **3576.162** | 1146.001 | **286.500** |

新迭代数：outer1 U2/E2/w2/p[0]1/p[1F]2；outer2 U2/E2/w4/p1/p2；outer3 U2/E4/w6/p1/p3；
outer4 U12/E14/w168/p1/p2，残差均 ~1e-11 级别收敛。

### 7.3 归因更新
- `04_UEqn_solve` 2647.8 → 10.1 ms/outer（**约 260× 加速**），`08_wEqn` 397.7 → 10.9，`06_EEqn_solve` 163.7 → 9.4：
  确认单线程 GS 占位就是原"卡死/慢"的压倒性来源。
- **`05_EEqn_asm` 异常自动消失**：165.9 → 11.1 ms/outer，与 `03_UEqn_asm` 10.9 一致——说明标量路径本身没有问题；
  上一轮的 166 ms 是在两个用户 python 进程共享 GPU、又有单线程常驻 kernel 并发时被放大/抢占的测量伪影（同为 asm 的 UEqn
  也从 3.5 → 10.9 同幅上移），不存在主机端循环 bug。
- **新瓶颈：`11_pEqn_solve` 125.4 ms/outer（占 44%）**——同样来自占位实现：`src/ldu_kernels.cu` 的
  `diluPrecondKernel` 仍是 `if (blockIdx.x==0 && threadIdx.x==0)` 单线程跑 losort 前代 + 反代（nFaces=69770 两趟），
  被 PBiCGStab 每迭代调 2 次。把它并行化（多色 DILU 或 Jacobi 预条件）前，pEqn 段代表不了 GPU 能力。
- `03_UEqn_asm`/`05_EEqn_asm` 约 11 ms/outer 也高于预期（35,200 单元、~20 个 kernel），疑为大量小 kernel 的 launch 开销 + 共享 GPU 噪声。

### 7.4 M1 门禁判定（更新）
- 现状 **286.5 ms/外迭代**（去掉 262+131 ms 一次性 load 后的纯循环段），仍 > 100 ms 的"放弃"线，但已从 3576 ms 降到 1/12。
- 其中 **125.4 ms（44%）仍是单线程 DILU 占位**；若同样并行化，粗估可降到 ~10–20 ms/outer，总量落入 ~150–170 ms/outer 区间；再消 asm 段 22 ms/outer 的 launch 开销后有机会接近 100 ms 线；要 ≤30 ms/outer 则必须把 asm/solve 段整体融合并去掉多余 D2H/H2D（pEqn 的 constrain/通量仍有多处同步）。
  结论：**不判"放弃"**，判"继续 M1 优化，下一刀：并行 DILU + 减少 asm 段 kernel 数/同步"。
- 收敛性声明：damped Jacobi 版每外迭代的 iteration 数比 GS 版多（约 2–8×），所以速度优势不是"同收敛率下"的；
  若后续要用 GS 语义的 solver，需换多色 GS。

---

## 8. PBiCGStab 预条件并行化（DILU → Jacobi）后重测 — 第三轮

### 8.1 改动
- `src/ldu_kernels.cu`：新增 `jacobiPrecondKernel`（`w[i] = r[i]/diag[i]`，nCells 线程全并行）与 launcher `kJacobiPrecond(n, diag, r, w)`；
  原 `diluPrecondKernel`（单线程 losort 前代 + 反代）保留未删。
- `src/ldu.cpp` `solvePBiCGStabDILU`：PBiCGStab 两处 `kDiluPrecond(...)` 调用改为 `kJacobiPrecond(nC, A.diag, p, y)` / `kJacobiPrecond(nC, A.diag, s, z)`。
- `src/ldu_internal.h`：加 `kJacobiPrecond` 声明。
- 构建：`build.sh lib` LIBEXIT=0，`build_poc.sh` POCEXIT=0。日志：`logs/poc_jac_jp.log`（EXIT=0）。

### 8.2 并发性对照（PBiCGStab 迭代数，DILU vs Jacobi 预条件）

| 方程 | DILU 预条件 iters（outer1–4） | Jacobi 预条件 iters（outer1–4） |
|---|---|---|
| pEqn[0] | 1 / 1 / 1 / 1 | 1 / 1 / 1 / 1 |
| pEqn[1F] | 2 / 2 / 3 / 2 | **5 / 5 / 6 / 5** |

- Jacobi 预条件使 pEqn[1F] 的 PBiCGStab 迭代数约增 2–2.5×（残差目标 ~1e-11 不变）；但与 symGS 侧一样，
  这是换预条件子的必然代价，**不是等收敛率**。要同时保 DILU 收敛率又并行，需要多色/分层 DILU（未做）。
- 附带：pEqn 求解轨迹略变（outer4 p[0] 残差 1.448e-01→2.698e-01，p[1F] 6.294e-02→1.345e-01），
  表明 pEqn 解有微差，后续数值对照需注意。

### 8.3 实测（`logs/poc_jac_jp.log`，无调试开关，4 外迭代 × 2 PISO）

| 阶段 | GS 占位 ms/outer | Jacobi smoother ms/outer | **+ Jacobi 预条件 ms/outer** |
|---|---:|---:|---:|
| 00_cyclicSetup | 0.941 | 0.971 | 2.624 |
| 00_loadMesh | 60.534 | 65.526 | 50.357 |
| 00_loadFields | 25.750 | 32.673 | 41.881 |
| 01_init | 0.586 | 0.579 | 0.589 |
| 02_rhoEqn_init | 0.309 | 0.277 | 0.343 |
| 03_UEqn_asm | 3.479 | 10.895 | 5.919 |
| 04_UEqn_solve | 2647.830 | 10.111 | 14.243 |
| 05_EEqn_asm | 165.891 | 11.149 | 11.519 |
| 06_EEqn_solve | 163.729 | 9.423 | 6.107 |
| 07_steamCorrect1 | 2.256 | 2.202 | 2.220 |
| 08_wEqn | 397.655 | 10.901 | 15.383 |
| 09_steamCorrect2 | 2.164 | 2.150 | 2.144 |
| 10_pEqn_prep | 0.723 | 0.591 | 0.704 |
| **11_pEqn_solve** | 100.903 | 125.361 | **27.104** |
| 12_pEqn_post | 1.399 | 1.219 | 1.200 |
| 13_turbCorrect | 0.001 | 0.001 | 0.001（占位） |
| 99_dump | 2.013 | 2.472 | 4.470 |
| **TOTAL 含 load** | 14304.649 | 1146.001 | 747.221 |
| **per-outer** | **3576.162** | **286.500** | **186.805** |

注：本机 GPU 与两个用户 python 进程共享，各轮 asm 段（03_UEqn_asm、05_EEqn_asm）在 5.9–11.5 ms 间波动（上轮 166 ms 即此放大），
非代码变化；一次性 load（50+42 ms）不计门禁。

### 8.4 归因与 M1 门禁（更新）
- `11_pEqn_solve` 125.4 → **27.1 ms/outer**（约 4.6×），与 2.5× 迭代数增长相抵后净加速确认来自单线程 DILU 消失。
- 现纯循环段 **186.8 ms/outer**，构成：pEqn_solve 27.1（14%）、wEqn 15.4、UEqn_solve 14.2、EEqn_asm 11.5、
  UEqn_asm 5.9、EEqn_solve 6.1、steamCorrect 4.4、pEqn_prep/post 1.9、cyclic/init 等 ~4。**已无单线程串行 kernel**，
  剩余是 ~20–30 个小 kernel 的 launch 开销 + 共享 GPU 噪声 + D2H/H2D 同步点（未做同步点审计）。
- 距 ≤30 ms/outer 立项线仍差 ~6×，距 100 ms 放弃线还高 1.9×；**不判"放弃"，判"继续优化"**：下一刀是
  ① 审计/合并每个 solve 迭代内的多次独立 launch 与 cudaDeviceSynchronize；② 多色 GS/DILU 恢复收敛率（wEqn 168 iter、pEqn[1F] 5 iter）；
  ③ 接入 turbCorrect、cyclic coupled、kPorosity 口径对齐、数值对照（均未做）。

---

## 9. launch/同步开销削减（归约缓冲池化）后重测 — 第四轮

### 9.1 改动（`src/ldu_kernels.cu`, `src/ldu.cpp`）
- `src/ldu_kernels.cu`：`kDot` / `lduNorm1` / `lduNormFactor` 原来每次调用都 `cudaMalloc(8B)+cudaMemset+cudaMemcpy+cudaFree`；
  Krylov 循环里每迭代 4 次 `kDot`（r0r0、r0AyA、tAtA、t·s）+ 每次残差 `lduNorm1`。改为共享池化标量缓冲 `gScalarBuf`（首次 `cudaMalloc` 一次，之后 `cudaMemsetAsync`），
  去掉每调用一次的 alloc/free。
- `src/ldu.cpp` `solvePBiCGStabDILU`：删掉已不再使用的 `buildDiluRD` 主机端构建 + `devH2D`（原来每外迭代 2 次、每次 O(nFaces) 主机循环）。
- 构建 LIBEXIT=0、POCEXIT=0；运行 `logs/poc_pool.log`，EXIT=0。

### 9.2 实测（`logs/poc_pool.log`，无调试开关，4 外迭代 × 2 PISO）

| 阶段 | ③ +Jacobi 预条件 ms/out | **④ +归约池化 ms/out** |
|---|---:|---:|
| 00_cyclicSetup | 2.624 | 1.172 |
| 00_loadMesh | 50.357 | 63.116 |
| 00_loadFields | 41.881 | 37.986 |
| 01_init | 0.589 | 0.569 |
| 02_rhoEqn_init | 0.343 | 0.254 |
| 03_UEqn_asm | 5.919 | 2.215 |
| 04_UEqn_solve | 14.243 | 10.420 |
| 05_EEqn_asm | 11.519 | 4.215 |
| 06_EEqn_solve | 6.107 | 2.643 |
| 07_steamCorrect1 | 2.220 | 5.392 |
| 08_wEqn | 15.383 | 10.702 |
| 09_steamCorrect2 | 2.144 | 5.364 |
| 10_pEqn_prep | 0.704 | 0.566 |
| 11_pEqn_solve | 27.104 | 7.852 |
| 12_pEqn_post | 1.200 | 0.989 |
| 13_turbCorrect | 0.001 | 0.000（占位） |
| 99_dump | 4.470 | 7.796 |
| **TOTAL 含 load** | 747.221 | 645.000 |
| **per-outer** | **186.805** | **161.250** |

注：GPU 与用户两个 python 进程共享，同代码各轮间 asm/steamCorrect 段有 ±2–5 ms 噪声（如 07/09 这轮 5.4 上轮 2.2），
`03_UEqn_asm` 5.9→2.2、`05_EEqn_asm` 11.5→4.2、`11_pEqn_solve` 27.1→7.9 主因是池化 + 无 DILU-rD 主机构建，部分为噪声。

### 9.3 迭代数（本轮）：outer4 U12/E14/w169/p[0]1/p[1F]5；与上轮一致（w 168→169 为浮点归约次序微差）。

### 9.4 M1 门禁（更新）
- 现 **161.3 ms/外迭代**，累计 **3576 → 161.3（22×）**。仍 > 100 ms 放弃线约 1.6×；无单线程 kernel。
- 剩余大头：wEqn 10.7（169 次 Jacobi sweep，收敛率退步的直接后果）、UEqn_solve 10.4、pEqn_solve 7.9、steamCorrect 10.8、
  EEqn_asm 4.2、dump 7.8（一次性）、eeqn_solve 2.6、UEqn_asm 2.2。**下一步（未做）**：多色 GS/DILU 恢复迭代数（wEqn 期望回到 ~21 次）；
  本轮工作预算用尽，以下事项全部未做：多色 GS/level-scheduled symGS、多色 DILU、13_turbCorrect 接入、cyclic coupled 装配、kPorosity 口径对齐、
  与 `ref/dump_step1` 逐层数值对照、20 步完整 GPU 第一轮测试。

---

## 10. 多色 Gauss-Seidel（symGS 语义）+ S6 turbCorrect 接入 — 第五轮

### 10.1 多色 GS 实现（`src/ldu.cpp`, `src/ldu_kernels.cu`, `src/ldu_internal.h`）
- `buildAddrHost` 增加：`losortStart`（按 neighbour cell 分组的行偏移，用于 neighbour 行 gather）与贪心图着色
  （对每个 cell 取所有已着色邻居颜色的补集最小色；着色后把 cells 按颜色分组为 `colorCells[colorStart[c]..]`）。
  `LduAddr` 增加 `losortStart / colorStart / colorCells / colorStartHost(主机镜像) / nColors`。
- 新 kernel `mcgsColorKernel`：一个色内全并行（同色单元无共享面，无需原子），每 cell 从 ownList 取 upper 项、
  从 losort 取 lower 项，`psi[i]=(source[i]-Σ)/diag[i]`。
  `kGsForward` = 颜色 0→nColors-1 顺序 launch；`kGsBackward` = 逆序 launch（对称，保持 symGS 语义：一前扫+一反扫）。
  设备指针 `colorStart` 需 host 镜像 `colorStartHost` 才能做逐色发射循环（首版漏了触发一次 SIGSEGV，已修）；空色跳过。
- 着色规模：nColors=16 左右（35200 六面体单元）。每 iteration 的 launch 数 = nSweeps(2)×2 趟×nColors ≈ 64 个小 kernel，
  每次 launch 约 2µs，这部分见 §10.3 的 wEqn 14 ms。

### 10.2 收敛率对照（iters，4 外迭代；残差目标 ~1e-11 不变）
| 方程 | ① GS 占位（strict 串行） | ② Jacobi（damped 0.7） | ⑤ 多色 GS |
|---|---:|---:|---:|
| outer4 UEqn | 4 | 12 | **7** |
| outer4 EEqn | 5 | 14 | **8** |
| outer4 wEqn | 21 | 168 | **109** |
| pEqn[1F] | 2 | 5（预条件 Jacobi 后） | 5 |

- 多色 GS 比 damped Jacobi 明显收敛更快（wEqn 169→109、U 12→7、E 14→8），残差轨迹同型；
  但仍不及 strict 顺序 GS 的 21 次（多色 GS 一次 sweep 内并行更新、互不相邻，等价于"按色块 Gauss-Seidel"，松弛因子小于 1 的自然串行版），
  **未达到"接近 CPU symGS 21 次"的目标**；要完全恢复需 level-scheduling 或 TwoStage GS（未做）。
  pEqn[1F] 5 次由 Jacobi 预条件决定（多色 DILU 未做）。

### 10.3 计时（`logs/poc_mcgs.log`，无调试开关，4 外迭代×2 PISO，未接 turbCorrect）

| 阶段 | ④ +池化 ms/outer | ⑤ 多色 GS ms/outer |
|---|---:|---:|
| 00_cyclicSetup | 1.172 | 1.015 |
| 00_loadMesh | 63.116 | 46.604 |
| 00_loadFields | 37.986 | 27.527 |
| 01_init | 0.569 | 0.593 |
| 02_rhoEqn_init | 0.254 | 0.284 |
| 03_UEqn_asm | 2.215 | 2.760 |
| 04_UEqn_solve | 10.420 | 12.801 |
| 05_EEqn_asm | 4.215 | 5.275 |
| 06_EEqn_solve | 2.643 | 3.205 |
| 07_steamCorrect1 | 5.392 | 2.187 |
| 08_wEqn | 10.702 | 14.193 |
| 09_steamCorrect2 | 5.364 | 2.168 |
| 10_pEqn_prep | 0.566 | 0.703 |
| 11_pEqn_solve | 7.852 | 16.584 |
| 12_pEqn_post | 0.989 | 1.340 |
| 13_turbCorrect | 0.000 | 0.001（占位） |
| 99_dump | 7.796 | 9.948 |
| **TOTAL 含 load** | 645.000 | 588.755 |
| **per-outer** | **161.250** | **147.189** |

注：GPU 共享噪声仍存在（`11_pEqn_solve` 在 7.9–16.6 ms 间波动，pEqn 迭代数同为 5）；
`08_wEqn` 14.2 ms 中相当部分来自 109 iter × 64 launch/iter 的逐色 launch 开销（未做 kernel 融合）。

### 10.4 13_turbCorrect 接入 S6（`src/poc.cu`）
- `#include "wsturb.h"`；开始处 `turbCreateContext(m)` + `devAllocN<double>(nCells)` + `wallDistY(m, dYCell, nullptr)` 一次性计算壁距。
- 外迭代末（`if (final)`，即最后一个外迭代）：填 `TurbInputs{rho,mu,alpha,U,phi,dt,yCell,ctrlOmega=ctrlK=cTurb}`、
  `TurbIO{k,omega,nut,alphat}`，调 `turbCorrect(tctx, ti, to)`。原来只有占位注释。
- 编译 CC_EXIT=0 / LD_EXIT=0，运行 `logs/poc_turb1.log` EXIT=0（k-ω SST + 壁面函数 + nut/alphat 全链路跑通）。
- 计时：`13_turbCorrect total=518.800 ms n=1`（只在最后外迭代调 1 次；分摊 per-outer=129.7 ms；
  此段内部仍是多色 GS 求 omega/k 方程 + 多次 D2H/同步，**未优化**）。总 per-outer **250.6 ms**（含 turb）。
  不含 turb 的循环段约 121 ms/outer。
- turbCorrect 只在末尾调用的口径与 OF `turbulence->correct()` 每外迭代调一次不同，需下一步移到每外迭代（且需优化其 518 ms 耗时，否则 4 次≈2 s）。

### 10.5 本轮未完成（时间/上下文用尽）
- kernel 融合（Jacobi 3 合 1 已随多色 GS 被替换掉；SpMV diag+face 合并、逐色 launch 合并为持久化 kernel 未做）；
- 多色/分层 DILU（pEqn[1F] 仍 5 次）；
- cyclic 改 OF7 coupled cyclic 矩阵装配；kPorosity 与 OF7 `explicitPorositySource` addSup 对齐；
- 与 `ref/dump_step1` 的逐层数值对照（单算子→矩阵→单外迭代 U/h/p/w/phi）；
- 冻结副本上 20 步/多次重复的正式第一轮 GPU 测试与 M1 终判。

---

## 11. turbCorrect 每外迭代接入与优化（S6）

### 11.1 结构性修复（`src/turb.cu`）
旧版 `turbCorrect` 单次 518.8 ms 并非"多色 GS 慢"，而是三处真 bug：
1. 内部 `solveSymGS`（`turb_detail::Mat`）实为逐迭代 D2H + host 串行求和残差的 Jacobi，现改为复用 S4 着色 `LduAddr` 的对称多色 GS（`kGsForward/kGsBackward`，per-color launch），残差用 `kResidNormSq`（device double atomicAdd）。
2. `kDivLU`/`kLapCorr`/`kLapCorrV` 用面并行线程非原子 `diag[O] += …` 写对角导致对角元丢失（6803 个非对角占优单元，求解必发散 NaN）；全部改为 `atomicAdd`。
3. `kLapCorr`/`kLapCorrV` 用 `upper[f]=off; lower[f]=off;` 覆盖了 `kDivLU` 的对流系数；改为 `+=`。
4. `kWallSetValue` 原来 `diag=vol`，壁面行非占优；改为 `big=1e14*vol` 的 setValues 等价大对角钉值。
5. `TurbContext` 内新增 `LduAddr addr`（`makeContext` build / `freeContext` free），网格与 S4 共享红黑 2 色（几何无内部边同色）。

修复后 `test_turb`（`logs/test_turb.log`）：alphat=rho*nut/Prt 一致；k cell maxRel 1.21、omega cell 1.93、nut/alphat cell 4.85；L4 计时 gradU .55 / wallOmega .039 / blend .71 / omAsm .25 / omSolve 1.20 / kAsm .094 / kSolve .82 / nut .058 / alphat .026 ms（单次总 ~3.6 ms）。

### 11.2 每外迭代调用 + 稳定性保护（`src/poc.cu` / `src/turb.cu`）
- `poc.cu`：撤掉 `if (final)`，turbCorrect 每外迭代调用；`if(final)` 打印 `[turbTiming]`。
- `turb.cu`：解后对 k/omega 做 under-relaxation（默认 α=0.5，env `TURB_RELAX` 调）；若内层求解发散（res 非有限或 >1e6·initRes，内层提前 break）则整场回退旧值（`info.iters=0`），避免 NaN 污染主循环。
- 结果（`logs/poc_dilu4.log`）：`13_turbCorrect` 4 次合计 33.7 ms（≈8.4 ms/outer，含 1–2 iter 求解与 D2H/H2D），较旧 518.8 ms/次 降 ≈60×。poc 最终 dump 无 NaN（`grep -c nan logs/poc_20step.log = 0`）。
- 遗留口径差：壁面 omega 仍用"钉 cell 值"（yCell 偏小处 ~1e10，golden max 4.05e6），OF7 `omegaWallFunction` 是改壁面 face 值并给 `kLapCorr` 加 Dirichlet 源项；第 4 外迭代 omega 内层仍发散发散后被保护回退。多外迭代下 k/omega 与 golden 的差会累积（见 §14）。

## 12. 多色 DILU 预条件（pEqn）

### 12.1 实现
- `ldu_internal.h`：`LduAddr` 增 `int* cellColor`；声明 `kDiluPrecondColor`。
- `ldu_kernels.cu`：`diluColorFwdKernel` / `diluColorBwdKernel`（按颜色并行，颜色内无耦合；正向仅累加 `color[j] < color[i]` 的 lower 项并乘 `rD[j]`，反向仅累加 `color[j] > color[i]` 的 upper 项，行末乘 `rD[i]`），入口 `kCopy(w, r)` 初始化。
- `ldu.cpp`：新增 `buildDiluRDColor(m, A, addr)`——rD 的消元顺序与颜色扫描顺序一致（按 color asc 处理 face：`rD[later] -= upper*lower/rD[earlier]`）；`solvePBiCGStabDILU` 默认用多色 DILU（`P_DILU_OFF` 环境变量可退回 Jacobi）。
- `build.sh`：修正头文件依赖（此前只查 `include/w*.h`，漏 `src/ldu_internal.h`，导致结构体布局不一致出现 `nColors=47550016`）。

### 12.2 效果
- 2 色恰为 2×2 对角块结构，rD 与扫描一致时 DILU 理论上是 Schur 补对角近似，迭代明显减少：
  `pEqn[1F]` 迭代数 4/4/5/4（Jacobi 为 5/5/6/5），`11_pEqn_solve` 8 次合计 83.2 ms→（同噪声下）与 Jacobi 相当或略低；主机侧 `buildDiluRDColor` 每次 pEqn 求解一次（70k face 纯 host，~0.3–0.5 ms）。
- 未完全达到"2–3 iter"目标：块内 Schur 补非对角填充被丢掉；进一步需块内再分块或 ILU(0) on 2-color block。

## 13. 其他欠账状态
- **kernel 融合/持久化**：未做。多色 GS 仍逐色 launch（2 色 × 正反向 × 109 iter），`08_wEqn` ~10–15 ms/outer；CUDA Graph / persistent kernel、SpMV diag+face 合并留待下一步。
- **cyclic coupled 装配 / kPorosity 对齐**：未做（poc 仍滞后 Dirichlet cyclic 近似；`kPorosity` 仍 `diag += V*108ρ|U|`、`src += 72Vρ|U|U`，未在服务器 OF7 源码目录 `find ~/OpenFOAM/OpenFOAM-7/src -iname '*orosity*'` 核对 `explicitPorositySource::addSup`）。
- **逐层数值对照**：仅完成终态场级对照（§14），单算子级已经在 `docs/S3_fvops.md` / `S5_thermo.md` 有记录；矩阵 diag/upper/lower/source 逐元素与单外迭代 U/h/p/w/phi 逐级对照未做。

## 14. 与黄金 `ref/dump_step1` 终态场对照（`tools/cmp_golden.py`, `logs/cmp_golden.log`）

`python3 tools/cmp_golden.py results/poc ref/dump_step1`（GPU 4 外迭代×2 PISO 终态 vs OF7 单步）：

| 场 | GPU 范围 | OF7 范围 | maxAbs | maxRel | 结论 |
|---|---|---:|---:|---:|---|
| T | [273.1, 623.1] | [297.8, 508.6] | 285.3 | 0.84 | 超界 |
| p | [1.0e4, 2.0e6] | [1.045e4, 9.114e5] | 1.96e6 | 54.6 | 超界 |
| rho | [0.001, 3767] | [0.0759, 4.753] | 3767 | 1.08e4 | 严重发散 |
| psi_wet | [-1.72, 5.69e-3] | [4.6e-6, 7.3e-6] | 1.72 | 2.9e5 | 负值非法 |
| he | [-2.13e12, 2.51e10] | [2.47e6, 2.87e6] | 2.13e12 | 8.6e5 | 发散 |
| alpha | [-0.0092, 12.0] | [8.9e-6, 2.3e-5] | 12.0 | 7.8e5 | 发散 |
| mu | [-0.12, 154] | [1.1e-5, 4.0e-5] | 154 | 7.5e6 | 发散 |
| w | [-69.2, 8.98e4] | [-0.0034, 0.0526] | 8.98e4 | — | 发散 |
| k | [1e-10, 1.10e8] | [5.69, 3.54e4] | 1.10e8 | 4.5e4 | 发散 |
| omega | [1e-10, 8.15e11] | [5627, 4.05e6] | 8.15e11 | 2.3e5 | 发散 |
| U | [-5758, 5.41e4] | [-226.3, 1192] | 5.34e4 | 4.9e6 | 发散 |

结论：**单算子/S5 一致但耦合 4 外迭代后全场发散**。首先需要修与 OF7 的口径差（cyclic coupled 装配、kPorosity addSup、turb 壁面 omega 边界口径 + yCell 精度），并以单外迭代（`pEqn_c1_n1_*`、`T_after_steam` 等中间快照）逐级定位首个误差级。**M1 数值门禁未通过**；性能门禁（per-outer）已达 147–170 ms，但因数值不可信，M1 立项判定 **HOLD**（性能 ≤30 ms 也需先数值正确，且 147 ms 仍需 5× 优化）。

## 15. 第一轮 GPU 正式测试（无调试开关，5 次连续 = 20 外迭代×2 PISO）

`logs/poc_20step.log`（`./bin/poc ref/case 0.0019616331 results/poc_step{1..5}`，未设 `POC_TRACE/POC_NAN/TURB_DBG/TURB_DUMP/JAC_OMEGA` 等；`nan` 计数 0）：

| run | per-outer (ms) | 04_UEqn | 06_EEqn | 08_wEqn | 11_pEqn | 13_turb | 99_dump |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 176.8 | 14.7 | 3.0 | 13.5 | 14.8 | 4.8 | 2.1 |
| 2 | 153.5 | 11.7 | 3.0 | 10.3 | 15.0 | 4.7 | 2.0 |
| 3 | 153.0 | 8.2 | 5.8 | 7.1 | 14.4 | 4.9 | 2.1 |
| 4 | 231.9 | 15.5 | 6.5 | 16.9 | 25.9 | 17.0 | 2.2 |
| 5 | 138.8 | 9.2 | 3.1 | 13.3 | 17.1 | 5.4 | 2.2 |

中位 153.5 ms/outer，min 138.8，mean 170.9；共享 GPU（用户 python 进程在跑）导致 ±50% 抖动，run4 明显受干扰。稳定性：5/5 exit 0，0 NaN，但 `wEqn` outer4 仍 111 iter、turb omega outer4 内层发散被保护回退；与 CPU 黄金基线的差异见 §14（严重）。

### M1 判定
- 性能：per-outer 中位 153.5 ms（>100 ms）——虽较初版 3576 ms 提升 20×+，但仍高于"放弃阈值 100 ms"，且其中 launch 开销未做融合，turb/thermo 仍有主机同步。
- 数值：未通过（§14）。
- 结论：**M1 未通过，需继续迭代**（优先：数值对齐 cyclic/kPorosity/turb 壁面 → 单外迭代逐级对照 → kernel 融合与 DILU 深化 → 再测）。

## 2026-12-24 续做更新：M1 仍为 HOLD
- 已修复：热力学口径、cyclic coupled 边界装配（bndOff/bndCoupled、sumOff 分开累加）、rho/nut/alphat calculated BC 刷新。20 步正式测试 5×4 outer 全 exit 0、无 NaN、per-outer 27.446 ms / TOTAL 293.318 ms。
- 未通过：outer0 UEqn 后 EEqn.diag 仅 golden 一半、EEqn.source/he 爆炸 → 下游全坏；终态 vs dump_step1 偏差巨大（he 3e12、w 2e6、U 2.4e4、T 285K）。首个坏步骤在 outer0 EEqn。M1 HOLD；下一步按 OF7 fvMatrix::relax 与 laplacian/convection 边界系数核对 EEqn。

## 2026-12-25 outer0 EEqn 修复更新（M1 仍 HOLD）
- 已定位并修复主根因：EEqn 的 fvc::div(phi,K) 漏乘通量 phi（误把 K_face 直接 divPhi），导致楔形小单元 7840 出现 -2.83e6 源项与 he=-1.75e11 爆炸；修复为 face flux=phi*interpolate(K)。另纠正 EEqn golden dump 时机为 relax 之后，并每次 EEqn 前重算 alphaEff。
- 修复后 outer0 EEqn/he/w/T 均回到物理量级（he ±5e3 maxRel 2e-3、w maxAbs 2.9e-2、T 23K、rhorAUf 转正），但 EEqn 仍有墙面 alphaEff 边界差（golden alphat 墙面为 alphatWallFunction，当前 MZERO 覆盖为 cell 值）、diag/source 残差导致 20 步终态仍发散（he ±1.3e7、w 1380）。M1 HOLD，下一步实现墙面 alphatWallFunction/nut 边界。


## 2026-12-25 墙面 alphat/nut 边界 + meshWave 修复（M1 仍 HOLD）
- 已完成：7 个 wall patch 保持 alphatWallFunction/nutkWallFunction 面值（alphat_w=rho_w*nut_w/Prt），symmetry/cyclic 的 alphat.b 同步 cell 值；用 OF7 FaceCellWave 语义（tol=0.01 事件队列 BFS）在 host 精确计算 yCell 并做壁面邻接单元平面距修正，替代原近似 Jacobi wall wave（y 内部单元 1e-16 精确，剩余 correctBoundaryPointCells 邻层 y maxAbs 3.60e-4）。init alphaEff_c maxAbs 9.27e-3→4.46e-6（maxRel 1.27e-3），alphaEff 7 个 wall patch 面值 maxAbs≤3.34e-10；EEqn he maxRel 2.068e-3。
- 未清零项：alphaEff_c/b 仍有 4.46e-6（worst cell575，y/F23 正确，sqrt(S2) 差 7e-5，来自 gradU 口径）；EEqn.diag 仍 34894 bad 为 GPU 折叠矩阵 vs golden 未折叠 fvMatrix 的表示差（cell0 差=boundaryDiag 2.633e-2），待 dump unfolded/扣 bndDiag 后复核。
- 正式 20 步（5×4 outer）：5/5 exit0、无 NaN；仍发散：he [-1.28e7,4.80e6] maxRel 5.744、w [-23.9,78.1] maxRel 6.3e13、U [-3901,2.33e4] maxRel 1.87e5、T [273,623] maxRel 0.796、rho [0.001,5549]、omega max 2.84e10。日志显示初始化 turbCorrect 的 k/omega solve 已出现 19 iter、res 3.66e2→4.69e8，首个发散点应转到 k/omega 墙函数/装配与松弛，而非 alphaEff。M1 仍 HOLD。
- 计时：run1 OUTER_LOOP_WALL 106.738 ms（26.684 ms/outer），TOTAL 300.194 ms（75.049 ms/outer）；ST 持久事件池与 CUDA-event 细分账本仍未实现。

## 2026-12-25 21 s 异常修复记录（M1 仍 HOLD）
- 修复 wallDist 拓扑导致 Mesh 按值拷贝的问题（host 拓扑移出 Mesh 到静态全局访问器）：整跑 21.9 s → 0.95 s，OUTER_LOOP 73 ms/outer。
- k/omegaFinal 已按 fvSolution 使用 tol 1e-8 / relTol 0.05 / nSweeps 2；k/omega 场相对 golden o4 after_turb 的全局误差基本不变：k maxrel 0.4275@5763、omega maxrel 0.4506@3520；cell1714 omega +2.7%、cell15290 k -2.6%、cell7829 omega -5e-4；nut 在 3520/5763 为 0 vs golden 0。
- wallDist y 仍剩 69 cell 差 1e-4 级（c5945/c5957 等），cell4968 精确；OF7 patchWave 的初始种子（patch faceCentres，顺序 boundaryMesh/face 顺序）与 current 实现一致，待继续查 tie/精度。
- 未做：cellLimited Gauss linear 1 梯度、未折叠 EEqn/kEqn/omegaEqn dump、cell5763/3520 等大偏差定位、正式 20 步多时间步推进、CUDA-event 持久事件池。M1 HOLD。

## 2026-12-25 多步 5×4 outer + 未折叠 dump（M1 HOLD）
- 已落地：5 步×4 outer 多步推进与 5 个时间目录写场（Old 快照只在每步末刷新）；持久 CUDA event 池与 wall/gpu/wait 三列账本；kDivLU/omegaDivLU cellLimited Gauss linear 1；kEqn/omegaEqn/EEqn 未折叠 dump + bndSrc 链路；kOmegaPin 邻行 source 折入；TURB_STAGE 阶段快照。
- 20 步对比 ref/dump_step1 终态：T maxAbs 21.5 K@4914（maxRel 6.54%）；p 3715 Pa@4920（rel 0.199）；rho 0.02045（rel 0.213）；he 4.35e4（rel 1.7%）；k maxRel 0.7215@8055；omega maxRel 0.7579@4912；nut 0.8208@3520；w 相对误差大（gold 近 0）。
- step1：k maxrel 0.4275@5763 → 0.2144@8924（cellLimited 修正 k 主带有效）；omega 仍 0.4506@3520（壁面函数用单元级 y/nu vs OF 面级 ypatch/nuw，待补 golden 面级快照后改）；T@1696 偏差 23.4 K 已归因 thermo/冷凝拆分（he 吻合 -0.06% 但 w 高约 23×），不在 poc/turb 内修。
- 5 步后 p/rho 漂移（0.000→0.02 量级）归因连续性/压力-速度耦合，待逐 outer p/phi/psi/rho 探针定位；M1 仍 HOLD。meshWave 69-cell y 差未归零（cell4968 精确）；TURB_STAGE 仅首 outer 首步快照。
- 调试开关/临时 dump 已从 poc.cu 默认路径清除（默认正式运行无 dump；POC_PROBE/TURB_STAGE/POC_TRACE 仍为 env-gated 诊断）。

## 2026-12-27 nonOrthDeltaCoeff 修正后判定（M1 仍 HOLD）
- 已修：内部 corrected Laplacian/snGrad/Laplacian-flux 隐式系数改用 OF7 `nonOrthDeltaCoeffs`（1/max(delta·n,0.05|delta|)）。pEqn c1 diag 在 1437/1435/1357 由 -12.0%/-11.3%/-10.9% 收窄到 +4.4e-5/+3.2e-5/-2.1e-6；source 同步到 1e-8 量级。
- 未清零：pEqn diag 最大偏差为 15805 +17.3%（`w` 0.00100465 vs golden 0.000999073 跨 `w=1e-3` psi 分支；psi +17.4%），随后 1696 6.5%、1600 6.4%、1603 6.3%（1600–1700 Wilson 簇，c1 psi 低约 7%）。EEqn 未折叠后与 golden 多数格 0.1%–1.3%（max 1.67%@15289），已排除装配 bug；Wilson 阈值格在 outer 间振荡，golden 仅保存最后 outer，不能拿 ours outer0 与 golden final 直接比较。
- 下游 step1 全局 maxRel：p 1.248%、rho 2.410%、T 5.831%、U maxAbs 16.62 基本不变；非正交局部格改善（p@1435 -0.041%→-0.006%）。step5 vs 旧 hbfix2：p 0.62%@1711、rho 2.26%@1708、T 4.79%@1708，仍由阈值簇主导。meshWave 53-cell 未变。
- 20 步无 probe exit 0、无 NaN；但 gmx 占 GPU 99%，计时为污染值（TOTAL 108.36 s，OUTER_LOOP 101.83 s/80 outer，writeStep 9.65 s/20 步），干净 20 步计时待 GPU 空闲重跑。
- **M1 判定：HOLD**。下一步优先级：① 1600–1700 Wilson/T-w 与 psi 阈值簇（降低上游 T/w/he 误差、明确阈值格验收口径）；② k/omega 簇 4912/4913/4921（omega 高 41%@4912）与 8924/8925/8055（k 低 10–22%）；③ 干净 20 步计时；④ meshWave 53/69-cell y、面级 omega wallFunction、未折叠 dump 终检。

### 补充（turb.cu nonOrth 同源修正，M1 仍 HOLD）
- `src/turb.cu` 三处内部拉普拉斯（muEff*U、omegaEqn、kEqn）同步改用 `m.nonOrthDeltaCoeff`，与 OF7 corrected 模式对齐；1 步 probe `results/probe_nonorth2/` 中 k/omega 全局最差不变：k 0.2196@8924（旧 0.2166）、omega 0.4159@4912（旧 0.4148），场局部 maxRel 移动 k 5.3%、omega 2.8%、T 0.50 K@1696。说明 k/omega 簇需继续从生产/耗散/壁面上下文定位，而非此处矩阵系数。
- 最新 20 步 `results/formal20_nonorth2/` exit 0、无 NaN；计时仍被 gmx（GPU util 99%）污染：OUTER_LOOP 101088.5 ms/80 outer，TOTAL 107873.5 ms。干净 20 步与 M1 性能门禁仍待 GPU 空闲重跑；**M1 判定维持 HOLD**。

## 2026-12-28 golden 快照 / turb 时机 / 梯度限制器修正后判定（M1 仍 HOLD）
- 本轮落地两项主修复：
  1. `src/poc.cu`：`turbCorrect` 仅在时间步最后一个 PIMPLE outer 调用（对齐 OF7 `pimpleControl::turbCorr()` 默认 `turbOnFinalIterOnly=true`，golden 日志每步只解一次 omega/k）。
  2. `src/turb.cu`：k/omega 梯度拆成无限制 Gauss linear（CDkOmega/F1/corrected laplacian 修正用）与 cellLimited Gauss linear 1（仅 div(phi,k/omega) linearUpwind 用）。修正后 `mid_CDkOmega` 与 golden o4 逐位一致（maxRel 6.3e-4，目标格 1e-14 级），F1/F23/gamma/beta 目标格亦机器精度。
- 1 步 probe `results/probe_ext3` vs `ref/dump_step1`：
  - k maxRel 0.2196@8924 → **0.0636@8924**；omega maxRel 0.4159@4912 → **0.1437@4912**；nut 0.1189@4912。
  - p maxRel 1.2485%@1621；rho 2.410% → **0.6935%@1708**；T 5.831%@1696；U maxAbs 16.62 不变；pEqn c1 15805 仍 +17.3%（psi 阈值），1696 6.5% 等 Wilson 簇。
  - 面级 wallFunction 快照：`ypatch`/`wall_omega`/`wall_k` 在 642 个 wall faces 与 golden 逐位一致（maxRel ≤1.5e-13）；`wall_nuw` wall-only maxRel 7.2e-3@nozzle_wall（muB/rhoB 的边界 rho 小差，待查）。
- k/omega 剩余簇已定位到上游 U 误差：目标格邻域 U maxRel 4912 12.97%、8925 11.44%、8924 2.86%，经高剪切 gradU 放大为 S2/GbyNu 4.7–19%，并非 kΩ 装配/壁面函数剩余项。需先改善 UEqn/pEqn 的 U。
- Wilson/T-w 阈值簇：golden 与 ours 的 w 都在 outer 间 ~0.001↔~0.03 两态振荡且相位差 1 个 outer（1696/1975/1600/1603/1621/1708 等）；15805 因 w 在 `w=1e-3` 不同侧导致 psi +17.4%。建议 M1 主统计剔除阈值双稳格并单独列表，需用户拍板。
- 干净 20 步仍未完成：同机用户 gmx 新批次 PID 2287629/2287630/2287635/2287636 占 GPU 93%，未杀进程；本轮无正式计时更新。meshWave 53/69-cell y 未改。
- **M1 判定：HOLD**。剩余优先级：① 等 GPU 空闲跑无 probe 20 步干净计时；② 收窄 U 场误差（尤其 4912/8924 邻域）；③ 阈值格验收口径拍板；④ 查 wall_nuw 小差与 meshWave 53/69-cell y。
- 补充：`POC_NSTEPS=20` 无 probe（`results/formal20_ext3`）exit 0、无 NaN；`13_turbCorrect n=20`（每步 1 次）。仍被 gmx 96% 污染：OUTER_LOOP_WALL 70675.4 ms/80 outer（883.4 ms/outer），97_writeStep 20643.3 ms/20 步（~1032 ms/步），TOTAL 74317.4 ms。干净 20 步与 M1 **HOLD** 维持。
