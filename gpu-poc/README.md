# wsGpu — wetSteamFoam 单卡 GPU 求解器 M0/M1 PoC

2026-12-23 启动。目标：按规划文档 `docs/wetSteamFoam-GPU求解器规划.md` 的 M0 + M1 门禁，在 H200 NVL 上跑通
**真实 35,200 单元网格的一个完整 PIMPLE 外迭代**（装配 + 线性求解 + 物性 + 边界），分段计时，
并逐层与 OpenFOAM CPU 参考对照。M1 门禁：≤30 ms/外迭代立项，>100 ms 放弃。

## 1. 目录与运行环境

```
gpu-poc/
  README.md                    本文件
  docs/                        PoC_M1.md（M1 集成/计时报告）、num_ladder.md（数值阶梯）、
                               status_onepage.md（12-28 验收现状单页）、time_ledger.md（分段计时账本）、
                               S1_refdump.md / S3_fvops.md / S4_ldu.md / S5_thermo.md（子系统报告）、
                               wetSteamFoam-GPU求解器规划.md（M0–M4 规划与门禁）
  include/wsfv.h               数据模型与 FV/LDU 接口；wsthermo.h 物性接口；wsturb.h 湍流接口
  src/gpu_util.cu              设备内存/计时/杂项
  src/poc.cu                   M1 驱动：PIMPLE 单外迭代流水线 + 分段计时 + 场 dump
  src/meshio.cpp               S2: polyMesh/场文件读取 + 几何预计算
  src/fv.cpp, fv_kernels.cu    S3: FV 算子 + LDU 装配
  src/ldu.cpp, ldu_kernels.cu  S4: SpMV / symGS / PBiCGStab+DILU / CSR 微基准
  src/thermo.cu                S5: 物性/反解/平衡 psi / 混合修正 / Wilson 凝结（HEM 备用）
  src/turb.cu                  湍流 k-omega SST（含壁面函数）
  tests/test_*.cpp|cu          各模块自测（链接 lib/libwsfv.so）
  refdump/                     S1: OpenFOAM-7 插桩探针源码树 + gen_manifest.py
  tools/                       accept_metrics.py（验收指标）、run_accept.sh（门禁脚本）、
                               cmp_*/diag_* 分层对照与诊断脚本、*_findings.md 排查笔记
  results/                     accept_metrics_*.json/md/txt、bistable_cells_*.txt（验收输出）
  build.sh / build_s4.sh       nvcc -O3 -std=c++17 -arch=sm_90 构建（无 cmake）；产物 lib/libwsfv.so、bin/<name>
```

运行环境：单卡 H200 NVL（sm_90，显存 143 GB），CUDA 12.8（`/usr/local/cuda`，cuSPARSE 12），gcc 11.4，
无 cmake / AmgX / nsight compute。冻结算例：全局单域网格 35,200 单元 / 69,770 内部面 / 71,662 点
（OpenFOAM 湿蒸汽算例 `case_TVR_v9_open_D492_sst`，时刻 `0.0019616331` 重构为单域全局场；golden 场由
`refdump/` 探针在冻结副本上串行 1 步导出，约 1 GB 二进制 dump，不随仓库分发：规模约 1 GB）。

## 2. 运行环境事实（2026-12-23 复核）

- 128 核**满载**（2 个 64 进程 `wetSteamFoam03` 生产算例在跑）。CPU 侧只允许单核轻量运行（1 步参考 ~几十秒），
  不做 CPU 计时结论；GPU 空闲（H200 NVL 143,771 MiB，已用 52,961 MiB 是别人的 python 进程，**勿杀**，
  自己用量 < 2 GB）。
- 工具链：`/usr/local/cuda/bin/nvcc` 12.8（sm_90）、`/usr/local/cuda/lib64/libcusparse.so.12`、gcc 11.4。无 cmake/AmgX/perf。
- 算例 `case_TVR_v9_open_D492_sst` 的已落盘时刻：`0.00099788464`、`0.0019616331`（64 进程分区，每核 550 单元）。
  冻结副本里已用 `reconstructPar -time 0.0019616331` 重构出单域全局场（checkMesh：35200 cells / 69770 internal faces / 141430 faces / 71662 points）。
- frozen case 结构：`ref/case/{0,0.0019616331,constant,system,processor0..63}`；`constant/polyMesh` 是全局单域网格。
  `0.0019616331/` 内有：`p T rho w U k omega nut alphat phi Cp L S TSat`（ASCII，writePrecision 8）。
- `system/fvSolution`：`nOuterCorrectors 4; nCorrectors 2; nNonOrthogonalCorrectors 1; transonic yes; pMinFactor 1e-3; pMin 1e4; pMax 2e6;`
  relax：p 0.3、rho 0.05、U 0.5、h 0.5、w 0.5。求解器：p/pFinal = PBiCGStab+DILU (tol 1e-9/1e-10, relTol 0.02/0)；
  `(rho|U|h|w)Final`、`(k|omega)Final`、`(U|h|k|omega|w)` = smoothSolver symGaussSeidel（nSweeps 2，tol 1e-9 / relTol 0.05；Final 为 tol 1e-10 relTol 0）；`rho` = diagonal。
- `system/fvSchemes`：ddt Euler；grad `Gauss linear` + `limitedGauss cellLimited Gauss linear 1`；
  对流（U,h,K,k,omega,w）全部 `Gauss linearUpwind limitedGauss`；`div(phid,p)`、黏性项 `Gauss linear`；
  laplacian 全部 `Gauss linear corrected`；snGrad `corrected`；interpolation `linear`。
- 主循环（现行 12-16 源码，`~/ws/wetSteamFoam`，与知识库快照一致）：默认 `consistent=false` 走 `pEqn.H`，
  `transonic yes` 走跨音速分支；`pEqn.H` 注释掉了 `ddtCorr`；本地 `rhoEqn.H` 解矩阵并夹逼 rho∈[1e-3,1e4]。
- 已有 GPU 物性原型：`~/ws/gpuThermo/{kern.cu,wsgpu.h,libwsgpu.so}`（host 接口，每次调用 H2D/D2H；本 PoC 要改成设备常驻）。

## 3. 数据模型约定（详见 include/wsfv.h 注释）

- 全 double；网格 SoA：`owner[nFaces] neighbour[nInternalFaces] sf[3*nFaces] magSf cf[3*nFaces] cellC[3*nCells] vol[nCells] weight[nInternalFaces] deltaCoeff[nInternalFaces] corr[3*nInternalFaces]`；patch 带各自 `faceCells/deltaCoeff/weight/corr`。
- 场：`ScalarField{c[nCells] b[nBndFaces] bc[nPatches]}`，`VectorField` 交错 xyz 3 倍；`SurfaceField{f[nFaces]}`（`phi`）。
  `b[i]` 对应全局面 `nInternalFaces+i`，patch p 的 `b` 段起点 = `p.startFace - nInternalFaces`。
- `LduMatrix{diag[nCells], upper/lower[nInternalFaces], source[nCells]}`：**未除体积**的原始系数（OF lduMatrix 口径），
  `(Aψ)_i = diag_i ψ_i + Σ_{owner=i} upper_f ψ_nb + Σ_{neigh=i} lower_f ψ_own`，解 `Aψ=source`。
  OF 的 `UEqn.A()=diag/V`、`UEqn.H()=(source-offdiag·ψ)/V`。`LduVectorMatrix` 同上但 `source` 为 `[3*nCells]`。
- 张量（`gradV` 输出）`[9*nCells]`：`3*r+c = d(U_r)/d(x_c)`。
- 与 OF 的数值口径必须逐条对照 OF7 源码（服务器 `~/OpenFOAM/OpenFOAM-7/src/`），不得凭记忆。
  易错点：`makeWeights/makeDeltaCoeffs/非正交修正向量`的精确公式；`linearUpwind` 边界处理；`cellLimitedGrad` 限制器；
  `fvMatrix::relax`；`smoothSolver` 收敛判据与 `normFactor`；`lduMatrix` 的 `upper/lower` 与 owner/neighbour 对应关系；
  `corrected` snGrad 的边界 snGrad 公式（`nonOrthogonalCorrectors` 的显式修正项）。

## 4. 对照协议（四层，逐层过）

S1 的 OF 探针在冻结副本上用**串行 1 步（dt 固定 1e-7，不调步长）**从 `0.0019616331` 前进到下一时刻，导出：

- 几何 dump：`cellC vol cf sf magSf weight deltaCoeff corr`（内部+全部 patch）、patch 元数据；
- 初态场 dump：`p T rho w U k omega nut alphat phi he heGas/...` 以及 `psi mu alpha alphaEff` 等派生量；
- 算子 dump：`grad(p)`、`interpolate(rho)`、`interpolate(U)`、`linearUpwind` 面值、`snGrad(p)`、各方程矩阵 `diag/upper/lower/source`
  （`rhoEqn`、`UEqn`、`EEqn`、`pEqn` 每次非正交迭代）；
- 求解结果 dump：每步/各方程解出的 `rho U he p phi`，以及 `rAU HbyA phiHbyA rhorAUf phid`、`turbulence->correct` 后的 `k omega nut alphat`。

dump 格式：float64 裸二进制，文件名即变量名（`*.c`=单元、`*.f`=内部面、`*.b`=边界面、`*.allf`=全部面）。
GPU 侧同输入跑同一套量，逐元素比：目标相对误差 ≤1e-10（算子/矩阵），单外迭代场差随后续阶段放宽标准看量级。

## 5. 当前状态（2026-12-28）

- [x] 冻结副本 + 重构黄金场；S1 refdump 探针与 golden dumps（`docs/S1_refdump.md`、`docs/MANIFEST.txt`）
- [x] 接口头 `wsfv.h` / `wsthermo.h` / `wsturb.h`、`build.sh`、`gpu_util.cu`
- [x] S2 meshio（`src/meshio.cpp`）
- [x] S3 FV 算子 + LDU 装配（`docs/S3_fvops.md`，算子/矩阵逐元素 ≤1e-10 级）
- [x] S4 LDU / SpMV / symGS / PBiCGStab+DILU / CSR 微基准（`docs/S4_ldu.md`）
- [x] S5 thermo（`docs/S5_thermo.md`；本算例 Wilson 凝结，HEM 备用）
- [x] 湍流 k-omega SST（`src/turb.cu`，`tools/komega_findings.md`、`tools/eeqn_walldist_findings.md`、`tools/cyclic_eeqn_komega_analysis.md`）
- [x] PoC 集成：真实 35,200 单元网格完整 PIMPLE 外迭代 + 分段计时（`docs/PoC_M1.md`、`docs/time_ledger.md`、`docs/num_ladder.md`）
- [x] 验收门禁固化：`tools/run_accept.sh <tag>` → `tools/accept_metrics.py` → `results/accept_metrics_<tag>.*`，
      固定 golden 末态映射、阈值/跳变格单列（ext15 为 2678 格 / 0.2029% 体积）、湿/干单元与凝结量、质量/能量守恒残差
- [ ] **M1 立项判定：HOLD**。ext15 同物理时刻（t=0.0019617331，1 步 4 outer）主统计 relL2：
      p 1.46e-4、T 2.86e-4、rho 1.18e-4、U 5.44e-4、he 7.48e-5、k 3.50e-4、omega 1.16e-2（94.3% 来自 cell 4912 单点）、
      w 3.15e-3、psi_wet 4.31e-4、mu 1.00e-3、alpha 8.28e-4；湿/干分支不一致 1 cell；凝结量 relDiff 3.67e-4；
      质量 relDiff 2.5e-11；质量守恒残差 ours 1.6e-13 vs golden 4.7e-11
- [ ] 20 步口径（① 1 时间步 20 outer vs ② 20 物理时间步 × 4 outer）与多步 golden：待拍板
- [ ] GPU 全链路计时结论（M1 ≤30 ms/外迭代门禁）：数值核对优先，计时结论后置

详见 `docs/status_onepage.md`。数值口径：`src/` 与 OpenFOAM-7 源码逐条对照；验收只比主统计 relL2/p50/p95/p99、
阈值/跳变格单列、湿干单元数、凝结量与守恒残差，不以单点 maxRel 或近似反推驱动修改。
