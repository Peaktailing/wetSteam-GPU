# S1 refdump 探针与单步 golden 数据报告

## 1. 任务与产出

在只读现行求解器 `~/ws/wetSteamFoam` 旁构造插桩副本 `~/ws/wsGpu/refdump/wetSteamFoamRefDump`，从冻结黄金时刻 `0.0019616331` 起，串行、固定步长 `dt=1e-7` 跑 1 步（PIMPLE 4 次外迭代 × 2 次压力校正），把几何、初态场、FV 算子、各方程矩阵与解后场逐级落盘为裸 float64 二进制，供 H200 NVL（sm_90, CUDA 12.8）GPU 侧逐元素比对。

输出目录 `~/ws/wsGpu/ref/dump_step1`：

- 二进制数据文件 317 个，外加 `patches.txt`（patch 元数据）、`log`（求解器 Info 日志）；`MANIFEST.txt`（文件名/字节数/元素数/口径/含义）单独列于清单；
- 数据总字节 211,217,712（不含 MANIFEST.txt）；
- 壁面距离场 `y = wallDist::New(mesh).y()` 在外迭代前 dump 为 `y.c`/`y.b`，`turbulence->correct()` 后复 dump 一份 `y_after_turb.c`/`y_after_turb.b`；两份逐字节一致（y 不随湍流修正变化）。

探针源码与本报告、清单在云主机规范目录的对应位置：

- 源码树：`wsGpu/refdump/wetSteamFoamRefDump/`
- 清单：`wsGpu/docs/MANIFEST.txt`
- 清单生成脚本：`wsGpu/refdump/gen_manifest.py`（在服务器 dump 目录上运行，可重算）

## 2. 网格与边界

checkMesh / polyMesh 实读：

| 量 | 数值 |
|---|---|
| nCells | 35,200 |
| nInternalFaces | 69,770 |
| nFaces | 141,430 |
| nBndFaces | 71,660 |
| nPoints | 71,662 |
| nPatches | 13 |

patch 顺序与面数（与 `patches.txt` 一致，`.b` 边界段即按此顺序拼接）：

| idx | name | type | nFaces |
|---|---|---|---|
| 0 | motive_inlet | patch | 40 |
| 1 | suction_inlet | patch | 24 |
| 2 | outlet | patch | 76 |
| 3 | nozzle_wall | wall | 88 |
| 4 | nozzle_out | wall | 36 |
| 5 | chamber_wall | wall | 126 |
| 6 | mix_wall | wall | 176 |
| 7 | diff_wall | wall | 130 |
| 8 | cav_wall | wall | 80 |
| 9 | axis_rod | symmetryPlane | 478 |
| 10 | lip_wall | wall | 6 |
| 11 | cyclicMinus | cyclic | 35,200 |
| 12 | cyclicPlus | cyclic | 35,200 |

## 3. 二进制口径

全部裸二进制，无文件头、无填充；IEEE float64 小端；单元/面索引（owner、neighbour）为 int32 小端。

后缀约定（与 `include/wsfv.h` 一致）：

| 后缀 | 范围 | 标量长度 | 向量长度 |
|---|---|---|---|
| `.c` | 单元中心 | nCells=35,200 | 3·nCells，交错 xyz |
| `.f` | 内部面 | nInternalFaces=69,770 | 3·nInternalFaces |
| `.b` | 边界面，按 patch 顺序拼接 | nBndFaces=71,660 | 3·nBndFaces |
| `.allf` | 全部面，内部面在前、patch 面在后 | nFaces=141,430 | 3·nFaces |

矩阵分量（未除体积的原始 LDU 系数，OF lduMatrix 口径）：

- `<tag>.diag`：对角元，nCells；
- `<tag>.upper`：上邻面元，nInternalFaces；对角矩阵时未分配，写 0 字节空文件；
- `<tag>.lower`：下邻面元，nInternalFaces；同上；
- `<tag>.source`：右端项，nCells；向量矩阵（UEqn）为 3·nCells 交错 xyz。

LDU 装配关系：`(Aψ)_i = diag_i·ψ_i + Σ_{owner=i} upper_f·ψ_nb + Σ_{neigh=i} lower_f·ψ_own`，解 `Aψ = source`。OF 的 `UEqn.A() = diag/V`，`UEqn.H() = (source − offdiag·ψ)/V`。

## 4. dump 分组

完整逐文件清单见 `MANIFEST.txt`。分组汇总：

| 分组 | 文件数 | 内容 |
|---|---|---|
| 几何 | 13 | `C.c V.c Cf.allf Sf.allf magSf.allf weights.f/.b deltaCoeffs.f/.b corr.f/.b owner.allf neighbour.f` |
| 初态场与算子 | 46 | 初态 `p T rho w U k omega nut alphat phi he heGas psi_gas psi_wet mu alpha alphaEff muEff y`；算子 `grad_p interpolate_rho interpolate_U interpolate_psigas div_phi snGrad_p` |
| 方程矩阵 | 76 | `rhoEqn`（纯对角）、`UEqn`（向量矩阵）、`EEqn`；`pEqn_c1…c8` × `n0/n1` 各 4 分量（diag/upper/lower/source） |
| 压力修正 pEqn 场 | 152 | 每次压力修正的 `rAU UEqn_A HbyA rhorAUf phiHbyA`；`n0/n1` 的 `p phid`；`n1`（最终非正交迭代）的 `phi U rho` |
| 求解后标签场 | 30 | `w_after_cond`、`T/psi_wet/rho/mu/alpha_after_steam`、`rho_after_rhoEqn`、`rho_after_corrRho`、`U_after_UEqn`、`he_after_EEqn`、`alphaEff_f`、`k/omega/nut/alphat_after_turb`、`y_after_turb` |
| 其它 | 2 | `log`、`patches.txt` |

pEqn 标签：`pEqn_c<k>_n<m>_<field>`，k=压力修正序号（1..8，4 外迭代 × 2 校正），m=非正交序号（0 首次 / 1 最终，nNonOrthogonalCorrectors=1）。

## 5. 重跑步骤

服务器（hpc-node hpc-rhel.example，hpcuser 账户），仅经 Windows 环境 ssh 执行：

```bash
source ~/OpenFOAM/OpenFOAM-7/etc/bashrc
# 注意：bashrc 返回非 0，不要用 set -e / set -u 包裹

# 1. 部署探针源码树（vm 打 tgz → FileBatchUpload 得 URI → 服务器解压）
curl -sSL '<URI>' | tar xzf - -C ~/ws/wsGpu/refdump

# 2. 编译（产物 EXE 绝对路径在 Make/files）
cd ~/ws/wsGpu/refdump/wetSteamFoamRefDump && wmake

# 3. 清 dump 目录；删除上一步残留的下一时刻目录（否则 latestTime==endTime 会空跑）
rm -rf ~/ws/wsGpu/ref/dump_step1
mkdir -p ~/ws/wsGpu/ref/dump_step1
rm -rf ~/ws/wsGpu/refdump/case1step/0.0019617331

# 4. 串行跑 1 步（单进程，不 mpirun）
cd ~/ws/wsGpu/refdump/case1step
REFDUMP_DIR=~/ws/wsGpu/ref/dump_step1 \
  ~/ws/wsGpu/refdump/bin/wetSteamFoamRefDump > ~/ws/wsGpu/ref/dump_step1/log 2>&1
```

算例 `case1step` 由冻结算例 `~/ws/wsGpu/ref/case` 复制 `0`、`0.0019616331`、`constant`、`system`（不含 processor*）后补丁 `controlDict`：`startFrom latestTime`、`endTime 0.0019617331`、`writeInterval 1`、`adjustTimeStep no`、`deltaT 1e-7`（maxCo/maxDeltaT 原值保留，adjustTimeStep 关闭后不生效）。

两个已踩过的运行约束：

- 运行时必须先 `source` bashrc，否则找不到 `libwetSteamSystem.so`，退出码 127；
- 复跑前若残留上一步落盘的 `0.0019617331` 目录，`latestTime` 等于 `endTime`，求解器立即退出、只写初态 dump；必须先删该时刻目录。

## 6. 运行结果与数值核对

- 本机满载（两个生产 `wetSteamFoam03` 各 64 进程），探针单核短任务：ExecutionTime 11.14 s，ClockTime 14 s。该数字只作环境参考，不做 CPU 性能结论。
- 下一时刻落盘目录：`~/ws/wsGpu/refdump/case1step/0.0019617331/`，场文件 `Cp L S T TSat U alphat k nut omega p phi rho uniform w`。
- 初态与冻结黄金场文件逐元素核对：`p / rho / T / w` 与 `0.0019616331/` 内 ASCII 场对比最大绝对差 0.0，无 NaN、无 Inf。

初态单元场数值范围（探针实测，非估算）：

| 场 | 最小值 | 最大值 | 单位 |
|---|---|---|---|
| p | 1.0453e4 | 9.1141e5 | Pa |
| rho | 0.075069 | 4.7534 | kg/m³ |
| T | 296.97 | 508.60 | K |
| w | −0.0034234 | 0.052409 | 无量纲 |
| he | 2.4648e6 | 2.8722e6 | J/kg |
| k | 5.6935 | 3.5414e4 | m²/s² |
| omega | 5.6272e3 | 4.0523e6 | 1/s |
| y | 3.725e-5 | 0.062124 | m |
| mu | 1.0978e-5 | 4.0137e-5 | kg/(m·s) |
| alpha | 8.9709e-6 | 2.2851e-5 | kg/(m·s) |
| psi_gas | 4.2690e-6 | 7.3459e-6 | 1/Pa |
| psi_wet | 4.4027e-6 | 7.5689e-6 | 1/Pa |
| U | −226.26 | 1192.0 | m/s |
| phi | −1.0022e-4 | 8.0062e-5 | 面通量 |

## 7. 与任务书/预期不符的发现

1. **湍流模型**：`constant/turbulenceProperties` 配置为 RAS `kOmegaSST`（不是 Wilcox 06）。k/omega 在对象库注册名为 `k`/`omega`，压缩湍流基类不暴露 `k()`/`omega()` 访问器，探针经 `mesh.lookupObject<volScalarField>("k"/"omega")` 取值。
2. **凝结模型为 Wilson，不是 HEM**：`condensationModel Wilson`；系数 `WilsonLine 0.97`、`wTau 1e-4`、`wMax 0.4`、`wRelax 0.25`；算例中不存在 `wRateMax` 字段。本步 w 最大 0.0524，未触达 wMax 0.4；初态 w 有轻微负值（−0.0034），属松弛与数值噪声。
3. **物性包**：`hePsiThermo / pureMixture / IAPWSIF97 transport / IAPWSIF97meta thermo / IAPWSIF97metaGas EOS / specie / sensibleEnthalpy`；饱和曲线 IAPWS95；液相 H2O；摩尔质量 18.0153。
4. **数值保护**：
   - `rhoEqn` 求解后把 rho 夹逼到 `[1e-3, 1e4]`，保证 IF97 反解在合法区间；
   - `pressureControl` 把 p 限制在 `[pMin 1e4, pMax 2e6]`（pMinFactor 1e-3）；
   - 压力在压力修正后 `p.relax()`；松弛因子：p 0.3、rho 0.05、U 0.5、h 0.5、w 0.5。
5. **rhoEqn 是纯对角矩阵**：`fvm::ddt(rho)` 只贡献对角，`fvc::div(phi)` 进源项；`upperPtr_/lowerPtr_` 未分配。探针用公开 `hasUpper()/hasLower()` 守卫，缺省时写 0 字节空文件，避免直接访问空指针触发 lduMatrix abort。
6. **phi 边界格式**：所有 patch 上 phi 为 calculated 类型，面内存放的是面通量（rho U·Sf 量纲）；`.allf` 内部面在前、patch 面在后，与 owner/neighbour 口径一致。
7. **fvOptions**：`explicitPorositySource` 多孔区 `outDuct`（cellZone，684 单元），DarcyForchheimer，`f=(36 36 36)`、`d=0`；本步仅作为显式源项进入对应方程，未进矩阵装配。
8. **离散格式（fvSchemes 实读）**：ddt Euler；grad `Gauss linear` + `limitedGauss cellLimited Gauss linear 1`；对流 `div(phi,U/h/K/k/omega/w)` 全部 `Gauss linearUpwind limitedGauss`；`div(phid,p)` 与黏性项 `Gauss linear`；laplacian 全部 `Gauss linear corrected`；interpolation `linear`；snGrad `corrected`；wallDist method `meshWave`。
9. **线性求解器（fvSolution 实读）**：p/pFinal = PBiCGStab + DILU（tol 1e-9/1e-10，relTol 0.02/0）；`(rho|U|h|w)Final`、`(k|omega)Final`、`(U|h|k|omega|w)` = smoothSolver symGaussSeidel（nSweeps 2）；rho = diagonal。PIMPLE：nOuterCorrectors 4、nCorrectors 2、nNonOrthogonalCorrectors 1、transonic yes。

## 8. 边界条件清单（实读 boundaryField）

- **p**：motive_inlet totalPressure；suction_inlet、outlet fixedValue；各 wall zeroGradient；axis_rod symmetryPlane；两个 cyclic。
- **T**：motive/suction fixedValue；outlet inletOutlet；wall zeroGradient；axis symmetry；cyclic。
- **rho**：全部 calculated；axis symmetry；cyclic。
- **w**：motive/suction fixedValue；outlet inletOutlet；wall zeroGradient；axis symmetry；cyclic。
- **U**：motive/suction pressureInletVelocity；outlet pressureInletOutletVelocity；wall noSlip；axis symmetry；cyclic。
- **k**：motive fixedValue；suction/outlet inletOutlet；wall kqRWallFunction；axis symmetry；cyclic。
- **omega**：motive fixedValue；suction/outlet inletOutlet；wall omegaWallFunction；axis symmetry；cyclic。
- **nut**：wall nutkWallFunction；其余 calculated；axis symmetry；cyclic。
- **alphat**：wall compressible::alphatWallFunction；其余 calculated；axis symmetry；cyclic。
- **phi**：全部 calculated；axis symmetry；cyclic。

## 9. 未覆盖项与后续核对点

- 本步为单域串行；未做 MPI 分区与重构场比对。
- 冻结黄金目录未落盘 `he`（混合物比焓在内存由物性包反解）；初态核对已覆盖 p/rho/T/w，U/k/omega/nut/alphat/phi 由同一时间目录加载。U 字段文件 ASCII 向量表解析脚本本次未跑通，数值范围以探针 dump 实测为准。
- GPU 侧复算时需逐条对照 OF7 源码核对：`makeWeights/makeDeltaCoeffs/非正交修正向量` 精确公式、linearUpwind 边界处理、cellLimitedGrad 限制器、`fvMatrix::relax`、smoothSolver 收敛判据与 normFactor、lduMatrix upper/lower 与 owner/neighbour 对应关系、corrected snGrad 边界公式。
- 矩阵为未除体积原始系数；`UEqn.A()/H()` 的除体积口径见第 3 节，比对时不要把 diag 直接当 A。
