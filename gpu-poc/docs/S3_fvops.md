# S3 有限体积算子与隐式矩阵装配模块

## 1. 任务归属与文件

wetSteamFoam 单卡 GPU 移植（H200 NVL, sm_90, CUDA 12.8，无 cmake）。S3 负责 OpenFOAM-7 口径的有限体积显式算子、隐式 fvm 矩阵装配、矩阵松弛与边界折算账本。归属文件：

| 文件 | 内容 |
|---|---|
| `include/wsfv.h` | 公共数据模型（Mesh / Field / LduMatrix）与全部公共 API 声明；签名以本文件为准 |
| `include/fv_internal.h` | S3 内部设备补丁描述符 `FvPatchDev` 与 kernel launcher 声明（不对外） |
| `src/fv.cpp` | host 编排：补丁描述符构建、LDU 存储管理、公共 API 到 launcher 的映射 |
| `src/fv_kernels.cu` | 设备 kernel：显式算子、隐式装配、非正交显式修正、relax、边界账本 |
| `tests/test_fv.cpp` | 合成网格手算自测 + 真实算例 dump 对照框架 |

并行边界：S2（`src/meshio.cpp`）负责网格/场 I/O；S4（`src/ldu*.cu`）负责求解器与 SpMV；S5（`src/thermo.cu`）负责物性。S3 不耦合他人内部实现。

## 2. 编译与运行

```bash
cd ~/ws/wsGpu
bash build.sh test_fv        # 编 libwsfv.so + bin/test_fv
./bin/test_fv [caseDir] [timeDir]
# 默认: caseDir=~/ws/wsGpu/ref/case  timeDir=0.0019616331
```

vm 本机无 CUDA 工具链；编译与运行只能在服务器（hpc-rhel.example）完成。

## 3. 数据模型与符号约定

### 3.1 面序与字段布局

- 全局面号 `0..nInternalFaces-1` 为内部面；其后按 patch 顺序连续排布。patch p 占 `[p.startFace, p.startFace+p.nFaces)`，边界索引 `bi = globalFace - nInternalFaces`。
- 向量场内部交错 xyz：`arr[3*i+k]`；张量场（gradV 输出）`arr[9*i+3*r+c] = d(U_r)/d(x_c)`（行=分量 r，列=坐标 c）。
- 面几何：`sf[3*g+k]` 面面积矢量，`magSf[g]` 模长，`cf[3*g+k]` 面心；单元 `cellC[3*c+k]`，体积 `vol[c]`。
- `weight[g]` 内部面 owner 侧线性插值权重；`deltaCoeff[g]` 正交逆距离；`corr[3*g+k]` 非正交修正向量（与 OF nonOrthCorrectionVectors 一致）。

### 3.2 LDU 矩阵寻址（与 OF lduMatrix::Amul 对齐）

解 `A ψ = source`，行 i 形式：

```
(A ψ)_i = diag_i ψ_i + Σ_{owner=i} upper_f ψ_nb + Σ_{neighbour=i} lower_f ψ_own
```

- 本工程命名：`upper[f]` = owner 行上乘邻居系数；`lower[f]` = 邻居行上乘本主系数。
- 对应 OF7 `lduMatrixATmul.C`：OF `lowerAddr=owner`、`upperAddr=neighbour`；OF Amul 中 `Apsi[owner]+=lower*ψ[nb]`、`Apsi[neighbour]+=upper*ψ[own]`。即 **ourUpper = OF lower（owner 行系数），ourLower = OF upper（nb 行系数）**。S4 SpMV 已按此约定：`y[o]+=upper*x[nb]`；`y[n]+=lower*x[o]`。
- `diag/upper/lower/source` 为未除体积的原始系数（OF lduMatrix 口径）。`A() = diag/V`；`H() = (source - offdiag·ψ)/V - bndDiag·ψ/V`。

### 3.3 边界折算账本（bndDiag / bndDiagAbs）

矩阵为 **BC-FOLDED**：`diag = diag_raw + boundaryDiag`，`source = source_raw + boundarySource`。另存两份边界系数供 `H()/relax()` 重建：

| 字段 | 含义 |
|---|---|
| `bndDiag[c]` | 带符号：每单元 Σ internalCoeffs（拉普拉斯 Dirichlet 边界为负值） |
| `bndDiagAbs[c]` | 每单元 Σ max_c |internalCoeffs_c|（向量各分量相同，即 Σ|iCoeffs|） |

每个 fvm* 函数在把 internalCoeffs 折进 `diag` 的同时，把同一 internalCoeffs 累加进 `bndDiag`（带符号）与 `bndDiagAbs`（取绝对值）。`zeroLdu/zeroLduV` 分配并清零；`freeLdu/freeLduV` 释放。

## 4. 边界语义口径

### 4.1 两类语义

驱动端把每个 patch 的 `bc.kind` 统一拍平成以下两类之一；S3 不解析 mixed 型 BC：

| 类别 | kind 判定 | 算子行为 |
|---|---|---|
| Dirichlet（fixedValue 语义） | 非 ZERO_GRADIENT / 非 SYMMETRY | 面值取 `f.b`；按 §5 把 internalCoeffs/boundaryCoeffs 折进 diag/source |
| 零梯度（zeroGradient / symmetry） | `BC_ZERO_GRADIENT`、`BC_SYMMETRY` | 内部系数 0；边界贡献仅保留非正交显式修正通量 |

`bc.kind` ∈ {BC_FIXED_VALUE, BC_CYCLIC, BC_TOTAL_PRESSURE, BC_PRESSURE_INLET_VELOCITY, BC_PRESSURE_INLET_OUTLET_VELOCITY, BC_NOSLIP, BC_INLET_OUTLET, BC_CALCULATED, ...} 一律按 Dirichlet 用 `f.b`；`BC_ZERO_GRADIENT / BC_SYMMETRY` 按零梯度。

### 4.2 cyclic（滞后耦合 Dirichlet）

冻结算例 13 个 patch 中 `cyclicMinus/cyclicPlus` 各 35,200 面（= nCells），是绕 x 轴约 2.5° 薄楔形（周向 1 cell 厚），两侧 cyclic 面与对侧单元 1:1 配对、跨侧旋转 2.5°。

为不改数据模型，cyclic 按 **滞后耦合的 Dirichlet** 处理：driver 在每次调用算子前把两侧 cyclic 的边界值 `b` 刷新为对侧单元值（U 先旋转），`bc.kind` 置 `BC_FIXED_VALUE`。S3 **不做** coupled/接口隐式耦合，不写 cyclic 对面寻址。

### 4.3 symmetry

symmetryPlane 标量按零梯度；矢量由 driver 把零法向分量写进 `f.b` 后按 Dirichlet 给算子。

## 5. 显式算子（fvc::）

### 5.1 线性插值 `interpolateS / interpolateV`

OF7 出处：`surfaceInterpolationScheme.C`（`surfaceInterpolationScheme<Type>::interpolate`）。

- 内部面：`f_f = weight·f[owner] + (1-weight)·f[neighbour]`。
- 非耦合边界面：`f_f = f.b`。

### 5.2 Gauss 梯度 `gradS / gradV`

OF7 出处：`gaussGrad.C`（`gaussGrad<Type>::calcGrad`）；限制器 `cellLimitedGrad.C/H` + `minmodGradientLimiter.H`。

- 内部面：owner 累加 `Sf·f_f`，neighbour 减去 `Sf·f_f`；边界面 owner 累加 `Sf·f.b`；最后 `/V`。
- `limited=false`：Gauss linear 无限制。
- `limited=true`（`cellLimited Gauss linear 1`，minmod）：
  1. 先求本单元 + 邻居（含边界 `f.b`）的 max/min；
  2. 每面外推 `ext = (Cf - C_c)·grad_c`；`ext>1e-12` 时 `r = maxDelta/ext`，`ext<-1e-12` 时 `r = minDelta/ext`；限制器 `lim = min(lim, min(r,1))`；
  3. `grad` 乘 `lim`。限制器初值 1.0（不是 0）。
- 向量场逐分量同式；张量输出 `d(U_r)/d(x_c)`。

### 5.3 散度 `divPhi`

`out[c] = (Σ_out φ)/V`。内部面 owner `+= φ`、neighbour `-= φ`；边界面 owner `+= φ_b`；最后 `/V`。

### 5.4 修正法向梯度 `snGradCorrectedS`

OF7 出处：`correctedSnGrad.C` + `snGradScheme.C`。

- 内部面：`dc·(f_n - f_o) + corr·grad_f`，`grad_f` 为梯度的线性面插值（owner/neighbour 加权）。
- 边界面：`dc_b·(f.b - f_o) + corr_b·grad_c`。

### 5.5 linearUpwind 面值与散度 `linearUpwindFaceS / divLinearUpwindS`

OF7 出处：`linearUpwind.C` + `upwind.C`。

- 内部面：上风单元 `f_up + (Cf - C_up)·grad_up`，`up = owner if φ≥0 else neighbour`。
- 非耦合边界：`f.b`（修正项 0）。
- `divLinearUpwindS`：`out[c] = div(φ·faceValues)/V`，内部面 owner `+= φ·f_f`、neighbour `-= φ·f_f`；边界 owner `+= φ_b·f.b`；最后 `/V`。

## 6. 隐式算子（fvm::）

矩阵初值由 `zeroLdu/zeroLduV` 分配清零。所有装配系数遵循 §3.2 寻址约定；边界项按 §3.3 记入账本。

### 6.1 时间离散 `fvmDdt / fvmDdtV`

OF7 出处：`EulerDdtScheme.C`。

- `coef = V·ρ/dt`（`rhoCells` 为 nullptr 时 ρ=1）；`diag += coef`；`source += coef·fOld.c`（向量逐分量）。
- ddt 无边界项。
- 口径差异：OF 原码 `source` 用 `ρ.oldTime()·f.oldTime()`；本实现按头文件口径用当前 ρ（见 §9）。

### 6.2 对流 `fvmDivLinearUpwind / fvmDivLinearUpwindV`

OF7 出处：`gaussConvectionScheme.C`（`gaussConvectionScheme<Type>::fvmDiv`）。

内部面（上风权重 w：linearUpwind 取上风单元 `w = pos0(φ)`；linear 取 `mesh.weight`）：

```
upper[f] = -w·φ          // owner 行乘 nb
lower[f] =  φ·(1-w)      // nb 行乘 own
diag[owner]   -= upper[f]
diag[neighbour] -= lower[f]
```

边界（标量；向量逐分量同式）：

- Dirichlet：`internalCoeffs = 0`，`boundaryCoeffs = -φ_b·f.b`；`source += φ_b·f.b`（即 `source -= boundaryCoeffs`）。
- 零梯度：`internalCoeffs = φ_b`；`diag += φ_b`，`bndDiag += φ_b`，`bndDiagAbs += |φ_b|`；无 boundaryCoeffs。

显式 linearUpwind 修正：内部面 `corr = (Cf - C_up)·grad_up`，`source[owner] += φ·corr`，`source[neighbour] -= φ·corr`（向量逐分量）。

### 6.3 对流 `fvmDivLinear`

同上，但内部面权重 `w = mesh.weight`（中心差分线性插值）；边界规则与 §6.2 相同。

### 6.4 拉普拉斯 `fvmLaplacianCorrected`

OF7 出处：`gaussLaplacianScheme.C`（`gaussLaplacianScheme<Type>::fvmLaplacian`）。`gammaFaces` 为 `[nFaces]`。

内部面，`K = γ·|Sf|·deltaCoeff`：

```
upper[f] = lower[f] = K
diag[owner] -= K ; diag[neighbour] -= K
```

Dirichlet 边界，`Kb = γ·|Sf|·dc_b`：

- `internalCoeffs = -Kb`（即 `-γ|Sf|dc_b`）→ `diag += internalCoeffs = -Kb`；
- `boundaryCoeffs = -Kb·f.b` → `source -= boundaryCoeffs = +Kb·f.b`；
- 账本：`bndDiag += -Kb`，`bndDiagAbs += Kb`。

零梯度边界：internalCoeffs/boundaryCoeffs 均为 0（无矩阵/源项贡献）。

非正交显式修正通量（`faceFluxCorrection_f = γ|Sf|_f·(k_f·grad_f)`，k=corr 向量，`grad_f` 为 `fvc::grad(f)` 的面插值，本函数内部自算 Gauss linear 梯度）：

- 内部面：`source[owner] -= cf`，`source[neighbour] += cf`；
- 边界面：`source[c] -= cf`（按边界 k）；
- 符号与 OF7 一致：`source -= V·div(fluxCorr)`。

### 6.5 拉普拉斯面通量 `fvmLaplacianFlux`

供 `pEqn.flux()` 使用；面通量 owner→neighbour 为正。签名（已在 `wsfv.h` 声明）：

```cpp
void fvmLaplacianFlux(const Mesh& m, const double* gammaFaces,
                      const ScalarField& f, const double* gradCells,
                      double* outFlux /*[nFaces]*/);
```

- 内部面：`γ|Sf|·dc·(f_n - f_o) + γ|Sf|·(corr·grad_f)`；
- Dirichlet 边界：`γ|Sf|·dc_b·(f.b - f_o)`；
- 零梯度边界：0。

pEqn（`=-laplacian`）的 `flux_b = -outFlux_b`；内部面通量可由 outFlux 推出。

### 6.6 矩阵松弛 `relaxMatrix / relaxMatrixV`

OF7 出处：`fvMatrix.C` `fvMatrix<Type>::relax(alpha)`（逐行对齐）。折算约定下（diag/source 已含边界项）：

```
for i:
    D1 = diag[i] - bndDiag[i] + bndDiagAbs[i]
    D2 = max(|D1|, sumOff[i])            // sumOff = Σ_internal (|upper_f|+|lower_f|)，按 owner/nb 累加
    D3 = D2 / alpha
    source[i] += (D3 - diag[i])·ψ_i
    diag[i]    = D3
```

向量版逐分量：`source[3i+c] += (D3 - diag[i])·ψ[3i+c]`；diag 为标量，同式。

OF7 原码先把边界 internalCoeffs 的 `cmptMax(cmptMag(iCoeffs))` 加进 D、再扣 `cmptMin(iCoeffs)`；折算后由 `bndDiagAbs / bndDiag` 替代（§9 注明此简化）。

**relax 只在 alpha<1 时调用**；alpha=1 不要调，因为 `max(., sumOff)` 一步不是 no-op。

### 6.7 源项叠加 `addCellFieldToSource / addCellFieldToSourceV`

`source += sign·V·cellField`（向量逐分量）。签名带 `const Mesh& m`。

## 7. 公共 API 签名总表

与 `include/wsfv.h` 完全一致（指针参数）：

```cpp
// 显式 (fvc::)
void interpolateS(const Mesh&, const ScalarField&, double* outFaces);
void interpolateV(const Mesh&, const VectorField&, double* outFaces);
void gradS(const Mesh&, const ScalarField&, double* outCells, bool limited);
void gradV(const Mesh&, const VectorField&, double* outTensors, bool limited);
void divPhi(const Mesh&, const double* phiFaces, double* outCells);
void snGradCorrectedS(const Mesh&, const ScalarField&, const double* gradCells, double* outFaces);
void linearUpwindFaceS(const Mesh&, const double* phiFaces, const ScalarField&,
                       const double* gradCells, double* outFaces);
void divLinearUpwindS(const Mesh&, const double* phiFaces, const ScalarField&,
                      const double* gradCells, double* outCells);

// 隐式 (fvm::)
void zeroLdu(const Mesh&, LduMatrix& A);
void zeroLduV(const Mesh&, LduVectorMatrix& A);
void freeLdu(LduMatrix& A);
void freeLduV(LduVectorMatrix& A);

void fvmDdt(const Mesh&, const double* rhoCells, double dt, const ScalarField& fOld, LduMatrix& A);
void fvmDdtV(const Mesh&, const double* rhoCells, double dt, const VectorField& fOld, LduVectorMatrix& A);
void fvmDivLinearUpwind(const Mesh&, const double* phiFaces, const ScalarField&,
                         const double* gradCells, LduMatrix& A);
void fvmDivLinearUpwindV(const Mesh&, const double* phiFaces, const VectorField&,
                         const double* gradTensors, LduVectorMatrix& A);
void fvmDivLinear(const Mesh&, const double* phiFaces, const ScalarField&, LduMatrix& A);
void fvmLaplacianCorrected(const Mesh&, const double* gammaFaces, const ScalarField&, LduMatrix& A);
void fvmLaplacianFlux(const Mesh&, const double* gammaFaces, const ScalarField&,
                      const double* gradCells, double* outFlux);

void relaxMatrix(LduMatrix& A, double alpha, const ScalarField& f);
void relaxMatrixV(LduVectorMatrix& A, double alpha, const VectorField& f);
void addCellFieldToSource(const Mesh& m, const double* cellField, LduMatrix& A, double sign);
void addCellFieldToSourceV(const Mesh& m, const double* cellField3, LduVectorMatrix& A, double sign);
```

`rhoCells` 可传 nullptr（ρ=1）。

## 8. 测试设计

### 8.1 Part A：合成 1D 链手算自测

4 个单位立方体，中心 x = 0.5/1.5/2.5/3.5；内部面 g0:o0-n1、g1:o1-n2、g2:o2-n3；边界面 b0(owner0, Sf=-x)、b1(owner3, Sf=+x)。magSf=1，vol=1，weight=0.5，deltaCoeff=1，corr=0。标量 `f(x)=x`：`c=[0.5,1.5,2.5,3.5]`，`b=[0,4]`。

参考值（device 结果逐元素比对，目标 ≤1e-10；零量级只比绝对差）：

| 算子 | 参考 |
|---|---|
| interpolateS | `[1.0, 2.0, 3.0, 0.0, 4.0]` |
| gradS（限/不限） | 每单元 `(1, 0, 0)` |
| snGradCorrectedS | `[1.0, 1.0, 1.0, -0.5, 0.5]` |
| divPhi（φ=+1 内部，b0=-1，b1=+1） | 按散度定义 /V |
| fvmDdt（ρ=1, dt=1） | diag=1；source=`f.c` |
| fvmDivLinearUpwind | upper=`[-1,-1,-1]`，lower=`[0,0,0]`，diag=`[1,1,1,0]`，source=`[0.5,0,0,3.5]`。cell3 是末内部面的下游 neighbour，Dirichlet 边界只进 source，对流对角留 0 |
| fvmLaplacianCorrected（γ=1） | upper=lower=`[1,1,1]`，diag=`[-2,-2,-2,-2]`，source=`[0,0,0,4]` |
| relaxMatrix(α=0.7) | D1/D2/D3 按 §6.6 主机重算；source += (D3-diag)ψ |
| fvmLaplacianFlux | `[1.0, 1.0, 1.0, -0.5, 0.5]` |

### 8.2 Part B：真实算例 dump 对照

加载冻结算例网格与初态场（rho/p/phi；缺失场防御性跳过）。与 S1 `ref/dump_step1` 裸二进制逐元素比对；文件缺失时打印 `[skip]` 不报错。已对接的 dump 名：

| 算子 | dump 文件 |
|---|---|
| interpolateS(rho) | `interpolate_rho.allf` |
| interpolateS(p) | `interpolate_psigas.allf` |
| divPhi(phi) | `div_phi.c` |
| snGradCorrectedS(p) | `snGrad_p.allf` |
| rhoEqn 矩阵 | `rhoEqn.diag/.upper/.lower/.source` |

矩阵装配对照覆盖 fvmDdt、fvmDivLinearUpwind、fvmLaplacianCorrected 的 diag/upper/lower/source。UEqn / EEqn / pEqn 矩阵 dump 标签见 S1_refdump.md；完整矩阵逐项对照待 S1 dump 落地后补。

### 8.3 比对口径

`cmp` 输出 `maxAbs`（绝对差）与 `maxRel`（相对差，分母加 1e-30 防除零）。零量级字段只看 maxAbs；非零量级要求 maxRel ≤ 1e-10 量级。

### 8.4 当前自测状态（H200 NVL, sm_90, CUDA 12.8）

Part A 合成链 18 项全部 `maxAbs=0`：interpolateS、gradS（限/不限）、snGradCorrectedS、divPhi、fvmDdt（diag/source）、fvmDivLU（upper/lower/diag/source）、fvmLaplacianCorrected（upper/lower/diag/source）、relaxMatrix（diag/source）、fvmLaplacianFlux。

实现约束（避免再次踩坑）：
- **算子输出一律设备指针**：测试/驱动端不得把 `std::vector::data()`（主机地址）直接传给 kernel；须 `devAllocN` 设备缓冲，算子写入后 `devD2H` 读回。`gradCells / gradTensors` 这类既是输入又跨算子复用的数组同样留在设备端。
- **patch 描述符分设备/主机两份**：kernel 收设备 `FvPatchDev* dp`；host 侧 launcher 循环按面数起 grid，不能解引用设备指针，改读 `fvHostPatches()` 返回的主机镜像（`fvBuildPatches` 同时填两份）。
- relax 折算后公式：`D1=diag-bndDiag+bndDiagAbs`；`D2=max(|D1|,sumOff)`；`D3=D2/alpha`；`source += (D3-diag)ψ`；`diag=D3`。基线 source（如拉普拉斯 Dirichlet 边界项）在 relax 之前已折进矩阵，自测参考须把基线 source 一并计入。

## 9. 已知差异与未决项

1. **ddt source 密度口径**：OF7 `EulerDdtScheme` 的 `source` 用 `ρ.oldTime()·f.oldTime()`；本实现按头文件口径用当前 ρ（`fvmDdt` 传入 `fOld`，ρ 取当前场）。若对照 S1 dump 的 rhoEqn.source 出现系统差，先核对此项。
2. **relax 边界对角占优微调**：OF7 原码用 `cmptMax(cmptMag(iCoeffs))` 加进 D、`cmptMin(iCoeffs)` 扣减；折算约定下由 `bndDiagAbs / bndDiag` 公式替代，省略了原码逐分量的 min/max 微调。
3. **cyclic 无隐式耦合**：两侧 cyclic 按滞后 Dirichlet，由 driver 刷新 `b`；S3 不建 cyclic 对面寻址、不做耦合隐式装配。
4. **非正交修正通量边界面**：已按边界 corr 计入 `source[c] -= cf`；与 OF7 `gaussLaplacianScheme` 的边界面修正通量一致。
5. **向量矩阵对角**：`LduVectorMatrix` 的 diag 为标量（3 分量共享对角），source 交错 xyz；relax 逐分量更新 source。
6. **S1 dump 尚未落地**：`~/ws/wsGpu/ref/dump_step1/` 缺失时 Part B 仅打印统计量/跳过；梯度、linearUpwind 面值当前未在 S1 dump 名单内，由 Part A 合成网格覆盖。
7. **限流器阈值**：`1e-12` 与 OF7 `minmodGradientLimiter` 一致；外推 `ext` 符号分支按 OF 原码。
8. **Part B 阻塞于 S2 meshio**：真实算例 `constant/polyMesh/boundary` 解析在首 patch `{` 处 `WS_CHECK` 失败（`meshio.cpp` boundary 段，S2 归属）；S3 算子与 Part A 已通过，待 meshio 解析修好后再跑 dump 逐项对照。

## 10. 核对过的 OF7 源码清单

`surfaceInterpolationScheme.C`、`gaussGrad.C`、`cellLimitedGrad.C/H`、`minmodGradientLimiter.H`、`correctedSnGrad.C`、`snGradScheme.C`、`linearUpwind.C`、`upwind.C`、`gaussConvectionScheme.C`、`EulerDdtScheme.C`、`gaussLaplacianScheme.C`、`fvMatrix.C`（relax 段）、`lduMatrixATmul.C`、`lduMatrixOperations.C`（negSumDiag）、`fvMeshLduAddressing.H`、`fixedValue/zeroGradientFvPatchField.C`。
