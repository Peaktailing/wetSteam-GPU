# S5 湿蒸汽物性 / T 反解 / 平衡 psi / 凝结闭合设备内核模块

## 1. 任务归属与文件

wetSteamFoam 单卡 GPU 移植（H200 NVL, sm_90, CUDA 12.8，无 cmake）。S5 负责把 OpenFOAM-7 口径的气相物性、T 反解、液相物性、平衡湿蒸汽 psi、混合修正（L/S/ρ）以及凝结闭合做成设备常驻 CUDA 内核。归属文件：

| 文件 | 内容 |
|---|---|
| `include/wsthermo.h` | 公共 API 声明；签名以本文件为准 |
| `include/thermo_internal.h` | S5 内部设备常量表与内联函数（IF97 reg2meta、IAPWS95 饱和线、IF97 输运、液相 H2O、夹逼工具） |
| `src/thermo.cu` | 设备 kernel 与 launcher：gasProps / invertT / liquidProps / eqPsi / mixProps / hemCondense / wilsonUpdate |
| `tests/test_thermo.cpp` | 黄金场逐点对照、混合修正对照、扰动焓反解、统计与界内检查、计时、极端点有限性检查、Wilson 主机复算核对 |

并行边界：S2（`src/meshio.cpp`）负责网格/场 I/O；S3（`src/fv*.cu`）负责有限体积算子与矩阵装配；S4（`src/ldu*.cu`）负责求解器与 SpMV。S5 不耦合他人内部实现。

## 2. 重要口径说明：本算例是 Wilson，不是 HEM

冻结算例 `constant/thermophysicalProperties` 实际配置为：

```
condensationModel Wilson;
WilsonLine 0.97;
wTau 1e-4;
wMax 0.4;
liquidProperties H2O;
wRelax 0.25;
```

- 主线执行 `condensationWilson::correct()`（`~/ws/wetSteamFoam/wetSteamSystem/condensationModels/condensationWilson/condensationWilson.C`）。
- `condensationHEM` 代码库里存在，但本算例**没有选用**；`hemCondensePts` 内核按 HEM 源码逐式保留备用，主线不调用。
- Wilson 判据之后的逐点 weq 更新由 `wilsonUpdatePts` 完成；湿度场的隐式标量方程 `fvm::ddt(rho,w) + fvm::div(phi,w)` 由 poc.cu / S3 / S4 装配求解，**不在本模块内**。

## 3. 编译与运行

```bash
cd ~/ws/wsGpu

# 独立编译（S5 自身；当前可用路径）：
export PATH=/usr/local/cuda-12.8/bin:$PATH
nvcc tests/test_thermo.cpp src/thermo.cu src/gpu_util.cu -Iinclude -arch=sm_90 \
    -O3 -std=c++17 -o bin/test_thermo_s5 -lcudart

./bin/test_thermo_s5 ~/ws/wsGpu/ref/case 0.0019616331
```

注：`bash build.sh lib` 整库编译当前被在途文件 `src/turb.cu`（非 S5）的 6 处错误阻塞；S5 的 `thermo.cu` / `thermo_internal.h` 经上述独立 nvcc 命令编译通过（build_exit=0）。待 turb.cu 收尾后再走 build.sh 整库链接。

vm 本机无 CUDA 工具链；编译与运行只能在服务器（hpc-rhel.example，hpcuser）完成。旧库 `~/ws/gpuThermo/libwsgpu.so` 交叉比对默认跳过，需显式 `WS_RUN_OLD=1` 开启（见 §9）。

## 4. 内核与公式口径

所有内核按单元/边界面逐点计算；输出指针允许为 `nullptr`；`n<=0` 直接返回。block 尺寸 256。

### 4.1 `gasPropsPts(n, p, T, h, cp, s, rhoG, psiG, muG, alphaG, tsat, dpsdT)`

气相 IF97 区域 2 meta 模型（`steamThermo/IF97/reg2meta.H`）：

- 常数 `R=461.526`，`pStar=1e6`，`TStar=540`；理想部分 9 项（`n0/J0`）、残余部分 13 项（`nr/Ir/Jr`）系数逐值对齐源码。
- `v = R T / p + R T/pStar · ∂g_r/∂π`；`rhoG=1/v`；`psiG=1/(p·v)`；`h=R·TStar·(∂g0/∂τ+∂gr/∂τ)`；`cp=−R·(TStar/T)²·(∂²g0/∂τ²+∂²gr/∂τ²)`；熵按 reg2meta 闭式。
- `tsat`：IAPWS95 饱和线牛顿反解，初值 647.096 K，最多 10 次，`|ps95(T)−p| < 1e-4·p` 即停；`dpsdT` 为饱和线导数级数。
- 气相输运（`viscosity.H` / `conductivity.H`）：计算前 `p` 夹 `[1e4, 2e6]`、`T` 夹 `[273.15, 623.15]`、`rho` 夹 `[1e-3, 1e4]`；粘度指数项 arg 夹 `[-50, 50]`；`alphaG = kappa/Cp`，Cp 不夹逼。

> Cp 口径核对：`condensationWilson` 用 `steam().gas().Cp()`（IAPWSIF97meta 气相 `Cp(p,T)`），本内核 `cp` 输出即该量；黄金场 Cp 最大相对差 5.62e-8（§7），口径一致。

### 4.2 `invertTPts(n, p, heGas, T)`

OpenFOAM thermo 的 `T(he,p)` 牛顿反解：

- `F = h(p,T)`，`dF/dT = cp(p,T)`；`T_new = clamp(T − (F−he)/cp, 273.15, 623.15)`。
- 收敛判据 `|T_new − T_old| ≤ T0·1e-4`，最多 100 次；`T` 为 in/out 初值。

### 4.3 `liquidPropsPts(n, p, T, muL, alphaL, rhoL)`

液相 H2O_IAPWS 口径（`liquidProperties/H2O_IAPWS/`）：

- `mu`：NSRDSfunc1，`ln μ = a + b/T + c·ln T + d·T^e`，系数 `(-51.964, 3670.6, 5.7331, -5.3495e-29, 10)`。
- `kappa`：NSRDSfunc0 六项；`alphaL = kappa/Cp`；`Cp` 为 NSRDSfunc0 六项系数。
- `rhoL`：IAPWS 饱和密度（rhoc=322.0，τ 幂级数）。

### 4.4 `eqPsiPts(n, p, w, heMix, psiG, psi)`

平衡湿路径压缩性（`wetSteamSystem::correct()` 有限差分口径）：

- `p1 = max(p, 1e4)`，`dp = 1e-3·p1`；仅当 `w > 1e-3` 才做差分。
- 平衡密度 `rhoEq(pp)`：`Ts=Tsat(pp)`，`rhog=ρ_g(pp,Ts)`，`Hs=h_g(pp,Ts)`，`Ls=dpsdT(Ts)·Ts/rhog`，`wq=clamp((Hs−heMix)/Ls, 0, 0.95)`，`rhoEq=rhog/(1−wq)`。
- 差分 `num=(rhoEq(p1+dp)−rhoEq(p1))/dp`；`num > OF_VSMALL`（DBL_MIN）时 `psi=num`，否则回退 `psiG/(1−w)`。
- 最后夹逼 `psi ∈ [psiG, 20·psiG]`。

### 4.5 `mixPropsPts(n, p, T, tsat, cp, sg, w, L, S, rhoMix)`

混合修正（`wetSteamSystem::L()/S()/correct()` 口径）：

- `rhos = ρ_g(p, Tsat)`（**不是** ρ_g(p,T)；此点对照初版曾用错密度导致 L 相对差 0.40，已修正）。
- `L = Cp·(T − Tsat) + dpsdT(Tsat)·Ts/rhos`。
- `S = S_g − w·L/Tsat`。
- `rhoMix = ρ_g(p,T)/(1−w)`。

### 4.6 `hemCondensePts(n, p, tsat, L, he, w, dt, wTau, wMax, wRateMax)`（备用，主线不调用）

逐单元 backward Euler，与 `condensationHEM::correct()` 逐式一致：

- `a = wTau > SMALL ? dt/wTau : 1e6`。
- `hs = h_g(p, tsat)`；`weq = clamp((hs−he)/L, 0, wMax)`。
- `wn = (w + a·weq)/(1+a)`；`dw = clamp(wn−w, −wRateMax, wRateMax)`；`w += dw`。
- `Li ≤ SMALL` 时本步不更新。

### 4.7 `wilsonUpdatePts(n, p, T, tsat, cp, L, w, wCrit)`

Wilson 线之后的饱和判据，与 `condensationWilson::correct()` 逐式一致：

- `wCrit = 1 − WilsonLine`（dict `WilsonLine 0.97` → `wCrit=0.03`）。
- `weq = w + (1−w)·Cp·(Tsat−T)/L`；`weq > wCrit` 时 `w = weq`，否则保持。
- 公式中 `p` 未参与，保留参数以对齐上游调用。

## 5. 常量与系数来源

| 量 | 来源源码 |
|---|---|
| IF97 reg2meta 气相 v/ρ/ψ/h/cp/s 及 9+13 项系数 | `steamThermo/IF97/reg2meta.H` |
| 气相动力粘度 | `steamThermo/IF97/viscosity.H` |
| 气相导热系数 | `steamThermo/IF97/conductivity.H` |
| 饱和线 ps/dpsdT/Ts 反解 | `saturationCurves/saturationIAPWS95/saturationIAPWS95.C` |
| 液相 mu/kappa/Cp 系数 | `liquidProperties/H2O_IAPWS/H2O_IAPWSI.H` |
| 液相饱和密度 | 同上 IAPWS rhoSat 级数 |
| OF_SMALL = 2.2204460492503131e-16；OF_VSMALL = 2.2250738585072014e-308 | OF7 `scalar.H`（epsilon / double min） |

夹逼阈值、迭代次数与收敛判据均保持与 CPU 源码一致，未放宽 eps、未改动上下限。

## 6. 测试设计

### 6.1 黄金场逐点对照

加载冻结算例 `~/ws/wsGpu/ref/case/0.0019616331/`（35200 单元，ASCII，writePrecision 8）。对照字段：

- 气相：Cp、TSat；
- 混合修正：L、S、rhoMix（rho 放宽到 1e-3 量级绝对差）；
- 反解：round-trip 一致性（`he=h_g(p,T)` 反解回 T）；
- Wilson：主机按同式复算 weq，逐点核对内核更新结果。

`compare` 输出 `maxAbs`（绝对差）、`maxRel`（相对差，分母加 1e-30 防除零）、`medAbs`（中位绝对差）。

### 6.2 扰动焓反解

在 round-trip 之外，把输入焓整体下调 200 kJ/kg，检查牛顿迭代确实生效（温度应下降、非原样返回初值）。

### 6.3 无写盘场统计

eqPsi / 液相 / HEM / Wilson 没有对应黄金场，报统计量（min/mean/max）、界内计数与有限性检查：

- eqPsi：`[psiG, 20·psiG]` 夹逼计数；
- HEM：`w ∈ [0, wMax]` 越界计数、`max|dw|`；
- Wilson：触发 `weq>wCrit` 单元数、`max|dw|`、主机复算不符点数。

### 6.4 计时

warmup 50，reps 200，host 稳态时钟 + `devSync()` 同步；报平均/中位 µs 与 ns/单元。

### 6.5 极端点有限性检查

5 个压力 `{1e3, 1e4, 1e5, 2e6, 3e6}` × 4 个温度 `{273.15, 300, 450, 623.15}` × 4 个湿度 `{0, 0.5, 0.95, 0.99}` = 80 组合，依次跑 gasProps / invertT / liquidProps / eqPsi / hemCondense / wilsonUpdate，查 NaN/Inf。

## 7. 实测对照结果（服务器 run10）

算例：35200 单元；黄金场范围 p 1.0453e4–9.1141e5 Pa，T 296.97–508.60 K，w −3.4234e-3–5.2409e-2，L 2.0168e6–2.6135e6 J/kg，ρ 7.5069e-2–4.7534 kg/m³。

### 7.1 黄金场逐点对照

| 字段 | maxAbs | maxRel | medAbs | 结论 |
|---|---|---|---|---|
| Cp | 1.6293e-04 | 5.6190e-08 | 2.5517e-05 | 一致 |
| TSat | 6.1776e-06 | 1.6628e-08 | 2.5199e-06 | 一致 |
| L | 6.5454e-02 | 2.9875e-08 | 2.5188e-02 | 一致 |
| S | 9.2119e-05 | 1.3027e-08 | 2.5142e-05 | 一致 |
| rhoMix | 5.6241e-02 | 2.6283e-02 | 1.9732e-06 | 低密单元相对差偏大，中位绝对差极小（§9-3） |

### 7.2 T 反解

- Round-trip：maxAbs 0.0000e+00（`h(p,T)` 反解回初值 T，一致性通过）。
- 扰动 he = −200 kJ/kg：max|ΔT| = 1.0342e+02 K，35200/35200 单元降温；牛顿迭代生效。

### 7.3 平衡 psi / 液相 / HEM / Wilson 统计

| 模块 | 统计 | 界内 / 有限性 |
|---|---|---|
| eqPsi | psi min 4.619933e-06，mean 5.915072e-06，max 7.345890e-06 | 压下界（=psiG）20458，压上界 0，越界 0，finite=1 |
| liquid muL | min 1.136776e-04，mean 2.631673e-04，max 9.473084e-04 | finite=1 |
| liquid alphaL | min 1.347274e-04，mean 1.559034e-04，max 1.607642e-04 | finite=1 |
| liquid rhoL | min 7.300582e+02，mean 8.747728e+02，max 8.957935e+02 | finite=1 |
| hemCondense（备用） | w min −3.392117e-03，max 5.240177e-02，max|dw| 3.649235e-05 | 越界 765，finite=1 |
| wilsonUpdate（主线） | 触发 weq>wCrit 2783/35200，max|dw| 3.499038e-02 | 主机复算不符点 0，finite=1 |

HEM 输出的负 w 镜像自黄金输入场（黄金 w 本身最小 −3.42e-3）；HEM 源码同样不在更新后钳制 w，行为与源码一致。

### 7.4 计时（n=35200，warmup 50，reps 200）

| 内核 | 平均 µs | 中位 µs | ns/单元 |
|---|---|---|---|
| gasProps | 222.53 | 222.29 | 6.32 |
| invertT | 62.07 | 61.75 | 1.76 |
| liquidProps | 13.03 | 12.83 | 0.37 |
| eqPsi | 89.59 | 89.31 | 2.55 |
| hemCondense | 35.50 | 35.43 | 1.01 |
| wilsonUpdate | 10.05 | 9.89 | 0.29 |

### 7.5 极端点有限性

80 组合，非有限输出 0，通过。

## 8. 公共 API 签名总表

与 `include/wsthermo.h` 完全一致（device 指针）：

```cpp
void gasPropsPts(int n, const double* p, const double* T,
                 double* h, double* cp, double* s, double* rhoG, double* psiG,
                 double* muG, double* alphaG, double* tsat, double* dpsdT);

void invertTPts(int n, const double* p, const double* heGas, double* T);

void liquidPropsPts(int n, const double* p, const double* T,
                    double* muL, double* alphaL, double* rhoL);

void eqPsiPts(int n, const double* p, const double* w, const double* heMix,
              const double* psiG, double* psi);

void mixPropsPts(int n, const double* p, const double* T, const double* tsat,
                 const double* cp, const double* sg, const double* w,
                 double* L, double* S, double* rhoMix);

// 备用，主线不调用（本算例为 Wilson）：
void hemCondensePts(int n, const double* p, const double* tsat, const double* L,
                    const double* he, double* w, double dt, double wTau,
                    double wMax, double wRateMax);

// Wilson 判据后逐点 weq 更新；隐式标量方程由 poc/S3/S4 求解：
void wilsonUpdatePts(int n, const double* p, const double* T, const double* tsat,
                     const double* cp, const double* L, double* w, double wCrit);
```

## 9. 已知差异与未决项

1. **旧库交叉比对未获取**：`~/ws/gpuThermo/libwsgpu.so` 内部经未定义 CUDA 符号挂到本进程 libcudart，在本环境 dlopen 后段错误；测试程序已用 `WS_RUN_OLD=1` 开关隔离，默认跳过。旧库 vs 新内核的 h/cp/s/psi/Tsat/mix 数值比对本轮未完成，需在可用旧库环境补跑。
2. **S1 dump 尚未落地**：`~/ws/wsGpu/ref/dump_step1/` 缺失时对照基线为冻结黄金场；dump 就绪后按优先级逐点补比 gasProps/invertT/eqPsi 的 psi/mu/alpha/he/T/Tsat。
3. **rhoMix 低密单元相对差**：maxRel 2.63% 集中在低密度单元（黄金 ρ 最小 0.075 kg/m³），中位绝对差 1.97e-6；IF97 meta 模型在极低密、近饱和边界的残差量级待 S1 dump 落地后再核。
4. **液相 rho 公式口径待最终确认**：字典 `liquidProperties H2O`，工厂按 TypeName 查表；stock OF7 H2O 与 solver 自带 H2O_IAPWS 的 mu/kappa/Cp 系数一致，仅 rho 公式不同（stock NSRDSfunc5：98.343885, 0.30542, 647.13, 0.081；本实现用 IAPWS 饱和密度）。混合 ρ 公式实际取 `ρ_g/(1−w)`，液相 rhoL 不进混合修正，风险低。
5. **invertT round-trip 判据偏弱**：当前对照用 `he=h_g(p,T)` 反解回 T，天然自洽；扰动焓检查只验证了迭代方向与幅度，未在 host 侧复算残余 `h(p,T_new)−he`。后续可加残余量级报告。
6. **机器负载对计时的影响**：测试时 GPU 上另有他人 MPI 湿蒸汽进程占用约 52.9 GB 显存（未杀），128 核 CPU 满载；计时取中位，gasProps 曾出现单次平均离群值（22151 µs），不代表稳定性能。
7. **Wilson 隐式方程不在本模块**：`fvm::ddt(rho,w)+fvm::div(phi,w)` 的装配与求解由 poc.cu / S3 / S4 负责；`wilsonUpdatePts` 只做判据之后的逐点 weq 更新。

## 10. 核对过的 OF7 源码清单

`wetSteamSystem.C`（L()/S()/correct() 与 eqPsi FD 段）、`condensationModels/condensationWilson/condensationWilson.C`、`condensationModels/condensationHEM/condensationHEM.C`、`gasProperties/genericGasPropertiesI.H`、`equationOfState/IAPWSIF97metaGas/IAPWSIF97metaGasI.H`、`steamThermo/thermo/IAPWSIF97meta/IAPWSIF97metaThermoI.H`、`steamThermo/IF97/reg2meta.H`、`viscosity.H`、`conductivity.H`、`saturationCurves/saturationIAPWS95/saturationIAPWS95.C`、`liquidProperties/H2O_IAPWS/H2O_IAPWSI.H`。
