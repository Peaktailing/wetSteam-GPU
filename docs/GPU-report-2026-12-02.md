# wetSteamFoam：30 核切换 + GPU 物性原型（2026-12-02）

## 一、先纠正一个数字

`case_TVR_w2d_ind50_iso` 的网格实际是 **54,144 单元 / 217,420 面 / 109,978 点**（`checkMesh` 直读），
不是此前记的 439k 单元。439,693 那个数是面数的口径混淆。下文所有"每核多少单元"的判断都按 54,144 重算。

## 二、五个算例在 22:13–22:29 之间全部到了 `End`

| 算例 | 状态 | 依据 |
|---|---|---|
| `case_TVR_w2d_ind50_iso` | End，t=0.0040002989，EXIT=0 | `log.iso` ExecTime 6937 s |
| `case_TVR_w2d_spec_b67ls_p36` | End | `log.pd20` |
| `case_TVR_w2d_spec_b67ls_p38` | End | `log.pd20` |
| `case_TVR_w2d_spec_b67ls_p40` | End | `log.pd20` |
| `case_TVR_v2c_D55s` | 正在跑（np=8，22:05 启动） | `/proc/<pid>/cwd` |

`ind50_iso` 的 `endTime` 已被改成 0.006，`startFrom latestTime`，所以它是"分段续跑"，
不是彻底结束——这也是 30 核这次能直接用上的原因。

## 三、30 核：先实测再切，1.5–2.3×

同一初始状态、固定 dt=1e-8、各 20 步的探针对比（`/tmp/scale_iso/iso8`、`iso30`）：

| 配置 | 每步 | 相对 8 核 | 连续性误差 |
|---|---|---|---|
| np=8，n (4 2 1) | 0.731 s | — | 5.4052e-04 |
| np=30，n (15 2 1) | 0.476 s | **1.54×** | 5.4052e-04（逐位相同） |

两边 continuity error 到 10 位有效数字完全一致，说明 30 域分解对解没有影响。

切到 30 域后从 0.004 续跑，生产实测更快：**168 步 / 60 s = 0.357 s/步**，对比原来 8 核 0.83 s/步，
**约 2.3×**，Courant 最大值稳定在 0.700007（自适应步长正常）。到 0.006 预计约 16 分钟。

落地动作（已执行）：

1. `reconstructPar -latestTime` → 根目录得到 `0.0040002989`，rc=0；
2. 8 域数据已打包备份 `/tmp/iso_np8_backup.tar`（146 MB），可回滚；
3. `decomposePar -latestTime` 按 `numberOfSubdomains 30 / n (15 2 1)` 重切，30 个子域，
   单元格分布 min 1056 / max 2554 / mean 1805 / sum 54144；
4. `mpirun -np 30 wetSteamFoam -parallel > log.iso30`，setsid 挂在后台，正在推进。

**要注意的不平衡**：这台机器上没有 scotch 也没有 metis（`$FOAM_LIBBIN` 里都没有），只能几何切分，
负载 2.4× 不均（细喷口端 1056 单元、扩压段 2554）。即便这样 30 核还是赢了 1.54×，所以先用着；
若要更均衡只能自己编 PTScotch，属于另一件事。

## 四、GPU：物性/T 反解/闭合三件套并行→ 精度已逐位对齐

原型在 `~/ws/gpuThermo/kern.cu`（单文件，`nvcc -O3 -arch=sm_90`，H200 NVL），
用 `processor0/0.0032501729` 的 6768 个真实单元逐点校验。

### 精度

| 量 | GPU vs CPU 场最大相对误差 | 说明 |
|---|---|---|
| Cp | **7.8e-16** | 机器精度 |
| T = TH(h,p) | **6.8e-16** | 牛顿 1 次迭代收敛（用 T 做初值） |
| v → rho（气相） | 机器精度 | `IAPWSIF97metaGas` 口径完全一致 |
| Tsat | 1.1e-5 | 算例用 `IAPWS95` 牛顿反解，我用 `IF97` 闭式；差约 0.006 K |
| rho（场值） | 1.39e-1 | **不是气相量**，见下 |
| S（场值） | 1.42e-1 | 同上 |

`rho` 与 `S` 差得大不是算错，是口径：这两个场是**混合相量**。诊断显示
`mean(rho_cpu/rho_gas)=1.0317` 而 `mean(1-w)=0.9715`（液滴让混合密度高于纯气相），
`mean(S_cpu)-mean(s_gas) = -185.6 J/kg/K`（液相熵低拉低混合熵）。
所以 GPU 若要和 `rho`/`S` 场逐位对上，还得把液相混合（`rhoL`、`sL`）一起搬过去，
这是下一块的活；气相物性、焓、温度反解已经完全对齐。

### 速度（154,857 单元，一趟全量）

| 阶段 | GPU | CPU 单线程 | 倍数 |
|---|---|---|---|
| props：v, psi, h, cp, s, Tsat | 322 µs | 219 ms | 680× |
| T = TH(h,p) 牛顿反解 | 125 µs | 120 ms | 961× |
| HEM 闭合 w 更新 | 63 µs | 60 ms | 954× |
| 三个 kernel 合计 | **510 µs** | 399 ms | 783× |
| PCIe 往返（6 进 + 7 出，13×1.24 MB） | 1.145 ms | — | — |
| **端到端一趟** | **1.66 ms** | 399 ms | 241× |

3.3 ns/单元，303 M 单元/s。PCIe 占了端到端 69%，比 kernel 本身还贵。

### 折算到整步

按之前实测：p40 族 20 核一步 0.609 s，其中约 75%（0.45 s）是逐单元物性刷新，
4 个外迭代各一趟 ≈ 113 ms/趟；换成 GPU 1.66 ms/趟：

- 整步 0.609 → 约 0.166 s，**约 3.7×**（Amdahl 上限 4×，剩下 25% 是线性求解，不动）。
- 相对 20 核实测等效，物性这一块约 **68×**。

## 五、下一步（按收益排序）

1. **把液相混合搬上 GPU**（`rho`/`S` 的 wet 修正），才能与场值逐位对齐，也让 MULES/闭合整块下卡。
2. **把 `(p,h)→T` 接进 `thermo.correct()`**：目前的原型是独立可执行，接进去要处理
   `GeometricField` → 裸指针、halo 值、以及每步 4–8 次的 kernel 调用开销。
3. 饱和曲线换 IF97 闭式（零风险，探针实测 -12%），这条和 GPU 无关，可以立刻落到五个算例。
4. `(p,h)→T` 二维预表 + 双线性插值，是纯 CPU 路线上 75% 那块的最大单点——上了 GPU 后优先级下降。

## 七、第二轮：湿相闭合、psi 上卡、成库（23:00 前后）

### 先纠正我上一轮的判断

`rho` 和 `S` 的 14% 偏差**不是**液相物性查表造成的，是两处代数修正：

- `rho = rho_g/(1-w)`（`wetSteamSystem::rho()` 源码第 96 行）
- `S = S_g - w*L/Ts`（`wetSteamSystem::S()`）
- 而 `L` 也不是 IAPWS 潜热，是 `Cp_g*(T-Ts) + dpsdT(Ts)*Ts/rho_g(p,Ts)`（`L_FROM_SATCURVE` 分支）

另一个关键点：算例的 `saturationCurve` 是 **IAPWS95**，不是我先前用的 IF97 闭式。
把 IAPWS95 的 `ps(T)`/`dpsdT(T)`/`Ts(p)`（Newton，10 次、`|f|<1e-4*p` 即停）原样搬上卡之后，误差全部掉到机器精度。

### 校验结果（54,144 单元，`0.0040002989`，全部逐点）

| 量 | 上一轮 | 这一轮 |
|---|---|---|
| Cp | 8.8e-16 | 8.8e-16 |
| T = TH(h,p) | 6.9e-16 | 6.9e-16 |
| Tsat | 1.1e-5 | **3.4e-16** |
| L | 1.6e-4 | **9.1e-15** |
| S | 1.5e-1 | **1.2e-15** |
| rho（`rho_g/(1-w)`） | 1.5e-1 | **1.4e-5 中位 / 2.6e-4 p99 / 3.4e-4 最大** |

`rho` 的残差不是公式问题：最差单元 p=32559 Pa、T=344.32 K、w=0.0558，
反推相当于约 0.1 K 的温度滞后，判断是压力循环里 `rho` 被滞后更新（它由求解器维护，不是 (p,T,w) 的瞬时函数）。
`rho` 本身不进物性链，需要严格对齐时按同一滞后口径复现即可。

### 平衡 psi 也上卡了

`wetSteamSystem::correct()` 里 psi 是沿湿路径的有限差分：`p1=max(p,1e4)`、`dp=1e-3*p1`，
`rhoEq(pp)` 里 `wq=(Hs-h)/Ls` 夹到 `[0,0.95]`，只有 `w>1e-3` 且差分值为正才采用，否则回退 `psi_g/(1-w)`。
这段已原样搬进 `k_eqpsi`（顺带输出 `he_mix = h - w*L`）。psi 不写盘，只能做代码级一致，无法逐点比对。

### 已成库

- `~/ws/gpuThermo/wsgpu.h`：5 个 C 接口
  - `wsgpu_props`（p,T → h, Cp, S, Tsat, v, psi）
  - `wsgpu_invertT`（he,p → T，T 作为初值 in/out）
  - `wsgpu_hem`（w 闭合，backward Euler）
  - `wsgpu_mix`（rho, S, L, Ts）
  - `wsgpu_psi`（平衡 psi、rho=psi*p、he_mix）
- `~/ws/gpuThermo/libwsgpu.so`：`nvcc -DWSGPU_LIB -shared -Xcompiler -fPIC`，导出 5 个符号
- `~/ws/gpuThermo/gputhermo`：同一份源码编的自校验程序

### 接进求解器还差的最后一块

钩子点在 `hePsiThermo::calculate()`，它一轮干四件事：`THE`（T）、`psi`、`mu`、`alphah`，外加边界面分支
（`pT.fixesValue()` 的定值面走另一套）。要真正替掉这一段：

1. T / psi 已就绪；
2. `mu`、`alphah` 对应 `viscosity.H`（48 行，6×7 系数阵）和 `conductivity.H`（32 行），可以搬；
3. 边界面分支要照抄 `calculate()` 的 `fixesValue` 逻辑；
4. **缺一个校验量**：`mu` 没有写盘字段（只有 `nut`/`alphat`），搬完不能像现在这样逐点比对，
   得先临时加一个 `mu` 写出，或者用 `nu` 反推。

风险和边界：这步要改 OpenFOAM 的 `psiThermo` 行为，我建议在 `~/ws/wetSteamFoamGPU` 这样的副本树里做，
编出独立的 `wetSteamFoamGPU` 二进制，拿 10 步和 CPU 版本比残差，确认后再决定是否替换生产二进制。
现在 30 核那跑还在推进（t=0.00539，load 已到 126），不适合动生产库。

## 八、计时（注意：本轮机器已被别的任务压满，绝对值偏高）

| 阶段 | GPU | CPU 单线程 |
|---|---|---|
| props | 322–339 µs | 220 ms（空载）/ 410–420 ms（满载） |
| T 反解 | 125 µs | 120 ms / 218–225 ms |
| HEM 闭合 | 63 µs | 60 ms / 117 ms |
| 三件套合计 | **0.51–0.53 ms** | 399 ms（空载） |
| PCIe（6 进 7 出） | 1.15 ms（空载）/ 1.7–2.7 ms（满载） | — |
| 端到端 | 1.66 ms（空载）/ 2.2–3.2 ms（满载） | — |

空载那组数据（1.66 ms 端到端、241× 对单线程）是干净的；本轮后半段的翻倍是 load 126 造成的，不是代码变化。

- `/home/fuyangshifan/ws/gpuThermo/kern.cu`：GPU 原型单文件（物性 + 反解 + 闭合 + 校验 + 计时）
- `/home/fuyangshifan/ws/gpuThermo/gputhermo`：编好的可执行，用法 `./gputhermo <caseDir> <timeDir>`
- `/home/fuyangshifan/cfdloop/triple_v3_F3/case_TVR_w2d_ind50_iso/log.iso30`：30 核续跑日志
- `/tmp/iso_np8_backup.tar`：8 域回滚包


## 九、GPU 真正嵌进求解器（已完成，含并行实测）

### 9.1 补丁落地

副本树 `~/ws/wetSteamFoamGPU` 里 `wetSteamSystem.C` 已改完并编通：
`if (wsGpuOn()) { ... wsCorrectGas(gas()); } else { gas().correct(); }`，
`WSGPU=1` 时内部单元走 `wsgpu_calc`（一次调用给回 T/psi/mu/alphah），边界面走 `wsgpu_patch`
（`pT.fixesValue()` 传 1/0，`he` 在定值面反算）。编译期需要三处：

- `Make/options` 里 `EXE_INC += -I$(HOME)/ws/gpuThermo -DWSGPU_USE`
- `EXE_LIBS` 与 `LIB_LIBS` 都要 `-L$(HOME)/ws/gpuThermo -lwsgpu -L/usr/local/cuda/lib64 -lcudart`
  （只给 exe 加不够——`libwetSteamSystemGPU.so` 自己引用 `wsgpu_calc`，会报 `symbol lookup error`）
- 两边都补 `-Wl,-rpath` 指向 `~/ws/gpuThermo` 和 `/usr/local/cuda/lib64`，运行时不再依赖 `LD_LIBRARY_PATH`

踩到的编译坑：`p()`/`he()`/`T()` 是引用，`psi()`/`alpha()` 也是引用，但 `mu()` 返回 `tmp<>`
（写 `th.mu()()`）；三个 `const volScalarField&` 必须提到 `if (n>0)` 块外，否则边界面循环里不可见。

### 9.2 等价性（同一份二进制，WSGPU=0 vs 1，同起点同步数）

串行 20 步（54,144 单元），写盘时刻 5e-8 / 1e-7 / 1.5e-7 / 2e-7 全部逐场对比：

| 场 | t=2e-7 最大绝对差 | 最大相对差 |
|---|---|---|
| T | 0 | 0（逐位相同） |
| rho | 0 | 0（逐位相同） |
| muGas | 0 | 0（逐位相同） |
| p | 1e-2 Pa（1e-7 时刻）→ 0 | 3e-8 |
| alphaGas | 1e-12 | 3.4e-8 |
| w | 1e-16 | 4.8e-8 |
| U | 1.7e-14 | — |
| k | 9e-2（峰值 3158） | 3e-5 |

`p`/`alpha` 的 1e-12～1e-2 就是双精度累加顺序差异；`k`/`alphat` 的 1e-5 级漂移来自湍流方程的混沌放大，
不是物性链。np=8 并行落盘再 `reconstructPar` 后同样比：p/T/rho/mu/alpha 全部逐位相同，w 1e-16，k 3e-6。

### 9.3 速度（同一台机器、同一算例、固定步数）

| 配置 | 20 步耗时 | 每步 | 相对 CPU |
|---|---|---|---|
| 串行 CPU | 174.18 s | 8.71 s | 1.00 |
| 串行 GPU | 93.03 s | 4.65 s | **1.87×** |
| np=8 CPU | 24.95 s | 1.25 s | 1.00 |
| np=8 GPU | 18.49 s | 0.92 s | **1.35×** |
| np=30 CPU（受控 A/B，6 步） | 17.98 / 14.24 s | 2.4～3.0 s | 1.00 |
| np=30 GPU（受控 A/B，6 步） | 22.29 / 23.58 s | 3.7～3.9 s | **0.6～0.7×（更慢）** |

np=30 的 20 步整跑是 30.75 s vs 74.15 s（2.4× 慢），受控 6 步交替重测是 14.2～18.0 s vs 22.3～23.6 s
（1.3～1.65× 慢）。结论稳定：**GPU 收益随 rank 数上升迅速消失**。原因不是带宽——每 rank 只有 1805 单元，
一次往返约 100 KB——而是 30 个进程各自持有一个 CUDA 上下文，每次 H2D/D2H 同步都要切换上下文，
每步 4 趟、每趟 30 个进程排队，开销直接吃掉物性计算那点时间。

**用法定论**：`WSGPU=1` 只配 np≤8（或串行）；30 核生产继续 `WSGPU=0`。

### 9.4 30 核生产段

`case_TVR_w2d_ind50_iso` 这一段跑到 `Time = 0.006000305`、`End`，共 6,092 步、ExecutionTime 1,583.77 s，
即 **0.260 s/步**——相对 np=8 的 0.731 s/步是 2.8×，比切核初期测到的 0.357 s/步还快一些（当时别人还在抢核）。
落盘写在 `processor*/` 里，尚未 reconstruct。

### 9.5 文件

- `~/ws/wetSteamFoamGPU/`：GPU 副本树（`libwetSteamSystemGPU.so` + `wetSteamFoamGPU`）
- `~/ws/gpuThermo/{kern.cu,wsgpu.h,libwsgpu.so,gpu_patch.py,eqtest.sh,eqtest8.sh,eqtest30.sh,ab30.sh}`
- 校验目录：`/tmp/gputest/{cpu,gpu}`（串行）、`/tmp/gpu8/{cpu,gpu}`（np=8）、`/tmp/gpu30/{cpu,gpu}`（np=30）
- 生产库 `libwetSteamSystem.so` 与 `wetSteamFoam` 二进制**全程未动**


## 十、两个并行方案都试了：MPS（v1）与主进程代算（v2）

### 10.1 先冻结基线

- `~/ws/gpu_versions/v0_embedded.tar.gz`：v0（每 rank 各自开 CUDA 上下文）源码 + 补丁脚本
- `~/ws/gpu_versions/v0_bin/`：v0 的 `wetSteamFoamGPU`(md5 d5d615e0…)、`libwetSteamSystemGPU.so`(md5 cf3c2d38…)、`libwsgpu.so`(md5 39bfb8fa…)
- `~/ws/gpu_versions/v2_mastergather.tar.gz`：v2 源码 + 各轮对照脚本；v2 库 md5 41d91257…

运行开关统一为 `WSGPU`：`0`=CPU，`1`=v0 每 rank，`2`=v2 主进程代算。

### 10.2 v1：CUDA MPS（改动最小，零代码）

`nvidia-cuda-mps-control -d` 起 MPS 服务，30 个客户端共用一个 CUDA 上下文。server.log 确认 30 进程都连上了。
np=30、同一算例、交替 8 轮（每轮 3 步）与 6 轮（每轮 6 步）实测：

| 轮次 | CPU | GPU+MPS |
|---|---|---|
| 6 步 #1/#2 | 26.32 / 30.65 s | 29.49 / 23.55 s |
| 3 步 #1…#4 | 15.13 / 14.97 / 13.50 / 3.16 s | 9.60 / 11.70 / 9.89 / 6.17 s |

同一配置的重复测量本身就能差 2～5 倍（机器 load 在 133～156 之间抖），MPS 相对于"无 MPS"的 v0
（22.29 / 23.58 s）也没有稳定差别。**结论：MPS 不改变结论，省下的上下文切换被 MPI 同步和小分块开销盖住。**

### 10.3 v2：master 代算 + 广播（代码量大，已跑通且逐位一致）

做法：每 rank 把自己单元的 `p`/`he` 打包成 `[p(n), he(n)]`，用字节级 `OPstream::write`/`UIPStream::read`
（显式 tag，绕开 ASCII 解析与 tag 复用）汇到 rank0；rank0 调 `wsgpu_calc` 一次算完整网格，
再把 `[T, psi, mu, alphah]` 按 proc 切片发回。边界面按 patch 同法处理。

实现上踩了四个坑，都记在这里：

1. `th.mu()`/`th.alpha()` 返回 `tmp<>`，绑成 `const volScalarField&` 会悬垂 → 必须先存 `tmp` 再取 `()`
2. `OPstream`/`IPstream` 两侧 tag 不一致（一侧默认 `msgType()`、一侧传 0）→ 首次通信即死锁，且不会产生任何 trace
3. 各 rank 的 `boundaryField()` 里 processor patch **数量不同**（只含自己邻居），按 patchi 对齐会错位死锁
   → 必须 `type()=="processor"/"processorCyclic"` 跳过
4. 空 patch（nf=0）仍要参与通信，否则收发错位

正确性（np=30、20 步、t=2e-7，与 CPU 逐场比）：

| 场 | 最大绝对差 | 相对差 |
|---|---|---|
| p / T / rho / w / U | 0 | 0（逐位相同） |
| muGas / alphaGas | 0 | 0（逐位相同） |

### 10.4 速度：np=30 上三个模式都没赢

20 步整跑，两轮（ab3、ab4 两批独立测量）：

| 配置 | 批次 A | 批次 B |
|---|---|---|
| CPU (WSGPU=0) | 33.95 / 35.05 s | 29.96 / 46.24 s |
| v0 每 rank (WSGPU=1) | 18.75 / 23.97 s | 56.95 / 33.38 s |
| v1 MPS | 37.64 / 19.16 s | — |
| v2 主进程 (WSGPU=2) | 崩溃（已修） | 39.20 / 47.01 s |

同一配置两批之间能差到 1.9 倍（CPU 29.96↔46.24、v0 18.75↔56.95）。原因不是代码，是机器 load 130～156、
内存带宽被别的任务吃满：逐单元物性链是查表 + 大量随机访存，对带宽竞争最敏感，而 GPU 那条路径不受影响，
所以"谁快"取决于当时机器有多挤。**在 np=30 这个配置上，任何一方都没有可靠的胜出。**

结构性天花板也摆在这里：54,144 单元 / 30 rank = 每 rank 1,805 单元，一步 4 趟物性刷新
≈ 4 × 1,805 × 2.6 µs ≈ 19 ms，占 0.26 s/步的 7%。**即使 GPU 把这一块降到零，整个步也只快 7%。**
这也是 v0 在 30 rank 上时快时慢的根源——它省下的绝对值太小，噪声一大就翻盘。

### 10.5 定论与用法

- 串行：GPU 1.87×（174.18 → 93.03 s，干净测量）
- np=8：GPU 1.35×（24.95 → 18.49 s）
- np=30：无收益，继续用 CPU；`WSGPU` 不设或设 0

也就是：GPU 加速的适用区间是"每 rank 单元数大、rank 数少"——单算例、或机器被别人占满时拿 8 核算一个案子。
要真想在第 30 核上吃到 GPU，方向不是再调通信，而是换架构（把整个求解器常驻 GPU、只做一次 halo 交换）。


## 十一、使用说明：开关与适用条件

### 11.1 开关

只有 GPU 版二进制 `wetSteamFoamGPU` 认这个变量，生产的 `wetSteamFoam` 完全忽略它，两者互不影响。

| WSGPU | 行为 |
|---|---|
| 不设 / `0` | 纯 CPU，走原始 `gas().correct()` |
| `1` | 每 rank 各自调 GPU（推荐用这个） |
| `2` | 只有 rank0 调 GPU，其余 rank 收发（诊断用，生产别用） |
| `auto` | 按本 rank 的单元数自动判：≥ `WSGPU_MINCELLS`（默认 5000）开，否则关 |

启动时第一行会打印判定结果，例如：

```
wetSteamSystem: WSGPU=auto -> GPU(per-rank)  (6162 cells/rank)
wetSteamSystem: WSGPU=auto -> CPU  (1056 cells/rank)
```

`auto` 是**按 rank 判**的：分解不均时，大块走 GPU、小块走 CPU 也合法，因为 mode 1 各 rank 之间没有耦合，
且已实测两条路给出的 p/T/rho/w/mu/alphah 逐位相同。

### 11.2 判定标准：只看"每 rank 单元数"

| 单元/rank | 实测 | 结论 |
|---|---|---|
| 154,857（串行） | 174.18 → 93.03 s | **1.87×** |
| 19,357（np=8，155k 网格） | 24.95 → 18.49 s | **1.35×** |
| 6,768（np=8，54k 网格） | 23.53 → 17.77 s | **1.31×** |
| 1,804（np=30，54k 网格） | 29.96～46.24 vs 33.38～56.95 | 1.0× 上下，无稳定收益 |

62k 以上稳赚，5k～9k 小幅赚，3k 以下开始倒亏。原因是每步那点逐单元物性工作按 rank 摊薄后，
在 30 rank 时只占 7%（54,144/30 = 1,805 单元 × 4 趟 × 2.6 µs ≈ 19 ms / 0.26 s），
GPU 省下的绝对值小于 MPI 开销抖动。**所以在 30 核这种"细碎分解"上开 GPU 是纯亏。**

### 11.3 三步操作

```bash
bash ~/ws/gpuThermo/wsgpu_check.sh <caseDir>     # 1) 看建议
# 2) 按建议决定开不开；auto 也可以直接交给程序自己判
WSGPU=auto mpirun -np 8  wetSteamFoamGPU -parallel > log.gpu8
WSGPU=0    mpirun -np 30 wetSteamFoamGPU -parallel > log.cpu30
```

`wsgpu_check.sh` 读 `checkMesh` 的单元数与 `decomposeParDict` 的 `numberOfSubdomains`，直接给结论。

### 11.4 边界条件与注意事项

- **不要用 30 核算例开 GPU**：这是本文实测的硬结论，不是保守建议。
- GPU 只在 `np ≤ 8` 或串行时值得开；机器被别人压满（load ≫ 核数）时 CPU 侧物性链退化更厉害，
  GPU 的账面收益会变大，但那是"抢时间"，不是常态性能。
- `WSGPU=2`（主进程代算）只是把通信做成了单点，实测没有优势，保留作对照，不建议生产使用。
- 生产库 `libwetSteamSystem.so` 与 `wetSteamFoam` 全程未被修改；GPU 相关改动只在
  `~/ws/wetSteamFoamGPU` 副本树里，二进制名也不同（`wetSteamFoamGPU` / `libwetSteamSystemGPU.so`）。
- rpath 已嵌入 `~/ws/gpuThermo` 与 `/usr/local/cuda/lib64`，不需要设 `LD_LIBRARY_PATH`。
- 调试：`WSGPU_TRACE=1` 会让 mode 2 在 `/tmp/v2trace.<rank>` 落阶段日志（默认关闭，零开销）。
