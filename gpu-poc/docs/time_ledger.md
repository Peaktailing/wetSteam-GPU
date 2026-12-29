# 时间账本（case_TVR_v9_open_D492_sst, 35,200 hex, 单卡）

环境注记：计时期间 GPU 上有 Xorg/gnome-shell gdm 图形会话占约 100%（106 MiB，非计算进程）；正式计时须注明或避开。
所有读数来自 `logs/`（poc_step1/timing.txt、poc_probe.log、nsys_run.log）与 2026-12-24 `logs/poc_probe2.log`。

## 1. 一次性装载 vs 外循环（旧文档 TOTAL 口径修正）
`results/poc_step1/timing.txt`：
- loadMesh 221.1 + loadFields 191.7 + cyclicSetup 4.04 + init 2.15 + rhoEqn_init 1.04 + dump 8.27 = **428.3 ms（一次性）**
- 进程 TOTAL 707.07 ms → 外循环 = 278.7 ms / 4 outer = **69.7 ms/outer**（与 §10.3 阶段和 ~73 ms 一致）。
- 旧 `poc_mcgs.log` 588.755 ms 的 TOTAL 未扣全一次性项（只扣 load 74.1），故 128.7 ms/outer 属口径错误。

## 2. 当前探针版（带 D2H dump，非正式计时）
`logs/poc_probe2.log`（4 outer，POC_PROBE 打开，结果 287 个 bin 落盘）：
- TOTAL(all incl load) = 4759.953 ms，per-outer = 1189.988 ms（远大于 69.7，因 POC_PROBE 每阶段同步 dump）。
- 逐阶段（total, per-outer）：
  - 08_wEqn 22.756 / 5.689
  - 09_steamCorrect2 10.379 / 2.595
  - 10_pEqn_prep 20.956 / 5.239
  - 11_pEqn_solve 38.349 / 9.587
  - 12_pEqn_post 20.705 / 5.176
  - 13_turbCorrect 16.562 / 4.140
  - 99_dump 2.969 / 0.742

## 3. 计时机制本身的开销（重要结论）
`ST` 每阶段 `cudaEventCreate`×2 + `cudaEventRecord` + `cudaEventSynchronize` + `cudaEventDestroy`，且析构即同步 → 在每个阶段边界强制 GPU 排空、打断异步流水，事件创建/销毁亦计入 wall。
- `poc_probe.log` [ledger] OUTER_LOOP_WALL total=617.034 ms, per-outer=154.259 ms（探针 D2H 阻塞）。
- 正式计时必须去掉每阶段同步（改为持久事件池 + 末尾统一 Sync）或使用 nsys/CUDA Graph；现存 69.7 ms/outer 分解中 ST 同步开销占比不可忽略。

## 4. nsys 全程序分类（logs/nsys_run.log；nsys 放大 API 时间）
- kernel 总执行 ≈ 35–36 ms/全程序。Top：k_gasProps 78 次/7.70 ms(98.7 µs)、k_invertT 16/7.30(456 µs)、mcgsColorKernel 1204/5.02、kResidNormSq 70/4.82、k_eqPsi 18/2.22；其余均 <1.5 ms。
- 裸机单次 launch ≈ 2 µs（nsys 报 11.2 µs 为插桩放大）。
- API：cudaLaunchKernel 7153 次 80.0 ms、cudaMemcpy 1329/96.3 ms、cudaMalloc 1279/89.8 ms(max 33.2)、cudaFree 1024/43.9 ms、cudaMemset 1373/9.3 ms、cudaEventSync 62/6.2 ms、cudaDeviceSync 41/0.56 ms、cudaEventRecord 124/1.18 ms。
- 结论：GPU 实际计算仅 ~35 ms/全程序；wEqn 14 ms 里 GPU 计算 ~2–3 ms，其余为 host launch（109 iter × ~32 launch × 2 µs ≈ 7 ms）+ 残差同步/LDU 装配；turbCorrect 518.8 ms 与 GPU 计算无关（kOmegaWall/kWallWave 仅 µs 级）；cudaMalloc/Free 全程序 134 ms 是 host 大头。

## 5. 尚未完成
逐阶段 CUDA-event（kernel 执行 vs launch vs host 同步）细分：现有 ST 计时污染重，需改造为持久事件池（不逐次创建/同步）后重跑正式 20 步。

## 2026-12-24 续做计时（正式无探针 20 步）
- 条件：NVIDIA H200 NVL，nvidia-smi 0% / 4 MiB used（本次 gdm/Xorg 不占 GPU，旧 gdm 100% 扰动不适用）。
- 正式 20 步（results/poc_20step/run1）：OUTER_LOOP_WALL total=109.785 ms per-outer=27.446 ms (nOuter=4)；TOTAL(all incl load)=293.318 ms per-outer=73.330 ms。一次性装载/init/dump 合计约 183.5 ms。
- probe2 分阶段（含 D2H dump，非正式）：01_init 1.477 / 02_rhoEqn_init 1.762 / 03_UEqn_asm 12.382 / 04_UEqn_solve 21.510 / 05_EEqn_asm 15.604 / 06_EEqn_solve 7.746 / 07_steamCorrect1 14.562 / 08_wEqn 22.682 / 09_steamCorrect2 10.594 / 10_pEqn_prep 21.755 / 11_pEqn_solve 36.921 / 12_pEqn_post 21.345 / 13_turbCorrect 15.050 / 99_dump 5.489 ms；TOTAL 375.245 ms。
- 未改项：ST 计时仍每阶段 create+sync+destroy，尚未改持久事件池；CUDA-event 细分沿用 nsys 旧账（kernel 总 ~35–36 ms；k_gasProps 78/7.70ms、k_invertT 16/7.30ms、mcgsColor 1204/5.02、kResidNormSq 70/4.82；API cudaLaunchKernel 7153/80.0ms、cudaMemcpy 1329/96.3、cudaMalloc 1279/89.8、cudaFree 1024/43.9）。

## 2026-12-25 修复后正式 20 步计时
- 5×4 outer 无探针，5/5 exit 0；run1 OUTER_LOOP_WALL total=125.450 ms per-outer=31.363 ms，TOTAL=309.501 ms per-outer=77.375 ms（较修复前 27.446/293.318 ms 略增，来自 EEqn 每次重算 alphaEff 与诊断探针保留的额外 dump/guard 路径，后续清理探针可回收）。


## 2026-12-25 本轮（meshWave + alphaEff BC 修复后）计时
- 条件：无调试开关，NVIDIA H200 NVL（沿用上轮 nvidia-smi 0% / 4 MiB 口径；本轮未再单独抓 nvidia-smi）。
- 正式 5×4 outer（results/poc_20step/run1..5，5/5 exit 0）：run1 OUTER_LOOP_WALL total=106.738 ms，per-outer=26.684 ms；TOTAL(all incl load)=300.194 ms，per-outer=75.049 ms；00_loadMesh 103.240 ms、00_loadFields 63.068 ms、01_init 8.291 ms（含 host meshWave 一次）、99_dump 3.906 ms。
- 分段（run1，总 106.738 ms）：03_UEqn_asm 6.228 / 04_UEqn_solve 19.137 / 05_EEqn_asm 10.881 / 06_EEqn_solve 6.809 / 07_steamCorrect1 7.705 / 08_wEqn 18.692 / 09_steamCorrect2 7.177 / 10_pEqn_prep 1.680 / 11_pEqn_solve 27.530 / 12_pEqn_post 2.601 / 13_turbCorrect 10.881 ms（per-outer 分别 1.557/4.784/2.720/1.702/1.926/4.673/1.794/0.420/6.882/0.650/2.720 ms）。
- 机制未改：ST 仍 create/record/sync/destroy 每阶段同步，尚未实现持久事件池；CUDA-event 的 kernel/launch/host 细分账本仍未补，沿用 nsys 旧账（kernel 总 ~35–36 ms/全程序，cudaLaunchKernel 7153/80.0ms，cudaMalloc 1279/89.8ms 等）。

## 2026-12-25 21 s 性能回退定位与修复（wallDist 拓扑）
- 现象：加 correctBoundaryPointCells 后整跑 21.9 s（user 21.4 s），但 `wallDistY` 分段只有 wave 8.1 ms + correction 17.4 ms；`trChk` host 计时单 kernel 最大 0.79 ms、1603 次 kernel 合计 <1 s。
- 根因：`Mesh` 新增 `std::vector<double> hostPts` / `std::vector<std::vector<int>> hostFaces`（141430 个 vector）。大量 `__global__` kernel 签名是 `const Mesh m` 按值传参（kDivTensorFaces、kGrad*、kInterp*、kFvmDiv* 等），每次 launch 深拷贝整棵 host 拓扑，4 outer 累计 21 s。
- 修复：host 拓扑移出 `Mesh`，改为 `meshio.cpp` 静态全局 + `meshHostPts()` / `meshHostFaces()` 访问器；`wallDistY` 改用访问器；`Mesh` 恢复原大小。
- 复测（POC_PROBE 开）：real 0.95–0.98 s；OUTER_LOOP_WALL 288.7–332.9 ms（72–83 ms/outer）；TOTAL 633–652 ms（158–163 ms/outer）；01_init 16.8 ms（含 wallDist 25 ms 的一次性开销在 timer 外）。
- 另：turb k/omega 增加 `cTurbF=ctrlS(1e-8,0.05,2)` 用于最后一个 outer（对齐 fvSolution `(k|omega)Final` tol 1e-8）；对 k/omega 场与 golden 偏差基本无影响（maxrel 仍 0.4275@5763 / 0.4506@3520）。

## 2026-12-25 5×4 outer 正式多步 + 事件池 + k/omega 限制器
- 修复：poc.cu 扩展为 5 时间步×4 outer=20 outer（dt=1e-7，写 5 个时间目录 `0.0019617331..0.0019621331`），快照/写场移到每时间步末一次（97_writeStep n=5）；持久 CUDA event 池 + wall/gpu/wait 三列账本（`g_evAll/g_evFree`、StageTimer，去每阶段 create/sync/destroy）。
- 计时（含 5 次 ASCII 写场）：OUTER_LOOP_WALL total=6684.7 ms，per-outer=334.2 ms；其中 97_writeStep 约 4491 ms（~898 ms/step），纯计算约 12 阶段合计 ~90 ms/outer；TOTAL(all incl load)=7140.6 ms，per-outer=357.0 ms。事件池三列 wall/gpu 基本相等、wait≈0（host 未被同步阻塞）。
- turb.cu：kDivLU/omegaDivLU 接入 cellLimited Gauss linear 1（kLim* kernel + minmod）；kEqn/omegaEqn dump 改未折叠（diag−bndDiag、source−bndSrc，另存 *_fold）；kOmegaPin 邻行 source 折入对齐 OF7 setValues；新增 TURB_STAGE 阶段快照。
- poc/fv/wsfv：LduMatrix 追加标量 bndSrc，kFvmDivBndKernel/kFvmLapBndKernel 累计 Dirichlet/cyclic 边界源项；EEqn dump 改未折叠（o0_EEqn_diag/source + *_fold）。LIB=0/POC=0 编译通过（bndSrc 版最后一次 probe2 因授权超时未完成；上一条已编译版 20 outer 正常）。

## 2026-12-27 nonOrthDeltaCoeff 版计时（gmx 污染，非正式）
- 条件：NVIDIA H200 NVL；同机用户 gmx 4 进程（PID 1956299/1956300/1956301/1956306，`gmx mdrun`，已运行 4h+，各 574 MiB）占 GPU util 99%，**未杀进程**，故本轮所有正式计时均带争用，不能作 M1 性能门禁。
- `POC_NSTEPS=1 POC_PROBE=results/probe_nonorth1`（含全量 D2H probe，非正式）：TOTAL 6302.655 ms，per-outer 1575.664 ms；仅用于数值对照。
- `POC_NSTEPS=5` 无 probe（`results/poc_nonorth5`）：TOTAL 26967.845 ms，per-outer 1348.392 ms。
- `POC_NSTEPS=20` 无 probe（`results/formal20_nonorth`）：exit 0；OUTER_LOOP_WALL total=101827.612 ms（nTotalOuter=80，per-outer=1272.845 ms）；97_writeStep wall=9651.514 ms（n=20 时间步，约 482.6 ms/步；per-outer 列 120.644 ms）；99_dump 2.964 ms；TOTAL(all incl load)=108362.773 ms，per-outer 1354.535 ms。纯计算（扣 writeStep/load/init）约 92.2 s/80 outer≈1152 ms/outer，受 gmx 污染约 3–4×。
- 分阶段（20 步，ms total）：03_UEqn_asm 7609.6 / 04_UEqn_solve 16295.0 / 05_EEqn_asm 11384.3 / 06_EEqn_solve 5047.7 / 07_steamCorrect1 824.5 / 08_wEqn 7608.0 / 09_steamCorrect2 826.9 / 10_pEqn_prep 9323.0 / 11_pEqn_solve 27786.1 / 12_pEqn_post 3817.4 / 13_turbCorrect 7229.8 ms。
- 待办：等 gmx 结束、nvidia-smi util 回 0% 后清调试开关重跑 20 步，把干净计时写入正式表；ST 持久事件池仍在，CUDA-event 细分账本沿用旧 nsys。

### 补充（turb.cu nonOrth 修正后，仍 gmx 污染）
- `POC_NSTEPS=1 POC_PROBE=results/probe_nonorth2`：TOTAL 6893.205 ms，per-outer 1723.301 ms（含全量 D2H probe）。
- `POC_NSTEPS=20` 无 probe（`results/formal20_nonorth2`）：OUTER_LOOP_WALL total=101088.451 ms（80 outer，per-outer 1263.606 ms）；97_writeStep 9651.713 ms（20 步，约 482.6 ms/步）；TOTAL(all incl load)=107873.472 ms，per-outer 1348.418 ms。gmx 4 进程（PID 1956299/1956300/1956301/1956306）仍在，非干净计时。

## 2026-12-28 本轮计时状态（仍被同机 gmx 占用，无干净 20 步）
- `nvidia-smi`：GPU util **93%**，used 2330 MiB；占用进程为新的用户 gmx 批次 PIDs **2287629/2287630/2287635/2287636**（各约 574–578 MiB）；未触碰用户进程。
- 1 步 probe（`results/probe_ext3`，含 D2H probe，非正式）：`13_turbCorrect` wall=157.2 ms、n=1（修正后只调 1 次）；10_pEqn_prep 449.4 / 11_pEqn_solve 1022.1 / 12_pEqn_post 144.8 / 97_writeStep 1024.9 ms；TOTAL 5056.7 ms，per-outer 1264.2 ms。受 gmx 污染。
- 本轮无干净无 probe 20 步计时写入；不更新性能门禁结论。待 gmx 结束、GPU util 回 0% 后再跑 `POC_NSTEPS=20` 取正式计时（纯计算 vs 97_writeStep）。
- 补充（20 步稳定性复跑，仍 gmx 污染）：`POC_NSTEPS=20` 无 probe（`results/formal20_ext3`，`logs/formal20_ext3.log`）exit 0、无 NaN；`13_turbCorrect n=20`（每时间步 1 次，确认时机修正生效）。计时：OUTER_LOOP_WALL 70675.412 ms /80 outer（883.443 ms/outer）；97_writeStep 20643.284 ms /20 步（约 1032.2 ms/步）；01_init 128.9 ms、00_loadMesh 219.1 ms、00_loadFields 107.1 ms、99_dump 5.3 ms；TOTAL 74317.385 ms，per-outer 928.967 ms。纯计算=OUTER−97_writeStep≈50.03 s/80 outer≈625 ms/outer（仍受 gmx 96% 污染，不能作为 M1 性能门禁；干净计时待 GPU 空闲）。
