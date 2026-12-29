# EEqn 矩阵对比 / y.b 口径核查（probe2 重跑后，只读分析）

日期：2026-12-26。对比对象：`results/probe2/o*_EEqn_*`（ours，outer0）vs 冻结 golden
`ref/dump_step1/EEqn.{diag,source,upper,lower}`（post-relax 口径）。网格 nC=35200，
nI=69770，nB=71660。未改 `src/*.cu`、`include/*`、`docs/*`。

## 1. `tools/walldist_check.py` 解析修复

### 1.1 问题
服务器 OF7 `polyMesh/faces` 为紧凑格式 `4(1 26 1051 1026)`（每面带顶点数前缀），
原 `label_list` 断言 `toks[start]=="("`，遇到前缀数字即抛
`AssertionError: toks[start]=="("`。

### 1.2 改动（仅 `parse_mesh` 与 tokenizer，未动其他逻辑）
- 新增 `face_entry()`：兼容两种面条目——紧凑 `N(v0 … vN-1)` 与旧式 `(v0 … vN-1)`；
  返回值游标跳过闭括号（`start + n + 2`，修正了首版 `start+1+n` 少跳闭括号的越界）。
- `_tokens()`：把 `;` 视为分隔符（boundary dict 的 `nFaces 40;` 等尾分号不再粘进数字）。
- `owner`/`neighbour`：纯 label list `N( v0 v1 … )`，沿用 `label_list`（`index("(")`
  跳过前面的计数行）；`points` 嵌套 `( (x y z) … )` 沿用 `scalar_list`。

### 1.3 校验
- `python3 -m py_compile tools/walldist_check.py` 通过。
- 合成六面体网格（紧凑 faces + 分号 boundary + cyclic/wall 两类片）解析断言全部通过。
- 服务器真实网格只读解析（内存内执行，未写服务器文件）：
  nPts=71662，nFaces=141430，nOwner=141430，nNeighbour=69770，nBnd=71660；
  面片全为四边形；顶点索引 ≤71661；13 个 patch 的类型/面数/起始面与 boundary 文件一致：

| patch | type | nFaces | startFace |
|---|---|---:|---:|
| motive_inlet | patch | 40 | 69770 |
| suction_inlet | patch | 24 | 69810 |
| outlet | patch | 76 | 69834 |
| nozzle_wall | wall | 88 | 69910 |
| nozzle_out | wall | 36 | 69998 |
| chamber_wall | wall | 126 | 70034 |
| mix_wall | wall | 176 | 70160 |
| diff_wall | wall | 130 | 70336 |
| cav_wall | wall | 80 | 70466 |
| axis_rod | symmetryPlane | 478 | 70546 |
| lip_wall | wall | 6 | 71024 |
| cyclicMinus | cyclic | 35200 | 71030 |
| cyclicPlus | cyclic | 35200 | 106230 |

> 注意：`axis_rod` 类型是 `symmetryPlane`（不是 `symmetry`/`wall`），脚本 wall 判定
> 只认 `type=="wall"`，对称面片不会被当壁面 origin。

服务器端试跑命令（脚本上传由用户统一做；本侧未上传）：

```
python3 tools/walldist_check.py --mesh ref/case/constant/polyMesh \
  --gold ref/dump_perouter/o0_y.c --ours results/probe2/init_y_c.bin --tol 1e-8 \
  > logs/walldist_check.log
```

## 2. EEqn 矩阵对比（o0 ours vs golden step1，post-relax）

### 2.1 数值汇总

| 字段（ours dump） | n | maxAbs | meanAbs | maxRel | worstAbs 格/面 |
|---|---:|---:|---:|---:|---|
| diag 未折叠 `o0_EEqn_diag` | 35200 | 2.6324e-02 | 2.7283e-04 | 0.9731 @16352 | c0：ours 5.8645e-02 / gold 3.2321e-02 |
| diag 折叠 `o0_EEqn_diag_fold` | 35200 | 2.6325e-02 | 2.7287e-04 | 0.9731 @16352 | c0 |
| diag 松弛前 `o0_EEqn_pre_diag` | 35200 | 1.1332e-01 | 6.5428e-03 | 0.5373 @4936 | c34667：ours 1.1331e-01 / gold 2.2663e-01 |
| source 未折叠 `o0_EEqn_source` | 35200 | 7.3004e+04 | 7.5167e+02 | 0.9848 @16352 | c0：ours 1.6226e+05 / gold 8.9261e+04 |
| source 折叠 `o0_EEqn_source_fold` | 35200 | 7.3007e+04 | 7.5175e+02 | 0.9848 @16352 | c0 |
| source 松弛前 `o0_EEqn_pre_source` | 35200 | 3.0080e+05 | 1.7574e+04 | 0.6414 @16732 | c34667：ours 3.0061e+05 / gold 6.0141e+05 |
| upper `o0_EEqn_upper` | 69770 | 1.5466e-05 | 1.3560e-07 | 3.2396 @3391 | f2503：ours -1.4689e-05 / gold -3.0155e-05 |
| lower `o0_EEqn_lower` | 69770 | 1.5449e-05 | 1.3663e-07 | 2.1896 @2998 | f2503：ours -1.8661e-05 / gold -3.4110e-05 |

比率统计（ours/gold，仅分母 >1e-9 格）：

- 折叠/未折叠 diag：min 0.9805，中位 1.0000，max 1.0173；source 中位 1.0000，max 1.0003。
- golden/ours 未折叠：diag 中位 0.9787，source 中位 0.9774（golden 中位低约 2.2%）。
- `he_after_EEqn`：maxAbs 4.0316e+04 @c4914（ours 2.5881e+06 / gold 2.5478e+06，约 1.58%）。

### 2.2 口径对齐判断

1. **golden 对应 post-relax 快照**：松弛前 `pre_diag/pre_source` 明显更差
   （diag maxAbs 约为 post 的 4.3×，source 约 4.1×）；post-relax 的 `diag/source` 才与
   golden 对齐。`relaxMatrix(E, alphaH=0.5, he.f)` 在 `pre_*` 之后调用，时序一致。
2. **未折叠与折叠副本口径均可对齐 golden**：fold/unfold 中位比 1.0000，两者对 golden
   的偏差几乎相同。未折叠口径（`diag - bndDiag`、`source - bndSrc`，即 `dumpUnf` 输出）
   与 golden `fvMatrix::diag()/source()` 口径一致；对比时用 `o0_EEqn_diag/source` 即可。
3. **内部 off-diag 基本对齐**：upper/lower 量级本身很小（meanAbs 1.36e-7，maxAbs 1.55e-5）；
   maxRel 3.24/2.19 出现在近零项（小分母），不代表实质偏差。
4. **残余偏差集中在最内圈径向带**：diag ratio>1.3 的格共 3143 个，全部落在
   r=sqrt(y²+z²) < 4.1e-3 的最内圈（中位 r=1.77e-3，其余格中位 r=1.02e-2），即
   `axis_rod` 对称面邻域。最差格：
   - c16352，坐标 (0.2796, 0.0007, ~0)，diagR=1.973、srcR=1.985；
   - c16353/16201/17569/17720 等同一轴向带，ratio 1.96–1.98；
   - c0（motive_inlet / axis_rod / cyclic 交界），diagR=1.814、srcR=1.818。
   c34667（大源项格）diag/source 与 golden 几乎完全相等。
5. **输入场已排除**：该高偏差带内 ours/gold 的 rho、he、alpha、alphaEff、alphat、vol
   中位比均为 1.000；对称面 `phi_b=0`，cyclic `phi_b ≤ 2.41e-11`。矩阵膨胀不是由
   输入状态偏差带入。

### 2.3 候选根因排序（最内圈 ~2× 膨胀，diag 与 source 同步偏高）

1. **边界耦合系数记账偏差（首要候选）**：`bndDiag/bndDiagAbs/bndCoupled/bndOff/bndSrc`
   在对称面/环向 cyclic 邻域重复计入或权重错误。松弛 kernel（`kRelaxKernel`）用
   `D1 = diag - bndDiag + bndDiagAbs`、`sumOff + bndOff` 定新对角
   `D3 = max(|D1|, so)/αH`，并把 `(D3 - diag_old)·f.c` 加进 source；边界系数口径偏差
   会经松弛同时放大到对角与源项，与观测到的 diag/source 同步 ~2× 吻合。
   待办：补 dump `bndDiag/bndDiagAbs/bndCoupled/bndOff/bndSrc`，对照 OF7
   `fvMatrix` boundaryCoeffs / coupled 系数逐面复核最内圈格。
2. **最内圈内部面邻接/面权错误**：owner-neighbour 配对、upwind weight、deltaCoeff、
   magSf 在轴杆附近可能有误；upper/lower 总量级对齐，但尚未逐面核对该带内部面的
   φ 与扩散系数 K。
3. **松弛 kernel 与 OF7 `lduMatrix::relax` 口径不一致**：边界对角绝对值、耦合 off-diag
   计入 `sumOff` 的方式可能与 OF 不同；在 off-diag 占比小的格上被放大。

> 本轮未改源码；以上排序供 `turb.cu`/`fv_kernels.cu`/`ldu` 修改者按序核查。

## 3. `y.b` / `y_after_turb.b` 含义核查

- 长度：`y.b`、`y_after_turb.b` 均为 nB=71660（边界面场）；`y.c`/`y_after_turb.c`
  为 nC=35200（单元格场）。`y_after_turb.*` 与 `y.*` 同分布（min/max/mean 一致），
  turb 阶段不重算壁面距离。
- 分片对照（golden `y.b` vs `y.c[faceCell]`）：

| patch | 性质 | y.b 取值 | 与 y.c 关系 |
|---|---|---|---|
| nozzle_wall / nozzle_out / chamber_wall / mix_wall / diff_wall / cav_wall / lip_wall | wall | 2.22e-16（≈0） | 面在壁面上，壁面距离为 0；**不是**邻格距离 |
| axis_rod | symmetryPlane | 3.98e-3 – 6.22e-2 | 邻格 y.c 拷贝（zeroGradient） |
| motive_inlet / suction_inlet / outlet | 边界 | 邻格拷贝 | 与 y.c 差 ~3e-4–7e-4 |
| cyclicMinus / cyclicPlus | cyclic | 邻格拷贝 | 与 y.c 差 ~3.6e-5 |

- 壁面片 `deltaCoeff.b ≈ 1/y.c`：642 个壁面格 `deltaCoeff·y.c` 中位 1.000
  （非正交/斜切面 0.807–2.640），与 `y.b=0` 不矛盾——deltaCoeff 是面到邻格心的
  几何倒数，y.b 是面到壁面的距离。

**结论：3520（及任意邻壁格）的壁面距离必须取单元格场 `y.c`，不能用边界面场 `y.b`；
wall 片上 y.b 恒为 0，直接喂壁面函数会得到零距离。**
