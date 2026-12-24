#!/usr/bin/env python3
"""HEM solver v2 —— 在 hem_solver.py 基础上做三处数值修复（2026-11-16）。

与 v1 的差别（逐条对应 HANDOFF §17.27.4 的修正顺序）：
  ① **CFL 剔除楔面**：2.5° 楔的两张 θ 面是 2D 对称面，法向没有波传播，
     但 v1 把它们算进 λ 求和，且其面积(dr*dz)比径向面大一个量级，
     把全局 dt 压到 1e-9。剔除后 dt 由径向/轴向面控制。
  ② **二阶重构**：单元中心做 (x,r) 平面最小二乘梯度 + Barth-Jespersen 限幅
     （minmod 类），面值 φL/φR 线性外推到面心，再进 HLLC。recon=0 可退回一阶做 A/B。
  ③ **软启动**：出口背压从初场压力线性升到 pOutlet，避免 t=0 的压缩冲击波打穿喉部。
     另可设 warmSteps：前 N 步用一阶 + 小 Co 起流，之后切二阶。

用法：
  python hem_solver2.py CASE TAG TEND TSNAP MAXSTEP
  recon / warmSteps / rampT 从 constant/hemDict 读（缺省 2 / 200 / 3e-4）。
"""
import os
import re
import sys
import time as _time
import numpy as np

CASE = sys.argv[1] if len(sys.argv) > 1 else "."
TAG = sys.argv[2] if len(sys.argv) > 2 else "hem"
TEND = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0e-3
TSNAP = float(sys.argv[4]) if len(sys.argv) > 4 else 2.5e-4
MAXSTEP = int(sys.argv[5]) if len(sys.argv) > 5 else 40000


def read_dict(fn):
    txt = open(fn).read()
    txt = re.sub(r"%[^%]*%", "", txt)
    out = {}
    for m in re.finditer(r"(\w+)\s*([-+0-9.eE]+)\s*;", txt):
        out[m.group(1)] = float(m.group(2))
    return out


D = read_dict(os.path.join(CASE, "constant", "hemDict"))
pM, TM, uM = D["pMotive"], D["TMotive"], D["uMotive"]
pS, TS, uS = D["pSuction"], D["TSuction"], D["uSuction"]
pO = D["pOutlet"]
CO = D.get("maxCo", 0.3)
RECON = int(D.get("recon", 2))
WARM = int(D.get("warmSteps", 200))
RAMP_T = D.get("rampT", 3.0e-4)
EX_AXIS = int(D.get("excludeAxisRod", 1))
print("dict: pM=%.0f pS=%.0f pO=%.0f Co=%.2f recon=%d warm=%d rampT=%.2e"
      % (pM, pS, pO, CO, RECON, WARM, RAMP_T), flush=True)


# ---------------------------------------------------------------- tables
class Tab2:
    """axis1 = rho (log spaced), axis2 = e (lin spaced), 4 channels."""

    def __init__(self, fn):
        with open(fn) as f:
            np_, ne = (int(v) for v in f.readline().split())
            self.x1 = np.array([float(v) for v in f.readline().split()])
            self.x2 = np.array([float(v) for v in f.readline().split()])
            vals = np.loadtxt(f, max_rows=np_ * ne).reshape(np_, ne, 4)
        self.v = [vals[:, :, k] for k in range(4)]
        # 4 通道打平成 (n1*n2,4)：取一个角点就带回 4 个通道，32 B 正落在一个 cache line 内，
        # 随机访存次数从 16 次/单元降到 4 次/单元
        self.V4 = np.ascontiguousarray(vals).reshape(-1, 4)
        self.n1, self.n2 = np_, ne
        lg = np.log(self.x1)
        self.x1min, self.x1max = lg[0], lg[-1]
        self.x2min, self.x2max = self.x2[0], self.x2[-1]

    def __call__(self, rho, e):
        q1 = ((np.log(np.clip(rho, self.x1[0], self.x1[-1])) - self.x1min)
              / (self.x1max - self.x1min)) * (self.n1 - 1)
        q2 = (np.clip(e, self.x2min, self.x2max) - self.x2min) \
            / (self.x2max - self.x2min) * (self.n2 - 1)
        i1 = np.clip(np.floor(q1).astype(int), 0, self.n1 - 2)
        j1 = np.clip(np.floor(q2).astype(int), 0, self.n2 - 2)
        f1 = q1 - i1
        f2 = q2 - j1
        k = i1 * self.n2 + j1
        c00 = self.V4[k]
        c01 = self.V4[k + 1]
        c10 = self.V4[k + self.n2]
        c11 = self.V4[k + self.n2 + 1]
        f1v = f1[..., None]        # 用 ... 而不是 [:,None]：state_tab 会传进来二维网格
        f2v = f2[..., None]
        o = ((c00 * (1 - f2v) + c01 * f2v) * (1 - f1v)
             + (c10 * (1 - f2v) + c11 * f2v) * f1v)
        p, T, a, xq = o[..., 0], o[..., 1], o[..., 2], o[..., 3]
        p = np.clip(p, 100.0, 1.0e6)
        T = np.clip(T, 290.0, 700.0)
        a = np.maximum(a, 10.0)
        xq = np.clip(xq, 0.0, 1.0)
        return p, T, a, xq


TAB = Tab2(os.path.join(CASE, "constant", "hemTable.dat"))


def thermo(rho, e):
    if os.environ.get("HEM_IDEAL") == "1":
        rr = np.maximum(rho, 1e-9)
        p = np.maximum(0.4 * rr * e, 100.0)
        a = np.sqrt(np.maximum(1.4 * p / rr, 1.0))
        T = p / (rr * 461.5)
        return p, T, a, np.ones_like(p)
    return TAB(rho, e)


# ---------------------------------------------------------------- mesh
def read_poly(fn):
    txt = open(fn, errors="ignore").read()
    k0 = txt.find("(")
    head = txt[:k0]
    body = txt[k0 + 1: txt.rfind(")")]
    return head, body


MESH = os.path.join(CASE, "constant", "polyMesh")

head, body = read_poly(os.path.join(MESH, "points"))
npts = int(re.findall(r"(\d+)\s*\(", head + "(")[-1])
P = np.array([float(v) for v in re.findall(r"[-+0-9.eE]+", body)][:3 * npts]).reshape(npts, 3)
print("points", npts)

txt = open(os.path.join(MESH, "faces")).read()
k0 = txt.find("(")
nf = int(re.findall(r"(\d+)\s*\(", txt[:k0 + 1])[-1])
body = txt[k0 + 1:]
regs = list(re.finditer(r"(\d+)\(([^)]*)\)", body))
assert len(regs) == nf, (len(regs), nf)
cnt = np.array([int(m.group(1)) for m in regs], dtype=np.int32)
flat = np.fromiter((int(v) for m in regs for v in m.group(2).split()), dtype=np.int32)
off = np.cumsum(cnt) - cnt
own = np.array([int(v) for v in re.findall(r"\d+", open(os.path.join(MESH, "owner")).read().split("(", 1)[1])])
nei_txt = open(os.path.join(MESH, "neighbour")).read()
nei = np.array([int(v) for v in re.findall(r"\d+", nei_txt.split("(", 1)[1])])
n_internal = nei.size
ncell = own.max() + 1 if nei.size == 0 else max(own.max(), nei.max()) + 1
print("faces", nf, "internal", n_internal, "cells", ncell)

btxt = open(os.path.join(MESH, "boundary")).read()
patches = []
for m in re.finditer(r"(\w+)\s*\{([^}]*)\}", btxt):
    nm, blk = m.group(1), m.group(2)
    if "nFaces" not in blk:
        continue
    nfa = int(re.search(r"nFaces\s+(\d+)", blk).group(1))
    st = int(re.search(r"startFace\s+(\d+)", blk).group(1))
    ty = re.search(r"type\s+(\w+)", blk).group(1)
    patches.append((nm, ty, st, nfa))
print("patches:", [(p[0], p[2], p[3]) for p in patches])

# 面 → patch 名（逐面收支诊断用）
PNAME = np.array(["internal"] * nf, dtype=object)
for nm, ty, st, nf_p in patches:
    PNAME[st:st + nf_p] = nm

# ---------------------------------------------------------------- geometry
fC = np.zeros((nf, 3))
fS = np.zeros((nf, 3))
fa_idx = np.repeat(np.arange(nf), cnt)
fC = np.column_stack([np.bincount(fa_idx, weights=P[flat][:, k], minlength=nf) for k in range(3)])
fC /= cnt[:, None]
knot = np.repeat(off, cnt)
kk = np.arange(flat.size)
local = kk - knot
nxt = np.where(local == cnt[fa_idx] - 1, off[fa_idx], kk + 1)
va, vb = flat, flat[nxt]
cross = np.cross(P[va], P[vb])
for k in range(3):
    fS[:, k] = 0.5 * np.bincount(fa_idx, weights=cross[:, k], minlength=nf)
fA = np.linalg.norm(fS, axis=1)
n_hat = fS / fA[:, None]          # 常量，提到循环外（原来每步重算一次 132k×3 的除法）
print("area min/max", fA.min(), fA.max())

pref = np.zeros((ncell, 3))
cf_idx = np.concatenate([own[:nf], nei[:n_internal]])
ff_idx = np.concatenate([np.arange(nf), np.arange(n_internal)])
sgn = np.concatenate([np.ones(nf), -np.ones(n_internal)])
for _ in range(3):
    S = fS[ff_idx] * sgn[:, None]
    h = np.einsum("ij,ij->i", S, fC[ff_idx] - pref[cf_idx])
    Vp = h / 3.0
    cg = 0.75 * fC[ff_idx] + 0.25 * pref[cf_idx]
    vol = np.bincount(cf_idx, weights=Vp, minlength=ncell)
    for k in range(3):
        pref = np.column_stack([np.bincount(cf_idx, weights=Vp * cg[:, k], minlength=ncell)
                                for k in range(3)]) / np.maximum(vol, 1e-30)[:, None]
V = vol
print("V min/max/sum", V.min(), V.max(), V.sum())
# ---- 网格闭合度体检：每个单元的外向面积矢量和必须为 0（∮n̂dA ≡ 0）。
# 静场里唯一能给出"凭空加速度"的就是这一项：|Σn̂A|·p 就是残余压力力。
if os.environ.get("HEM_GEOMCHK"):
    sdA = np.zeros((ncell, 3))
    for k in range(3):
        np.add.at(sdA[:, k], own[:nf], fS[:, k])
        np.add.at(sdA[:, k], nei[:n_internal], -fS[:n_internal, k])
    mag = np.linalg.norm(sdA, axis=1)
    scl = np.maximum(V, 1.0e-30) ** (2.0 / 3.0)
    rel = mag / scl
    idx = np.argsort(-rel)[:12]
    print("\n单元闭合度体检（rel = |Σn̂A| / V^(2/3)，0 为理想）", flush=True)
    for i in idx:
        rc = np.hypot(pref[i, 1], pref[i, 2])
        print("  cell %5d x=%.4f r=%.5f V=%.3e |Σn̂A|=%.3e rel=%.3e"
              % (i, pref[i, 0], rc, V[i], mag[i], rel[i]), flush=True)
    print("最大 rel=%.3e  中位 rel=%.3e  超 1e-2 的单元数=%d / %d"
          % (rel.max(), np.median(rel), int((rel > 1e-2).sum()), ncell), flush=True)
    sys.exit(0)


# ---------------------------------------------------------------- 2D (x,r) 支撑
import iapws


def state_pt(p, T):
    s = iapws.IAPWS97(P=p / 1e6, T=T)
    rho = s.rho
    e = s.h * 1e3 - p / rho
    a = s.w
    x = s.x if s.x is not None else 0.0
    return rho, e, a, x


def state_sat(p, q=1.0):
    """饱和汽状态。**必须用干度取**：iapws 在 T==Tsat 的饱和线上返回液相分支，
    用 (p,Tsat) 取会把 606 kPa 生汽读成 rho=908 kg/m3 的液体（2026-11-16 踩过）。"""
    s = iapws.IAPWS97(P=p / 1e6, x=q)
    rho = s.rho
    e = s.h * 1e3 - p / rho
    return rho, e, s.w, s.T, s.x


prims = {}
TABINIT = int(os.environ.get("HEM_TABINIT", "1"))
MF_INLET = int(os.environ.get("HEM_MFIN", "0"))
RAMP_O = float(os.environ.get("HEM_RAMPO", "0") or 0)


def state_tab(p_target, rho_ref, e_ref, box_r=0.06, box_e=0.04):
    """在 (rho_ref, e_ref) 附近的盒子里，找"表插值出来的 p"最接近 p_target 的状态。

    目的只有一个：**让初场与边界幽灵落在同一套（表）口径上**。表是 92x130 的
    (rho,e) 双线性插值，在 28.6 kPa 处插出的 p 比 iapws 高 4.9%（30 011 vs 28 599）；
    若幽灵用 iapws 精确值、初场用表插值，每个进口面就永久承受 ~5% 假压缩，
    足以把喉部憋到音速、壁面薄单元堆到 1 MPa（静场里 |u| 从 3 爬到 1200 m/s）。
    搜索必须限制在真实状态附近，否则会挑到 580 K 的过热解（rho=0.11 也满足 p≈28.6 kPa）。
    """
    rr = rho_ref * (1.0 + np.linspace(-box_r, box_r, 17))[:, None]
    ee = e_ref * (1.0 + np.linspace(-box_e, box_e, 25))[None, :]
    R = np.repeat(rr, ee.shape[1], axis=1)
    Ee = np.repeat(ee, rr.shape[0], axis=0)
    pv, T, a, x = TAB(R, Ee)
    k = np.unravel_index(np.argmin(np.abs(pv - p_target)), pv.shape)
    return R[k], Ee[k], pv[k], T[k], a[k], x[k]


for nm, p, pn in (("motive", pM, 606000.0), ("suction", pS, 28599.0)):
    if TABINIT:
        rb, eb, ab, Tb, xb = state_sat(p)
        rho, e, pt, Tq, a, xq = state_tab(p, rb, eb)
    else:
        rho, e, a, Tq, xq = state_sat(p)
        pt = p
    u = uM if nm == "motive" else uS
    prims[nm] = dict(p=pt, T=Tq, u=u, rho=rho, e=e, a=a, x=xq)
    print("inlet %-8s 目标 %.0f → 表口径 p=%.0f (%.2f%%) T=%.1f rho=%.3f e=%.0f a=%.0f x=%.3f"
          % (nm, p, pt, 100 * (pt / p - 1), Tq, rho, e, a, xq))

if TABINIT:
    rb0, eb0, ab0, Tb0, xb0 = state_sat(pS)
    rho0, e0, pt0, Tq0, a0, xq0 = state_tab(pS, rb0, eb0)
else:
    rho0, e0, a0, Tq0, xq0 = state_sat(pS)
    pt0 = pS
U0 = 0.0
rho = np.full(ncell, rho0)
uu = np.zeros((ncell, 3))
uu[:, 0] = U0
E = rho * (e0 + 0.5 * U0 ** 2)
mom = rho[:, None] * uu

p_c, T_c, a_c, x_c = thermo(rho, E / rho - 0.5 * np.sum(uu ** 2, axis=1))

# ---- 1D 面积比初场（HEM_INIT 指向 init1d.npz）
# 冷启动时进口 606 kPa 对腔内 28.6 kPa 是 21:1 压比，等于在 1 mm 内跑激波管，
# 任何边界写法都救不了。这里直接把"已经在喷的射流"填进去：喷管段按等熵解给 (rho,e,u_x)，
# 下游保持吸气态，射流自己往静场里打。
INITF = os.environ.get("HEM_INIT", "")
if INITF:
    Q = np.load(INITF)
    rho = np.asarray(Q["rho"], float).copy()
    e_g = np.asarray(Q["e"], float).copy()
    ux_g = np.asarray(Q["ux"], float).copy()
    uu = np.zeros((ncell, 3))
    uu[:, 0] = ux_g
    mom = rho[:, None] * uu
    E = rho * (e_g + 0.5 * ux_g ** 2)
    p_c, T_c, a_c, x_c = thermo(rho, E / rho - 0.5 * np.sum(uu ** 2, axis=1))
    print("init1d: 用 %s ；rho %.3f..%.3f  |u|max=%.0f  p %.0f..%.0f"
          % (INITF, rho.min(), rho.max(), np.abs(ux_g).max(), p_c.min(), p_c.max()), flush=True)

print("init: p %.0f..%.0f  T %.1f..%.1f  a %.0f..%.0f"
      % (p_c.min(), p_c.max(), T_c.min(), T_c.max(), a_c.min(), a_c.max()))

# ---------------------------------------------------------------- BC maps
bpatch = np.empty(n_internal, dtype=object)
pname = np.empty(n_internal, dtype=object)
for nm, ty, st, nfa in patches:
    pname[st - n_internal: st - n_internal + nfa] = nm
inlet_cells = {}
for nm in ("motive_inlet", "suction_inlet", "outlet"):
    pass


def patch_faces(nm):
    for p in patches:
        if p[0] == nm:
            return np.arange(p[2], p[2] + p[3])
    return np.array([], dtype=int)


fp = {p[0]: patch_faces(p[0]) for p in patches}

# ---------------------------------------------------------------- CFL 掩码
# 2.5° 楔：楔面（wedge）与轴针面（axis_rod）法向无质量通量，剔除出 λ；
# 否则面面积 dr*dz 比径向面大一个量级，全局 dt 被压到 1e-9。
cfl_w = np.ones(nf)
for nm in ("wedge1", "wedge2"):
    cfl_w[fp.get(nm, np.array([], dtype=int))] = 0.0
if EX_AXIS:
    cfl_w[fp.get("axis_rod", np.array([], dtype=int))] = 0.0
print("CFL mask: off %d faces of %d" % (int((cfl_w == 0).sum()), nf), flush=True)

# ---------------------------------------------------------------- 梯度算子
NI = n_internal
aa, bb = own[:NI], nei[:NI]
C2 = np.column_stack([pref[:, 0], np.hypot(pref[:, 1], pref[:, 2])])
FC2 = np.column_stack([fC[:, 0], np.hypot(fC[:, 1], fC[:, 2])])
dP = C2[bb] - C2[aa]
dx_, dr_ = dP[:, 0], dP[:, 1]
wgt = fA[:NI] / np.maximum(dx_ * dx_ + dr_ * dr_, 1e-30)
mxx = np.bincount(aa, weights=wgt * dx_ * dx_, minlength=ncell) + \
      np.bincount(bb, weights=wgt * dx_ * dx_, minlength=ncell)
mrr = np.bincount(aa, weights=wgt * dr_ * dr_, minlength=ncell) + \
      np.bincount(bb, weights=wgt * dr_ * dr_, minlength=ncell)
mxr = np.bincount(aa, weights=wgt * dx_ * dr_, minlength=ncell) + \
      np.bincount(bb, weights=wgt * dx_ * dr_, minlength=ncell)
det = mxx * mrr - mxr * mxr
det = np.where(np.abs(det) > 1e-40, det, np.nan)
Wx, Wr = wgt * dx_, wgt * dr_          # 两侧同号，见推导
dLx, dLr = FC2[:NI, 0] - C2[aa, 0], FC2[:NI, 1] - C2[aa, 1]
dRx, dRr = FC2[:NI, 0] - C2[bb, 0], FC2[:NI, 1] - C2[bb, 1]
print("grad: det nan %d / %d" % (int(np.isnan(det).sum()), ncell), flush=True)

# ---------------------------------------------------------------- 邻接分组
# np.minimum.at / np.maximum.at 走的是 ufunc.at 的非缓冲慢路径（实测占 16% 总时间）。
# 这里改成"按归属单元预排序 + reduceat"，一次排序在初始化时做，循环里只做 gather+reduce。
# 语义完全等价：min/max 与累加顺序无关，逐位一致。
_NB_CELL = np.concatenate([bb, aa])       # 每个内部面对应的"另一侧"单元
_GRP_CELL = np.concatenate([aa, bb])      # 该面对应的归属单元
_ORD_NB = np.argsort(_GRP_CELL, kind="stable")
NB_SORT = _NB_CELL[_ORD_NB]               # (2NI,) 按归属单元排序的邻元
_SEG = np.searchsorted(_GRP_CELL[_ORD_NB], np.arange(ncell + 1))
SEG_ST = _SEG[:-1].copy()
SEG_ST[_SEG[:-1] == _SEG[1:]] = NB_SORT.size    # 空段（无内部面的单元）指向哨兵
NB_N = NB_SORT.size
_PAD = np.empty(NB_N + 1)
_RES = np.empty(ncell)
_T1 = np.empty(ncell)
_T5 = np.empty((ncell, 3))          # rmom/mom 是 3 个动量分量，不是 5 通道


def seg_extreme(vals_sorted, init, is_min):
    """按单元对 vals_sorted(2NI,5) 做段内 min/max，结果并入 init(ncell,5)。"""
    uf = np.minimum if is_min else np.maximum
    pad_v = np.inf if is_min else -np.inf
    out = init
    for k in range(5):
        _PAD[:NB_N] = vals_sorted[:, k]
        _PAD[NB_N] = pad_v              # 哨兵：空段取到它，min 时等价于恒等元
        uf.reduceat(_PAD, SEG_ST, out=_RES)
        uf(out[:, k], _RES, out=out[:, k])
    return out


def prim_from(mom_, rho_, E_):
    vel = mom_ / np.maximum(rho_, 1e-30)[:, None]
    kine = 0.5 * np.sum(vel ** 2, axis=1)
    e = np.maximum(E_ / np.maximum(rho_, 1e-30) - kine, 1.0e5)
    e = np.minimum(e, 3.05e6)
    p, T, a, xq = thermo(rho_, e)
    return vel, e, p, T, a, xq


def face_states(U, psi):
    """由单元守恒量 + 限幅因子给出内部面两侧的守恒量（一阶时 psi=0）。"""
    UL = U[aa] + psi[aa] * (Gx[aa] * dLx[:, None] + Gr[aa] * dLr[:, None])
    UR = U[bb] + psi[bb] * (Gx[bb] * dRx[:, None] + Gr[bb] * dRr[:, None])
    return UL, UR


# ---------------------------------------------------------------- solver
nstep = 0
t = 0.0
t0 = _time.time()
snap_i = 0
Gx = np.zeros((ncell, 5))
Gr = np.zeros((ncell, 5))
psi = np.ones((ncell, 5))
GM_hold = prims["motive"]
# 按设计质量流量反算进口速度：u = mdot / (rho * A_full)。
# 楔只有 5°（±2.5°），所以整周面积 = 楔内面积 × 72。字典里的 uMotive=30 折算下来是 637 kg/h，
# 是设计点 310.978 kg/h 的两倍，腔里必然顶压。
# 注意：GM 在循环里取的是 prims["motive"]（第 388 行），所以必须改 prims 本身。
MDOT = float(os.environ.get("HEM_MDOT", "0") or 0)
if MDOT > 0:
    _fa = 0.0
    for _nm, _ty, _st, _nf2 in patches:
        if _nm == "motive_inlet":
            _fa = fA[_st:_st + _nf2].sum()
    _Afull = 72.0 * _fa
    prims["motive"] = dict(prims["motive"])
    prims["motive"]["u"] = MDOT / (prims["motive"]["rho"] * _Afull)
    GM_hold = prims["motive"]
    print("MDOT 模式: 目标 %.4f kg/s，A_full=%.4e m2，rho=%.4f → uMotive=%.2f m/s"
          % (MDOT, _Afull, GM_hold["rho"], GM_hold["u"]), flush=True)
lastgood = None
_DBG_ONCE = [False]


def to_prim(UC, tag=""):
    r = np.maximum(UC[:, 0], 1e-5)
    v = UC[:, 1:4] / r[:, None]
    e = np.clip(UC[:, 4] / r - 0.5 * np.sum(v ** 2, axis=1), 1.0e5, 3.05e6)
    p, T, a, xq = thermo(r, e)
    return r, v, p, a, UC[:, 4]


from numba import njit, prange

FT = os.environ.get("HEM_FTOUCH", "1") == "1"


@njit(parallel=True, cache=True, nogil=True)
def _fs_touch(a):
    for i in prange(a.shape[0]):
        for j in range(a.shape[1]):
            a[i, j] = 0.0


# ------------------------------------------------------------ 3D 续跑（HEM_RESTART）
RSF = os.environ.get("HEM_RESTART", "")
if RSF:
    Q = np.load(RSF)
    rho = np.asarray(Q["rho"], dtype=np.float64).copy()
    UU = np.asarray(Q["U"], dtype=np.float64).copy()
    eg = np.asarray(Q["e"], dtype=np.float64).copy()
    if rho.size != ncell:
        raise SystemExit("restart 网格不符: %d vs %d" % (rho.size, ncell))
    mom = rho[:, None] * UU
    E = rho * (eg + 0.5 * np.sum(UU * UU, axis=1))
    t = float(Q["t"])
    print("restart: %s  t=%.9e  rho %.3f..%.3f  |u|max=%.0f  e %.4e..%.4e"
          % (RSF, t, rho.min(), rho.max(),
             np.sqrt((UU ** 2).sum(1)).max(), eg.min(), eg.max()), flush=True)
snap_i = int(np.floor(t / TSNAP)) if TSNAP > 0 else 0


# ------------------------------------------------------------ 64 B 对齐分配器
def _a64(n, w=8):
    """返回 (n,w) 视图，起始地址按 64 B 对齐、行跨距正好 w*8=64 B。
    这样一个单元/一个面正好占一条 cache line：读不再跨两行，写整行填满后
    Intel 的写合并能省掉 RFO（为写而先读）。"""
    buf = np.empty((n + 1) * w)
    off = int(-(buf.ctypes.data) % 64) // 8
    return buf[off:off + n * w].reshape(n, w)


PAD = os.environ.get("HEM_PAD", "1") == "1"


def _cell(n):
    if PAD:
        return _a64(n)
    return np.empty((n, 5))


# ------------------------------------------------------------ 空间重编号（RCM）
RENUM = os.environ.get("HEM_RENUM", "1") == "1"
perm = None


def _nb_stat(on, ne):
    d = np.abs(on[:NI].astype(np.int64) - ne[:NI].astype(np.int64))
    return (float(d.mean()), float(np.mean(d <= 256)), float(np.mean(d <= 4096)),
            int(d.max()))


if RENUM:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import reverse_cuthill_mckee

    _r = np.concatenate([own[:NI], nei[:NI]]).astype(np.int32)
    _c = np.concatenate([nei[:NI], own[:NI]]).astype(np.int32)
    A = coo_matrix((np.ones(_r.size), (_r, _c)), shape=(ncell, ncell)).tocsr()
    perm = np.asarray(reverse_cuthill_mckee(A, symmetric_mode=True), dtype=np.int64)
    inv = np.empty(ncell, dtype=np.int64)
    inv[perm] = np.arange(ncell)
    del _r, _c, A

    b0 = _nb_stat(own, nei)
    own = inv[own]
    nei = inv[nei]
    aa = inv[aa]
    bb = inv[bb]
    rho = rho[perm]
    mom = mom[perm]
    E = E[perm]
    V = V[perm]
    pref = pref[perm]
    det = det[perm]
    mxx = mxx[perm]
    mrr = mrr[perm]
    mxr = mxr[perm]
    # 注意：cfl_w 是面数组（np.ones(nf)，CFL 面掩码），绝对不能用格心 perm 重排
    b1 = _nb_stat(own, nei)
    print("RCM 重编号: 邻居索引 |i-j| 均值 %.0f → %.0f ；|i-j|<=256 占比 %.1f%% → %.1f%% ；"
          "<=4096 占比 %.1f%% → %.1f%% ；最大 %.0f → %.0f"
          % (b0[0], b1[0], 100 * b0[1], 100 * b1[1], 100 * b0[2], 100 * b1[2], b0[3], b1[3]),
          flush=True)
else:
    print("RCM 重编号: 关闭", flush=True)

# ------------------------------------------------------------ v8 并行内核准备
import hemfast_par
from numba import set_num_threads, get_num_threads

set_num_threads(int(os.environ.get("HEM_NT", "32")))

# 逐面边界编码：1=motive 2=suction 3=outlet 4=wall 5=其余(反射)
bcode = np.zeros(nf, dtype=np.int8)
for nm, ty, st, nfa in patches:
    if nm == "motive_inlet":
        c = 1
    elif nm == "suction_inlet":
        c = 2
    elif nm == "outlet":
        c = 3
    elif ty == "wall":
        c = 4
    else:
        c = 5
    bcode[st:st + nfa] = c

g_rho = np.zeros(nf)
g_u = np.zeros(nf)
g_p = np.zeros(nf)
g_a = np.zeros(nf)
g_E = np.zeros(nf)
mff = np.where((bcode == 1) | (bcode == 2) | (bcode == 3))[0].astype(np.int32)
dtbuf = np.empty(128)
print("mff: %d 个进/出口面用于质量流统计" % mff.size, flush=True)

# ---- 单元→面 表（CSR），面号升序；符号 +1 表示本单元是 owner，-1 是 neighbour
cell_of = np.concatenate([own.astype(np.int32), nei.astype(np.int32)])
face_of = np.concatenate([np.arange(nf, dtype=np.int32),
                          np.arange(NI, dtype=np.int32)])
_ord = np.lexsort((face_of, cell_of))
cf_idx = np.ascontiguousarray(face_of[_ord])
cf_cell = cell_of[_ord]
_nc = np.bincount(cell_of, minlength=ncell).astype(np.int64)
cf_ptr = np.zeros(ncell + 1, dtype=np.int64)
np.cumsum(_nc, out=cf_ptr[1:])
_csgn = np.where(own[cf_idx] == cf_cell, 1.0, -1.0)
cf_sgn = np.ascontiguousarray(_csgn)
del _ord, cf_cell, _nc, _csgn, cell_of, face_of
print("CSR: %d entries (nf+NI=%d), max faces/cell %d, threads %d"
      % (cf_idx.size, nf + NI, int(np.diff(cf_ptr).max()), get_num_threads()),
      flush=True)

OUTP = np.empty(ncell)
OUTA = np.empty(ncell)
OUTT = np.empty(ncell)
OUTE = np.empty(ncell)
OUTX = np.empty(ncell)
OUTV = np.empty((ncell, 3))
OUTRM = np.zeros((ncell, 3))

# 格心 5 通道数组：PAD=1 时按 64 B 行跨距，否则保持 5 通道
Uc = _cell(ncell)
RX = _cell(ncell)
RR = _cell(ncell)
MN = _cell(ncell)
MX = _cell(ncell)
RX[:] = 0.0
RR[:] = 0.0
psiv = _cell(ncell)
Gxv = _cell(ncell)
Grv = _cell(ncell)
Gxv[:] = 0.0
Grv[:] = 0.0
psiv[:] = 1.0
RMASS = np.empty(ncell)
RMOM = np.empty((ncell, 3))
REN = np.empty(ncell)
LAM = np.empty(ncell)
FM = np.empty((nf, 5))
LAMF = np.empty((nf, 2))
print("PAD=%d renum=%d  Uc %s C_CONTIG=%s  FM %s"
      % (1 if PAD else 0, 1 if perm is not None else 0,
         Uc.shape, Uc.flags.c_contiguous, FM.shape), flush=True)

TABV4 = TAB.V4.reshape(-1)
TN1, TN2 = TAB.n1, TAB.n2
TX1LO, TX1HI = TAB.x1[0], TAB.x1[-1]
TLGMIN = np.log(TX1LO)
TLGS = TAB.x1max - TAB.x1min
TE2LO, TE2HI = TAB.x2min, TAB.x2max
TE2S = TE2HI - TE2LO
USE_HLLE = 1 if os.environ.get("HEM_FLUX", "hllc") == "hlle" else 0
USE_IDEAL = 1 if os.environ.get("HEM_IDEAL") == "1" else 0
PMIN = float(os.environ.get("HEM_PMIN", "4000"))
RHOMIN = float(os.environ.get("HEM_RHOMIN", "0.04"))
KERN = hemfast_par.advance_par

# ================= GPU 分支（HEM_GPU=1） =================
GPU = os.environ.get("HEM_GPU", "0") == "1"
_Z2 = np.zeros(2)
if GPU:
    import hemfast_gpu as _G
    from numba import cuda as _cu

    _gb1 = ((ncell + _G.BLK - 1) // _G.BLK, _G.BLK)
    _gb2 = ((nf + _G.BLK - 1) // _G.BLK, _G.BLK)
    _GD = {}
    for _nm in ("rho", "mom", "E", "own", "nei", "fA", "aa", "bb",
                "dLx", "dLr", "dRx", "dRr", "Wx", "Wr", "mxx", "mrr", "mxr",
                "det", "V", "bcode", "g_rho", "g_u", "g_p", "g_a", "g_E",
                "cfl_w", "cf_ptr", "cf_idx", "cf_sgn", "Uc", "RX", "RR",
                "MN", "MX", "psiv", "Gxv", "Grv", "RMASS", "RMOM", "REN",
                "LAM", "FM", "LAMF", "OUTP", "OUTA", "OUTT", "OUTE",
                "OUTX", "OUTV", "OUTRM", "n_hat"):
        _GD[_nm] = _cu.to_device(np.ascontiguousarray(globals()[_nm]))
    _GD["V4"] = _cu.to_device(np.ascontiguousarray(TABV4))
    _GD["bmin"] = _cu.to_device(np.zeros(_gb1[0]))
    _GD["finout"] = _cu.to_device(_Z2)
    print("GPU 分支启用：%d 个数组常驻显存  blocks=(%d,%d)"
          % (len(_GD), _gb1[0], _gb2[0]), flush=True)
# ========================================================


def _uo(a):
    """把新编号顺序的数组还原成原编号顺序（输出/快照用）。"""
    if perm is None:
        return a
    o = np.empty_like(a)
    o[perm] = a
    return o


while t < TEND and nstep < MAXSTEP:
    # ---- 阀门/背压软启动（标量，和 v3 完全一致）
    ramp = min(1.0, t / RAMP_T) if RAMP_T > 0 else 1.0
    pM_now = pS + (pM - pS) * ramp
    pO_now = pO if RAMP_T <= 0 else pS + (pO - pS) * ramp
    if RAMP_O > 0:
        pO_now = pS + (pO - pS) * min(1.0, t / RAMP_O)
        pM_now = pM
    GM = prims["motive"]
    if pM_now < pM - 1000.0:
        if nstep % 50 == 0 or nstep == 0:
            rb_, eb_, ab_, Tb_, xb_ = state_sat(pM_now)
            rr_, ee_, ppt_, TT_, aa_, xx_ = state_tab(pM_now, rb_, eb_)
            GM = dict(p=ppt_, T=TT_, u=uM, rho=rr_, e=ee_, a=aa_, x=xx_)
        else:
            GM = GM_hold
        GM_hold = GM

    # ---- 进口幽灵值（每个进口面一份，只有 ~76 个面）
    for _nm, _gm in (("motive_inlet", GM), ("suction_inlet", prims["suction"])):
        _ix = fp.get(_nm)
        if _ix is None or _ix.size == 0:
            continue
        g_rho[_ix] = _gm["rho"]
        g_u[_ix] = _gm["u"]
        g_p[_ix] = _gm["p"]
        g_a[_ix] = _gm["a"]
        g_E[_ix] = _gm["rho"] * (_gm["e"] + 0.5 * _gm["u"] ** 2)

    order = 2 if (RECON >= 2 and nstep >= WARM) else 1
    if order == 1:
        psiv[:] = 0.0

    if FT and nstep == 0:
        for _a in (Uc, RX, RR, MN, MX, psiv, Gxv, Grv, FM, LAMF):
            _fs_touch(_a)
        print("first-touch: 已按线程段并行触碰 %d 个数组" % 10, flush=True)

    if GPU:
        if nstep == 0 or RAMP_T > 0 or RAMP_O > 0:
            for _nm in ("g_rho", "g_u", "g_p", "g_a", "g_E"):
                _GD[_nm].copy_to_device(globals()[_nm])
        _G.k_p1[_gb1](ncell, _GD["rho"], _GD["mom"], _GD["E"], _GD["V4"],
                      TN1, TN2, TX1LO, TX1HI, TLGMIN, TLGS, TE2LO, TE2HI, TE2S,
                      USE_IDEAL == 1, order, 0,
                      _GD["Uc"], _GD["RX"], _GD["RR"], _GD["OUTP"], _GD["OUTA"],
                      _GD["OUTT"], _GD["OUTE"], _GD["OUTX"], _GD["OUTV"])
        if order == 2:
            _G.k_p2345[_gb1](ncell, NI, _GD["Uc"], _GD["cf_ptr"], _GD["cf_idx"],
                             _GD["aa"], _GD["bb"], _GD["Wx"], _GD["Wr"],
                             _GD["MN"], _GD["MX"], _GD["psiv"], _GD["det"],
                             _GD["mxx"], _GD["mrr"], _GD["mxr"],
                             _GD["Gxv"], _GD["Grv"], _GD["RX"], _GD["RR"],
                             _GD["dLx"], _GD["dLr"], _GD["dRx"], _GD["dRr"])
        _GD["finout"].copy_to_device(_Z2)
        _G.k_p6[_gb2](nf, NI, _GD["n_hat"], _GD["aa"], _GD["bb"], _GD["Uc"],
                      _GD["psiv"], _GD["Gxv"], _GD["Grv"], _GD["dLx"],
                      _GD["dLr"], _GD["dRx"], _GD["dRr"], _GD["rho"],
                      _GD["mom"], _GD["E"], _GD["OUTP"], _GD["OUTA"],
                      _GD["own"], _GD["bcode"], _GD["g_rho"], _GD["g_u"],
                      _GD["g_p"], _GD["g_a"], _GD["g_E"], _GD["V4"],
                      TN1, TN2, TX1LO, TX1HI, TLGMIN, TLGS, TE2LO, TE2HI, TE2S,
                      USE_IDEAL == 1, PMIN, pO_now, USE_HLLE == 1,
                      1 if MF_INLET else 0, _GD["FM"], _GD["LAMF"],
                      _GD["fA"], _GD["cfl_w"], _GD["finout"])
        _G.k_p7[_gb1](ncell, _GD["cf_ptr"], _GD["cf_idx"], _GD["cf_sgn"],
                      _GD["FM"], _GD["LAMF"], _GD["fA"], _GD["own"], _GD["V"],
                      _GD["RMASS"], _GD["RMOM"], _GD["REN"], _GD["LAM"],
                      _GD["bmin"])
        _cu.synchronize()
        _dtmin = float(_GD["bmin"].copy_to_host().min())
        _fo = _GD["finout"].copy_to_host()
        fin = float(_fo[0])
        fout = float(_fo[1])
        co = CO
        if order == 1:
            co = min(CO, 0.10)
        if nstep == 0:
            co = min(CO, 0.02)
        dt = co * _dtmin
        if TSNAP > 0:
            q = TSNAP / 4.0
            if q < dt:
                dt = q
        rem = TEND - t
        if rem < dt:
            dt = rem
        if dt < 1e-12:
            dt = 1e-12
        _G.k_p8[_gb1](ncell, _GD["V"], _GD["rho"], _GD["mom"], _GD["E"],
                      _GD["RMASS"], _GD["RMOM"], _GD["REN"], dt, RHOMIN, 0,
                      _GD["V4"], TN1, TN2, TX1LO, TX1HI, TLGMIN, TLGS,
                      TE2LO, TE2HI, TE2S, USE_IDEAL == 1,
                      _GD["OUTP"], _GD["OUTA"], _GD["OUTT"], _GD["OUTE"],
                      _GD["OUTX"], _GD["OUTV"], _GD["OUTRM"])
        _cu.synchronize()
        _GD["rho"].copy_to_host(rho)
        _GD["mom"].copy_to_host(mom)
        _GD["E"].copy_to_host(E)
    else:
        dt, fin, fout = KERN(
            ncell, nf, NI, nstep,
            rho, mom, E, own, nei, fA, n_hat,
            aa, bb, dLx, dLr, dRx, dRr, Wx, Wr, mxx, mrr, mxr, det, V,
            bcode, g_rho, g_u, g_p, g_a, g_E, cfl_w,
            TABV4, TN1, TN2, TX1LO, TX1HI, TLGMIN, TLGS, TE2LO, TE2HI, TE2S,
            order, CO, TSNAP, TEND, t, pO_now, PMIN, RHOMIN,
            USE_HLLE, USE_IDEAL, 0, 1 if MF_INLET else 0, Gxv, Grv, psiv,
            cf_ptr, cf_idx, cf_sgn,
            Uc, RX, RR, MN, MX, RMASS, RMOM, REN, LAM, FM, LAMF,
        
OUTP, OUTT, OUTA, OUTE, OUTV, OUTX, OUTRM, dtbuf, mff)

    if nstep == 0 and os.environ.get("HEM_DUMPP6"):
        _dp = os.environ["HEM_DUMPP6"]
        _dd = {}
        for _k, _v in list(globals().items()):
            if isinstance(_v, np.ndarray):
                if _v.size and _v.nbytes < 6.0e7:
                    _dd[_k] = _v
            elif isinstance(_v, (int, float)):
                _dd[_k] = _v
        np.savez(_dp, **_dd)
        print("P6DUMP -> %s  %d 个条目  %.1f MB"
              % (_dp, len(_dd), sum(getattr(v, "nbytes", 8) for v in _dd.values()) / 1e6), flush=True)
    if os.environ.get("HEM_DBGDT") == "2" and nstep == 1:
        np.savez("/tmp/dbgdt_%d.npz" % (1 if perm is not None else 0),
                 V=_uo(V), LAM=_uo(LAM), C=_uo(pref))
        print("DTDUMP saved", flush=True)
    if os.environ.get("HEM_DBGDT") == "1" and nstep == 1:
        _i = int(np.argmin(V / np.maximum(LAM, 1e-30)))
        print("DTDBG idx=%d x=%.6f r=%.6f V=%.4e LAM=%.4e V/lam=%.4e"
              % (_i, pref[_i, 0], np.hypot(pref[_i, 1], pref[_i, 2]),
                 V[_i], LAM[_i], V[_i] / max(LAM[_i], 1e-30)), flush=True)
    t += dt
    nstep += 1

    if nstep % 20 == 0 or nstep < 14:
        if not np.isfinite(OUTP).all() or not np.isfinite(rho).all():
            print("!! non-finite at step %d t=%.3e" % (nstep, t), flush=True)
            break
        vel_, e_, p_, T_, a_, x_ = prim_from(mom, rho, E)
        Mach = np.abs(np.sqrt((vel_ ** 2).sum(1)) / np.maximum(a_, 1.0)).max()
        nc = int(np.sum(p_ > 0.999e6))
        nh = int(np.sum(e_ >= 3.0499e6))
        nl = int(np.sum(e_ <= 1.001e5))
        ip = int(np.argmax(p_))
        line = ("t=%.3e dt=%.2e o%d pM %.0f rho %.2f..%.2f p %.0f..%.0f T %.1f..%.1f "
                "|u| %.0f Ma %.2f m%.2e/%.2e clip[%d,%d] (%.1f s)"
                % (t, dt, order, GM["p"], rho.min(), rho.max(), p_.min(), p_.max(),
                   T_.min(), T_.max(), np.sqrt((vel_ ** 2).sum(1)).max(),
                   Mach, fin, fout, nh, nl, _time.time() - t0))
        line += " pmax@x%.4f r%.5f(%.2f,%.2e) cap=%d" % (
            pref[ip, 0], np.hypot(pref[ip, 1], pref[ip, 2]), rho[ip], e_[ip], nc)
        print(line, flush=True)

    if t >= (snap_i + 1) * TSNAP - 1e-15:
        snap_i += 1
        vel_, e_, p_, T_, a_, x_ = prim_from(mom, rho, E)
        cen = pref
        rr = np.hypot(cen[:, 1], cen[:, 2])
        fn = "%s_%s_%g.npz" % (TAG, os.path.basename(os.path.dirname(os.path.abspath(CASE))), t)
        out = dict(C=_uo(cen), r=_uo(rr), rho=_uo(rho), e=_uo(e_), p=_uo(p_), T=_uo(T_),
                   a=_uo(a_), xq=_uo(x_), U=_uo(vel_), V=_uo(V), t=t)
        np.savez_compressed(fn, **out)
        print("   ->", fn, "p %.0f..%.0f T %.1f..%.1f" % (p_.min(), p_.max(), T_.min(), T_.max()),
              flush=True)

print("done t=%.6e steps=%d wall=%.1f s threads=%d renum=%d"
      % (t, nstep, _time.time() - t0, get_num_threads(), 1 if perm is not None else 0))
