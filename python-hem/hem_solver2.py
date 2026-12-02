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
        out = []
        for A in self.v:
            out.append(((A[i1, j1] * (1 - f2) + A[i1, j1 + 1] * f2) * (1 - f1)
                        + (A[i1 + 1, j1] * (1 - f2) + A[i1 + 1, j1 + 1] * f2) * f1))
        p, T, a, xq = out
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
SUCT_PV = int(os.environ.get("HEM_SUCTPV", "1"))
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


while t < TEND and nstep < MAXSTEP:
    vel, e, p, T, a, xq = prim_from(mom, rho, E)
    Uc = np.column_stack([rho, mom, E])          # (ncell,5)

    # ---- 阀门开启软启动：工作汽总压与背压一起从初场压力升到设计值
    ramp = min(1.0, t / RAMP_T) if RAMP_T > 0 else 1.0
    pM_now = pS + (pM - pS) * ramp
    pO_now = pO if RAMP_T <= 0 else pS + (pO - pS) * ramp
    # 单独升背压（HEM_RAMPO）：工作汽与初场已按设计态给足时，只让出口背压爬升，
    # 避免"下游静场 28.6 kPa 对出口 45.7 kPa"一开场就 17 kPa 倒灌。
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

    # ---- 二阶重构（限幅）
    order = 2 if (RECON >= 2 and nstep >= WARM) else 1
    if order == 2:
        dv = Uc[bb] - Uc[aa]                     # (NI,5)
        Rx = np.column_stack([np.bincount(aa, weights=Wx * dv[:, k], minlength=ncell)
                              + np.bincount(bb, weights=Wx * dv[:, k], minlength=ncell)
                              for k in range(5)])
        Rr = np.column_stack([np.bincount(aa, weights=Wr * dv[:, k], minlength=ncell)
                              + np.bincount(bb, weights=Wr * dv[:, k], minlength=ncell)
                              for k in range(5)])
        Gx = np.where(np.isnan(det)[:, None], 0.0,
                      (mrr[:, None] * Rx - mxr[:, None] * Rr) / det[:, None])
        Gr = np.where(np.isnan(det)[:, None], 0.0,
                      (-mxr[:, None] * Rx + mxx[:, None] * Rr) / det[:, None])
        Gx = np.where(np.isfinite(Gx), Gx, 0.0)
        Gr = np.where(np.isfinite(Gr), Gr, 0.0)

        mn = Uc.copy()
        mx_ = Uc.copy()
        np.minimum.at(mn, aa, Uc[bb])
        np.minimum.at(mn, bb, Uc[aa])
        np.maximum.at(mx_, aa, Uc[bb])
        np.maximum.at(mx_, bb, Uc[aa])

        psi = np.ones((ncell, 5))
        for side, cc, dxs, drs in (("L", aa, dLx, dLr), ("R", bb, dRx, dRr)):
            fv = Uc[cc] + Gx[cc] * dxs[:, None] + Gr[cc] * drs[:, None]
            dlt = fv - Uc[cc]
            hi = mx_[cc] - Uc[cc]
            lo = Uc[cc] - mn[cc]
            hi = np.where(hi > 1e-30, hi, np.inf)
            lo = np.where(lo > 1e-30, lo, np.inf)
            rr_ = np.where(dlt > 0, dlt / hi, np.where(dlt < 0, dlt / -lo, 1.0))
            np.minimum.at(psi, cc, np.clip(rr_, 0.0, 1.0))
        UL_i, UR_i = face_states(Uc, psi)
    else:
        UL_i, UR_i = Uc[aa], Uc[bb]

    rL, velL, pL, aL, EL_ = to_prim(UL_i)
    rR, velR, pR, aR, ER_ = to_prim(UR_i)

    # 边界（ghost 一律取单元值/给定总压，不做重构）
    rhoR = np.empty(nf)
    velRf = np.empty((nf, 3))
    pRf = np.empty(nf)
    aRf = np.empty(nf)
    ERf = np.empty(nf)
    rhoL = np.empty(nf)
    velLf = np.empty((nf, 3))
    pLf = np.empty(nf)
    aLf = np.empty(nf)
    ELf = np.empty(nf)
    rhoL[:NI], velLf[:NI], pLf[:NI], aLf[:NI], ELf[:NI] = rL, velL, pL, aL, EL_
    rhoR[:NI], velRf[:NI], pRf[:NI], aRf[:NI], ERf[:NI] = rR, velR, pR, aR, ER_

    ci = own[NI:nf]
    for nm, idx in fp.items():
        if idx.size == 0:
            continue
        k = idx - NI
        if k.min() < 0 or k.max() >= nf - NI:
            continue
        ci = own[idx]
        val, vvl, ppl, aal, een = vel[ci], e[ci], p[ci], a[ci], E[ci]
        rhoL[idx] = rho[ci]
        velLf[idx] = val
        pLf[idx] = ppl
        aLf[idx] = aal
        ELf[idx] = een
        if nm in ("motive_inlet", "suction_inlet"):
            key = "motive" if nm.startswith("motive") else "suction"
            gm = GM if key == "motive" else prims["suction"]
            if key == "suction" and SUCT_PV:
                # ---- 物理滞止压力入口（等价 OpenFOAM totalPressure+pressureInletVelocity）
                # 旧写法把幽灵格设成 p=28.6kPa、u=0 的"呆滞气体"，黎曼解只能给出
                # u≈(p0-p_i)/(rho a)≈105 m/s 的声学上限，抽汽被严重欠供（实测 81 kg/h）。
                # 正确做法：给定滞止态 (p0,T0)，静压取腔内值 p_i，速度由等熵加速算出。
                p0 = gm["p"]
                T0 = TS
                h0 = gm["e"] + gm["p"] / gm["rho"]        # 滞止焓 [J/kg]
                kk, Rg, cp = 1.327, 461.0, 2000.0
                pst = p0 * (2.0 / (kk + 1.0)) ** (kk / (kk - 1.0))   # 壅塞静压
                pb = np.maximum(ppl, pst)
                Tb = T0 * (pb / p0) ** ((kk - 1.0) / kk)
                rb = gm["rho"] * (pb / p0) ** (1.0 / kk)
                hb = h0 - cp * (T0 - Tb)
                ub = np.sqrt(np.maximum(2.0 * (h0 - hb), 0.0))
                rhoR[idx] = rb
                velRf[idx] = 0.0
                velRf[idx, 0] = ub
                pRf[idx] = pb
                aRf[idx] = np.sqrt(kk * Rg * Tb)
                ERf[idx] = rb * (hb - pb / rb + 0.5 * ub ** 2)
                continue
            rhoR[idx] = gm["rho"]
            velRf[idx] = 0.0
            velRf[idx, 0] = gm["u"]
            if MF_INLET:
                # 质量流量型进口：压力零梯度、声速用腔内值，只强加 rho·u。
                # 这样第一层格子不再承受 606kPa↔28.6kPa 的 21:1 压差（那等于压一个激波管），
                # 流量仍由 rho_g·u_g·A 精确给定，压力场自己演进。
                pRf[idx] = ppl
                aRf[idx] = aal
            else:
                pRf[idx] = gm["p"]
                aRf[idx] = gm["a"]
            ERf[idx] = gm["rho"] * (gm["e"] + 0.5 * gm["u"] ** 2)
        elif nm == "outlet":
            rhoR[idx] = rho[ci]
            velRf[idx] = val
            ERf[idx] = een
            pRf[idx] = pO_now
            aRf[idx] = aal
        else:
            nv = fS[idx] / fA[idx][:, None]
            un = np.einsum("ij,ij->i", val, nv)
            rhoR[idx] = rho[ci]
            velRf[idx] = val - 2.0 * un[:, None] * nv
            pRf[idx] = ppl
            aRf[idx] = aal
            ERf[idx] = een

    # ---- 真空修正（Vacuum fix）：尖锐凸唇口上的强膨胀会在离散里造出 p≈2 kPa 的假真空态，
    # HLLC 在那种态上会推出 ux=-2700 m/s 的反向超声速。给黎曼问题的左右态加一道压力地板，
    # 同时把波速估计放大一点（增耗散），阻止"膨胀到负压"的链式反应。
    PMIN = float(os.environ.get("HEM_PMIN", "4000"))
    pLf = np.maximum(pLf, PMIN)
    pRf = np.maximum(pRf, PMIN)
    aLf = aLf * 1.05
    aRf = aRf * 1.05

    # ---- HLLC
    n_hat = fS / fA[:, None]
    unL = np.einsum("ij,ij->i", velLf, n_hat)
    unR = np.einsum("ij,ij->i", velRf, n_hat)
    SL = np.minimum(unL - aLf, unR - aRf)
    SR = np.maximum(unL + aLf, unR + aRf)

    FL = np.empty((nf, 5))
    FR = np.empty((nf, 5))
    FL[:, 0] = rhoL * unL
    FL[:, 1:4] = rhoL[:, None] * unL[:, None] * velLf + pLf[:, None] * n_hat
    FL[:, 4] = (ELf + pLf) * unL
    FR[:, 0] = rhoR * unR
    FR[:, 1:4] = rhoR[:, None] * unR[:, None] * velRf + pRf[:, None] * n_hat
    FR[:, 4] = (ERf + pRf) * unR

    UL = np.empty((nf, 5))
    UL[:, 0] = rhoL
    UL[:, 1:4] = rhoL[:, None] * velLf
    UL[:, 4] = ELf
    UR = np.empty((nf, 5))
    UR[:, 0] = rhoR
    UR[:, 1:4] = rhoR[:, None] * velRf
    UR[:, 4] = ERf

    star = (SL < 0) & (SR > 0)
    SM = np.zeros(nf)
    den = rhoL * (SL - unL) - rhoR * (SR - unR)
    ok = np.abs(den) > 1e-12
    SM[ok] = ((pRf[ok] - pLf[ok] + rhoL[ok] * unL[ok] * (SL[ok] - unL[ok])
               - rhoR[ok] * unR[ok] * (SR[ok] - unR[ok])) / den[ok])
    SM = np.clip(SM, SL, SR)

    F = np.where(SL >= 0, FL.T, np.where(SR <= 0, FR.T, 0.0)).T
    if star.any():
        s = star
        for FK, UK, rK, unK, pK, SK in ((FL, UL, rhoL, unL, pLf, SL),
                                        (FR, UR, rhoR, unR, pRf, SR)):
            dSK = SK[s] - unK[s]
            dSM = np.where(np.abs(SK[s] - SM[s]) > 1e-9, SK[s] - SM[s], 1e-9)
            dSK = np.where(np.abs(dSK) > 1e-9, dSK, 1e-9)
            fac = rK[s] * dSK / dSM
            Us = np.empty((s.sum(), 5))
            Us[:, 0] = fac
            Vs = np.where(np.abs(rK[s])[:, None] > 1e-30, UK[s][:, 1:4] / rK[s][:, None], 0.0)
            Us[:, 1:4] = fac[:, None] * (Vs + (SM[s] - unK[s])[:, None] * n_hat[s])
            Us[:, 4] = fac * (UK[s][:, 4] / rK[s]
                              + (SM[s] - unK[s]) * (SM[s] + pK[s] / (rK[s] * dSK)))
            F[s] = FK[s] + SK[s][:, None] * (Us - UK[s])

    # ---- 通量格式开关：HLLC 在强膨胀（尖唇口外侧、p→2 kPa 的假真空）会推出反向超声速，
    # HLLE 单调保正、耗散大，能扛住未被解析的剪切层。HEM_FLUX=hlle 切换。
    if os.environ.get("HEM_FLUX", "hllc") == "hlle":
        F = (SR[:, None] * FL - SL[:, None] * FR
             + (SL * SR)[:, None] * (UR - UL)) / np.maximum(SR - SL, 1e-30)[:, None]

    # ---- 壁面通量必须显式给定，不能交给 HLLC
    # 壁面的幽灵是"反射"：unL=un、unR=-un。HLLC 在这种输入下算出的 SM 并不为零
    # （SM = un^2/(3un+2a)，见推导），于是当单元法向速度 un≠0 时，每一面墙都在
    # 漏质量与能量：S_L(fac-ρ_L) 与能量项都不抵消。漏进来的质量正好积在最小单元上
    # （喉部壁面、轴针 RMIN 一带），静场里 |u| 从 3 线性爬到 1200 m/s 再爆炸就是它。
    # 无粘壁面正确通量只有压力项：F = (0, p·n̂, 0)。
    for nm, ty, st, nf_p in patches:
        if ty == "wall":
            ii = np.arange(st, st + nf_p)
            F[ii, 0] = 0.0
            F[ii, 1:4] = pLf[ii][:, None] * n_hat[ii]
            F[ii, 4] = 0.0

    mA = F[:, 0] * fA
    rmass = np.bincount(own, weights=mA, minlength=ncell)
    rmom = np.column_stack([np.bincount(own, weights=F[:, k + 1] * fA, minlength=ncell)
                            for k in range(3)])
    ren = np.bincount(own, weights=F[:, 4] * fA, minlength=ncell)
    rmass -= np.bincount(nei, weights=mA[:NI], minlength=ncell)
    # 注意：不能用 rmom[nei,k] -= ... 。nei 里同一单元会重复出现多次，numpy 的
    # 缓冲式花式赋值只保留最后一次写入，其余减法全丢 —— 每个单元都在丢邻面通量，
    # 动量残差里凭空留下单个面的压力力（p·A ≈ 1e-2 N），于是从第 1 步起全流场
    # 以 1.8e9 m/s² 的假加速度爬升，最后在最小单元炸。必须用 bincount 累加。
    rmom[:, 0] -= np.bincount(nei, weights=(F[:, 1] * fA)[:NI], minlength=ncell)
    rmom[:, 1] -= np.bincount(nei, weights=(F[:, 2] * fA)[:NI], minlength=ncell)
    rmom[:, 2] -= np.bincount(nei, weights=(F[:, 3] * fA)[:NI], minlength=ncell)
    ren -= np.bincount(nei, weights=(F[:, 4] * fA)[:NI], minlength=ncell)

    # ---- dt（CFL 掩码）
    lam = np.bincount(own, weights=(np.abs(unL) + aLf) * fA * cfl_w, minlength=ncell)
    lam += np.bincount(nei, weights=(np.abs(unR[:NI]) + aRf[:NI]) * fA[:NI] * cfl_w[:NI],
                       minlength=ncell)
    co = CO
    if order == 1:
        co = min(CO, 0.10)
    if nstep == 0:
        co = min(CO, 0.02)
    dt = co * np.min(V / np.maximum(lam, 1e-30))
    dt = min(dt, TSNAP / 4.0 if TSNAP > 0 else dt, TEND - t)
    dt = max(dt, 1e-12)

    if nstep == 0:
        ic = int(np.argmax(V / np.maximum(lam, 1e-30)))
        print("PRE dt=%.3e Vmin=%.3e lam_max=%.3e  cell %d V=%.3e (x %.4f r %.5f)"
              % (dt, V.min(), lam.max(), ic, V[ic], pref[ic][0],
                 np.hypot(pref[ic][1], pref[ic][2])), flush=True)

    rho = rho - dt * rmass / V
    # 密度/内能下限抬到表内：表 rho 下界 0.02，一旦压到 0.02 以下，p(rho,e) 的插值就失效，
    # 会产生 "ux=-1765 m/s + p=2.5 kPa" 这种近真空假单元（唇口处反复出现）。
    # 0.04 kg/m³ 在 294 K 对应 ~6 kPa，等于给膨胀加一道地板，而不是让表外插值去瞎猜。
    RHOMIN = float(os.environ.get("HEM_RHOMIN", "0.04"))
    rho = np.clip(rho, RHOMIN, 300.0)   # 上界与 hemTable 的 rho 上限 300 对齐
    mom = mom - dt * rmom / V[:, None]
    E = E - dt * ren / V
    veln = mom / rho[:, None]
    en = np.clip(E / rho - 0.5 * np.sum(veln ** 2, axis=1), 1.6e5, 3.05e6)
    E = rho * (en + 0.5 * np.sum(veln ** 2, axis=1))
    t += dt
    nstep += 1

    if not np.isfinite(rho).all() or not np.isfinite(p).all():
        print("!! non-finite at step %d t=%.3e" % (nstep, t), flush=True)
        if lastgood is not None:
            rg, mg, Eg, tg = lastgood
            cen = pref
            rr = np.hypot(cen[:, 1], cen[:, 2])
            vg, eg, pg, Tg, ag, xg = prim_from(mg, rg, Eg)
            fn = "FAIL_%s_%g.npz" % (TAG, tg)
            np.savez_compressed(fn, C=cen, r=rr, rho=rg, p=pg, T=Tg, e=eg, U=vg, V=V, t=tg)
            print("   dumped %s (last good t=%.3e)" % (fn, tg), flush=True)
        break

    if nstep % 20 == 0 or nstep < 14:
        vel_, e_, p_, T_, a_, x_ = prim_from(mom, rho, E)
        lastgood = (rho.copy(), mom.copy(), E.copy(), t)
        # ---- 逐面收支：第一次出现强残差单元时，把它的每一面都打出来
        if not _DBG_ONCE[0]:
            dv = np.linalg.norm(rmom, axis=1) / V
            ip = int(np.argmax(dv))
            if dv[ip] > 3.0e5:
                _DBG_ONCE[0] = True
                rr_c = np.hypot(pref[ip, 1], pref[ip, 2])
                print("\n==== 逐面收支 cell %d  (x=%.4f r=%.5f)  step %d t=%.3e"
                      % (ip, pref[ip, 0], rr_c, nstep, t), flush=True)
                print("     V=%.4e rho=%.4f p=%.0f e=%.4e |u|=%.4e"
                      % (V[ip], rho[ip], p_[ip], e_[ip],
                         np.sqrt((vel_[ip] ** 2).sum())), flush=True)
                iu = int(np.argmax(np.sqrt((vel_ ** 2).sum(axis=1))))
                print("     |u|最大单元 %d (x=%.4f r=%.5f) |u|=%.4e"
                      % (iu, pref[iu, 0], np.hypot(pref[iu, 1], pref[iu, 2]),
                         np.sqrt((vel_[iu] ** 2).sum())), flush=True)
                print("     残差 dE=%.4e  dMass=%.4e  dMomX=%.4e  |dMom|/V=%.3e"
                      % (ren[ip], rmass[ip], rmom[ip, 0], dv[ip]), flush=True)
                fi = np.where(own == ip)[0]
                fe = np.where(nei == ip)[0]
                tot = np.zeros(5)
                for arr, sgn in ((fi, 1.0), (fe, -1.0)):
                    for f in arr:
                        tot += sgn * F[f] * fA[f]
                print("     面数 own=%d nei=%d ；逐面求和=(%+.3e %+.3e %+.3e %+.3e %+.3e)"
                      % (fi.size, fe.size, tot[0], tot[1], tot[2], tot[3], tot[4]), flush=True)
                print("     残差数组    =(%+.3e %+.3e %+.3e %+.3e %+.3e)"
                      % (rmass[ip], rmom[ip, 0], rmom[ip, 1], rmom[ip, 2], ren[ip]), flush=True)
                for arr, sgn in ((fi, 1.0), (fe, -1.0)):
                    for f in arr:
                        print("   f%-6d %-12s A=%.3e n=(%+.3f,%+.3f,%+.3f) pL=%9.0f pR=%9.0f"
                              " unL=%+.3e unR=%+.3e | dM=%+.3e dMomX=%+.3e dE=%+.3e"
                              % (f, PNAME[f], fA[f], n_hat[f, 0], n_hat[f, 1], n_hat[f, 2],
                                 pLf[f], pRf[f],
                                 np.dot(velLf[f], n_hat[f]), np.dot(velRf[f], n_hat[f]),
                                 sgn * F[f, 0] * fA[f], sgn * F[f, 1] * fA[f],
                                 sgn * F[f, 4] * fA[f]), flush=True)
                print("==== 结束收支 ====\n", flush=True)
        # 质量通量收支（供溯源）
        fin = sum(np.sum(F[fp[nm], 0] * fA[fp[nm]])
                  for nm in ("motive_inlet", "suction_inlet") if nm in fp)
        fout = np.sum(F[fp["outlet"], 0] * fA[fp["outlet"]])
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
        out = dict(C=cen, r=rr, rho=rho, e=e_, p=p_, T=T_, a=a_, xq=x_, U=vel_, V=V, t=t)
        np.savez_compressed(fn, **out)
        print("   ->", fn, "p %.0f..%.0f T %.1f..%.1f" % (p_.min(), p_.max(), T_.min(), T_.max()),
              flush=True)

print("done t=%.6e steps=%d wall=%.1f s" % (t, nstep, _time.time() - t0))
