# -*- coding: utf-8 -*-
"""make_hem_table_v2.py —— 逐点解 (rho,e) -> (p,T,a,x)，不再用 griddata 外推

老表的问题（_audit_tab.py 实测）：先沿 (p,h) 采 6720 点再用 griddata 插到 (rho,e) 矩形网格，
① 13.3% 的格子落在采样凸包外，被 nearest 填成外推值（rho=0.04 处 31.5%、rho=0.02 处 62%）；
② 沿 e 方向 42.3% 的格子 p 非单调、沿 rho 方向 35.4% 非单调 —— 不是合法的状态方程。

新版对每个 (rho,e) 网格点直接解 p，使该点的比容/内能与状态自洽：
  两相  : v=(1-x)v_l+x v_g,  u=(1-x)u_l+x u_g   → 消去 x，得到关于 p 的方程，二分
  过热汽: v(p,T)=v 定 T，再比 u
  压缩液: 同上
p 网格固定（24 点，2 kPa..2 MPa），饱和态带缓存，加速用"理想气体初值 + 6 步比容修正"定 T。
"""
import sys
import numpy as np
from iapws import IAPWS97

NP, NE = 92, 130
RHO = np.logspace(np.log10(0.02), np.log10(300.0), NP)
E = np.linspace(0.15e6, 3.05e6, NE)
A_L, RHO_L = 1400.0, 950.0
PLO, PHI = 2.0e3, 2.0e6
PG = np.logspace(np.log10(PLO), np.log10(PHI), 24)
R_ST = 461.5

_sat = {}


def sat(p):
    r = _sat.get(p)
    if r is None:
        sl = IAPWS97(P=p / 1e6, x=0.0)
        sv = IAPWS97(P=p / 1e6, x=1.0)
        r = (sl.v, sv.v, sl.u * 1e3, sv.u * 1e3, sl.T)
        _sat[p] = r
    return r


def T_at_v(p, v, rho):
    T = min(max(p / (rho * R_ST), 273.5), 1073.0)
    for _ in range(6):
        try:
            vm = IAPWS97(P=p / 1e6, T=T).v
        except Exception:
            return T
        T = min(max(T * (v / vm), 273.5), 1073.0)
    return T


def resid(p, v, e, rho):
    vl, vg, ul, ug, Ts = sat(p)
    if vl < v < vg:
        x = (v - vl) / (vg - vl)
        return (ul + x * (ug - ul)) - e, 0, Ts, x
    T = T_at_v(p, v, rho)
    st = IAPWS97(P=p / 1e6, T=T)
    return st.u * 1e3 - e, (1 if v > vg else 2), T, (1.0 if v > vg else 0.0)


def solve(rho, e):
    v = 1.0 / rho
    prev = None
    for p in PG:
        try:
            rr = resid(p, v, e, rho)
        except Exception:
            prev = None
            continue
        if prev is not None and prev[0] * rr[0] < 0:
            a, ra, b = prev[1], prev, p
            for _ in range(20):
                m = np.sqrt(a * b)
                rm = resid(m, v, e, rho)
                if ra[0] * rm[0] <= 0:
                    b = m
                else:
                    a, ra = m, rm
            return a, ra[2], ra[1], ra[3]
        prev = (rr[0], p, rr)
    return None, None, None, None


def sound(rho, p, T, x):
    if 0.0 < x < 1.0:
        vl, vg, ul, ug, Ts = sat(p)
        rho_g = 1.0 / vg
        a_g = np.sqrt(max(1.33 * p / rho_g, 1.0))
        alpha = x * vg * rho            # 气相体积分数 = x v_g / v = x v_g rho
        inv = alpha / (rho_g * a_g ** 2) + (1.0 - alpha) / (RHO_L * A_L ** 2)
        return float(np.sqrt(max(1.0 / (rho * inv), 1.0)))
    st = IAPWS97(P=p / 1e6, T=T)
    g = st.cp / st.cv
    return float(np.sqrt(max(g * p / rho, 1.0)))


fn = sys.argv[1] if len(sys.argv) > 1 else "hemTable.dat"
rows = []
nbad = 0
for i, rho in enumerate(RHO):
    for j, e in enumerate(E):
        p, T, br, x = solve(rho, e)
        if p is None:
            nbad += 1
            p, T, x = PLO, sat(PLO)[4], 0.0
        try:
            a = sound(rho, p, T, x)
        except Exception:
            a = 1.0
        rows.append((p, T, a, x))
    if i % 8 == 0:
        print("  rho %3d/%d (%8.4f) bad=%d" % (i, NP, rho, nbad), flush=True)

arr = np.array(rows)
with open(fn, "w") as f:
    f.write("%d %d\n" % (NP, NE))
    f.write(" ".join("%.6e" % v for v in RHO) + "\n")
    f.write(" ".join("%.6e" % v for v in E) + "\n")
    for k in range(NP * NE):
        f.write("%.6e %.6e %.6e %.6e\n" % tuple(arr[k]))
print("-> %s  bad=%d" % (fn, nbad))
print("p %.0f..%.0f  T %.1f..%.1f  a %.0f..%.0f  x %.2f..%.2f"
      % (arr[:, 0].min(), arr[:, 0].max(), arr[:, 1].min(), arr[:, 1].max(),
         arr[:, 2].min(), arr[:, 2].max(), arr[:, 3].min(), arr[:, 3].max()))
