"""按 1D 面积比解生成 HEM 初场（供 hem_solver2.py 用 HEM_INIT=init1d.npz 读入）

思路：
1. 从工作汽态 (606 kPa, 432.35 K) 取等熵线 s0；
2. 沿 s0 从 606 kPa 降到 5 kPa 逐点求平衡态，得 rho, h, x, T；由能量式 u=sqrt(2(h0-h)) 得速度；
3. 质量通量 G(p)=rho*u 在喉部取极值 => 喉部状态与临界通量 G*；
4. 用实际网格的壁面半径 R(x) 反查每个轴向站应处的 p（亚声速支/超声速支），
   再给每个格子填 (rho, e, u_x)；喷管外（r>R 或 x>出口）留给调用方按吸气态填。
输出: init1d.npz（含 rho, e, ux, p, T, x 以及诊断用的 station 表）
"""
import sys
import numpy as np
import iapws

P0, T0 = 606.0e3, 432.35
P_S, T_S = 28.599e3, 341.15
RMIN_FALLBACK = 0.002

f = sys.argv[1]
D = np.load(f)
C, r, V = D["C"], D["r"], D["V"]
x_all = C[:, 0]

st0 = iapws.IAPWS97(P=P0 / 1e6, x=1.0)   # 用饱和汽：T0=432.35 K 比 Tsat(606kPa)=432.37 K 低 0.02 K，给 T 会落到液态
s0, h0 = st0.s, st0.h * 1e3
print("工作汽 s0=%.4f kJ/kgK  h0=%.1f kJ/kg" % (s0, h0 / 1e3))

ps = np.logspace(np.log10(P0), np.log10(5e3), 400)
rows = []
for p in ps:
    try:
        q = iapws.IAPWS97(P=p / 1e6, s=s0)
    except Exception:
        continue
    rho, h = q.rho, q.h * 1e3
    xq = q.x if q.x is not None else 1.0
    u = np.sqrt(max(0.0, 2.0 * (h0 - h)))
    rows.append((p, rho, h, u, rho * u, xq, q.T))
rows = np.array(rows)
p_, rho_, h_, u_, G_, xq_, T_ = rows.T
it = int(np.argmax(G_))
p_t, G_t = p_[it], G_[it]
print("喉部（等熵解）p_t=%.2f kPa  G*=%.1f kg/m2s  u=%.1f  rho=%.4f  x=%.4f  T=%.1f K"
      % (p_t / 1e3, G_t, u_[it], rho_[it], xq_[it], T_[it]))

# 全周质量流量 = G* × 喉部全周面积；喉部面积取网格里 A(x) 的最小值
th = np.round(x_all, 4)
ux_st = np.unique(th)
R_st = np.array([r[th == v].max() for v in ux_st])
A_st = 0.5 * (5.0 * np.pi / 180.0) * np.maximum(R_st ** 2 - RMIN_FALLBACK ** 2, 0.0)
A_full = 72.0 * A_st
i_min = int(np.argmin(A_full))
A_throat = A_full[i_min]
X_CUT = 0.0695   # 喷管段末端（网格在 x<0.070 是单块）；之下一律按吸气态填
print("网格喉部: x=%.4f  R=%.5f  A_full=%.4e m2" % (ux_st[i_min], R_st[i_min], A_throat))
MDOT_D = 0.0864      # 设计工作汽 310.978 kg/h
MDOT = min(MDOT_D, G_t * A_throat)   # 不得超过该喉口的壅塞通流能力
print("按该网格喉部面积，可通流 mdot=%.5f kg/s = %.1f kg/h" % (MDOT, MDOT * 3600))

# 对每个轴向站求 p：亚声速支（x<x_throat）用 p>p_t，超声速支用 p<p_t
sup = G_[G_ > 0]
def solve_p(target_G, branch):
    sel = p_ > p_t if branch == "sub" else p_ < p_t
    pp, GG = p_[sel], G_[sel]
    # G 单调，直接插值（按 G 排序）
    o = np.argsort(GG)
    return float(np.interp(target_G, GG[o], pp[o]))

st_rho, st_p, st_T, st_u = [], [], [], []
for k, xv in enumerate(ux_st):
    if xv > X_CUT:
        st_p.append(np.nan); st_rho.append(np.nan); st_T.append(np.nan); st_u.append(0.0)
        continue
    # 喷管内用“喷管自身”的面积（全周），与 x 对应
    Gt = MDOT / max(A_full[k], 1e-12)
    br = "sub" if xv < ux_st[i_min] else "sup"
    pv = solve_p(min(Gt, G_t * 0.999), br)
    q = iapws.IAPWS97(P=pv / 1e6, s=s0)
    st_p.append(pv); st_rho.append(q.rho); st_T.append(q.T)
    st_u.append(np.sqrt(max(0.0, 2.0 * (h0 - q.h * 1e3))))
    if k % 3 == 0:
        print("  x=%.4f  p=%7.2f kPa  rho=%7.4f  T=%6.1f  u=%6.1f  x=%s"
              % (xv, pv / 1e3, q.rho, q.T, st_u[-1], ("%.3f" % q.x if q.x else "1.000")))

st_p = np.array(st_p); st_rho = np.array(st_rho); st_T = np.array(st_T); st_u = np.array(st_u)

# 填到格子：喷管内 (r <= R) 用等熵射流态；下游必须与出口态**连续**，
# 否则出口平面上一格之内 949→86 m/s、37→45.7 kPa 的断层会自己造出强激波/假加速度。
#   核心区 (r<=RC)：p 37→45.672 kPa，u 948.7→86
#   环腔  (r> RC)：p 28.599→45.672 kPa，u 0→86   （与 suction 边界在 x=0.070 对齐）
# 密度按 h = h0 - u²/2 与当地 p 反查，保证与能量方程自洽。
X_E, X_M = 0.070, 0.270
P_E, U_E = 36.98e3, 948.7
P_S2, P_O2, U_O2 = 28599.0, 45672.0, 86.0
RC_NOZ = 0.0097086

rho_c = np.empty(x_all.size)
e_c = np.empty(x_all.size)
ux_c = np.empty(x_all.size)
for i in range(x_all.size):
    xv, rv = x_all[i], r[i]
    f = min(max((xv - X_E) / (X_M - X_E), 0.0), 1.0)
    if rv <= RC_NOZ:
        pv = P_E + (P_O2 - P_E) * f
        uv = U_E + (U_O2 - U_E) * f
    else:
        pv = P_S2 + (P_O2 - P_S2) * f
        uv = U_O2 * f
    if xv <= X_E and rv <= RC_NOZ:
        pv = P_E
        uv = U_E
    hv = h0 - 0.5 * uv * uv
    qd = iapws.IAPWS97(P=pv / 1e6, h=hv / 1e3)
    rho_c[i] = qd.rho
    e_c[i] = hv - pv / qd.rho
    ux_c[i] = uv
print("下游初场: x=0.070 核心 %.2f kPa/u=%.0f，环腔 %.2f kPa/u=0 → x=0.270 均为 %.2f kPa/u=%.0f"
      % (P_E / 1e3, U_E, P_S2 / 1e3, P_O2 / 1e3, U_O2))
for k, xv in enumerate(ux_st):
    if not np.isfinite(st_p[k]):
        continue
    sel = th == xv
    inside = sel & (r <= R_st[k] * 1.0001)
    rho_c[inside] = st_rho[k]
    pv = st_p[k]
    e_c[inside] = iapws.IAPWS97(P=pv / 1e6, s=s0).h * 1e3 - pv / st_rho[k]
    ux_c[inside] = st_u[k]

np.savez_compressed("init1d.npz", rho=rho_c, e=e_c, ux=ux_c, C=C, r=r,
                    st_x=ux_st, st_p=st_p, st_rho=st_rho, st_T=st_T, st_u=st_u,
                    p_t=p_t, G_t=G_t, mdot=MDOT)
print("wrote init1d.npz  cells=%d  mdot=%.5f kg/s" % (x_all.size, MDOT))
