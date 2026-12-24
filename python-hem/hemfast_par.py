"""HEM 求解器的 32 核并行内核（hem_solver5.py 专用）。

与 hemfast.py 的关系：
  - 公式、判据、边界处理全部逐字照抄 hemfast.advance，一个字符都不改。
  - 只改了「谁来累加、按什么次序累加」，具体是把三处 ufunc.at 式散列
    （Rx/Rr 梯度累加、mn/mx 极值、psi 限幅）改成「按单元遍历自己的面表」，
    面表按面号升序排列，于是每个单元的累加次序与串行版完全一致。
  - 面通量算完写入 FM 缓冲（每个面只写自己那一槽，无竞争），再由单元买回。
    代价是多一次 5 MB 量级的面缓冲往返，但避免了原子加、也保住了次序。

并行结构（每步 8 次 fork-join，barrier 由 numba prange 提供）：
  P1 原始量+表   ->  P2 梯度散列 -> P3 梯度解算 -> P4 极值
  P5 限幅因子    ->  P6 面通量   ->  P7 残差+CFL 累加 -> (串行 dt) -> P8 更新
"""
import numpy as np
from numba import njit, prange, get_thread_id
from hemfast import _thermo


@njit(cache=True, nogil=True, parallel=True)
def advance_par(ncell, nf, NI, nstep,
                rho, mom, E, own, nei, fA, nhat,
                aa, bb, dLx, dLr, dRx, dRr, Wx, Wr, mxx, mrr, mxr, det, V,
                bcode, g_rho, g_u, g_p, g_a, g_E, cfl_w,
                V4, n1, n2, x1lo, x1hi, lgmin, lgs, e2lo, e2hi, e2s,
                order, CO, TSNAP, TEND, t, pO_now, PMIN, RHOMIN, use_hlle, ideal,
                need_prim, mf_inlet, Gx, Gr, psi,
                cf_ptr, cf_idx, cf_sgn,
                Uc, RX, RR, MN, MX, RMASS, RMOM, REN, LAM, FM, LAMF,
                outP, outT, outA, outE, outVel, outXq, outRmom, dtbuf, mff):
    """推进一步（32 线程）。原地更新 rho/mom/E，返回 (dt, fin, fout)。"""

    # ---------------- P1) 原始量 + 表（原 prim_from），并按需清零梯度缓冲 ----------------
    for c in prange(ncell):
        if c < dtbuf.size:
            dtbuf[c] = 1.0e30
        rc = rho[c]
        if rc < 1e-30:
            rc = 1e-30
        vx = mom[c, 0] / rc
        vy = mom[c, 1] / rc
        vz = mom[c, 2] / rc
        kin = 0.5 * (vx * vx + vy * vy + vz * vz)
        ec = E[c] / rc - kin
        if ec < 1.0e5:
            ec = 1.0e5
        elif ec > 3.05e6:
            ec = 3.05e6
        p, T, a, xq = _thermo(rho[c], ec, V4, n1, n2, x1lo, x1hi,
                              lgmin, lgs, e2lo, e2hi, e2s, ideal)
        Uc[c, 0] = rho[c]
        Uc[c, 1] = mom[c, 0]
        Uc[c, 2] = mom[c, 1]
        Uc[c, 3] = mom[c, 2]
        Uc[c, 4] = E[c]
        outP[c] = p
        outA[c] = a
        if order == 2:
            for k in range(5):
                RX[c, k] = 0.0
                RR[c, k] = 0.0
        if need_prim:
            outVel[c, 0] = vx
            outVel[c, 1] = vy
            outVel[c, 2] = vz
            outE[c] = ec
            outT[c] = T
            outXq[c] = xq

    if order == 2:
        # ---------------- P2+P3+P4+P5 合并：一次面遍历同时算梯度与极值，随即解算与限幅 ----------------
        for c in prange(ncell):
            for j in range(5):
                MN[c, j] = Uc[c, j]
                MX[c, j] = Uc[c, j]
                psi[c, j] = 1.0
            for k in range(cf_ptr[c], cf_ptr[c + 1]):
                f = cf_idx[k]
                if f < NI:
                    a_ = aa[f]
                    b_ = bb[f]
                    wx = Wx[f]
                    wr = Wr[f]
                    for j in range(5):
                        dv = Uc[b_, j] - Uc[a_, j]
                        RX[c, j] += wx * dv
                        RR[c, j] += wr * dv
                        vb = Uc[b_, j]
                        va = Uc[a_, j]
                        if vb < MN[c, j]:
                            MN[c, j] = vb
                        if va < MN[c, j]:
                            MN[c, j] = va
                        if vb > MX[c, j]:
                            MX[c, j] = vb
                        if va > MX[c, j]:
                            MX[c, j] = va
            dt_ = det[c]
            if np.isnan(dt_):
                for j in range(5):
                    Gx[c, j] = 0.0
                    Gr[c, j] = 0.0
            else:
                for j in range(5):
                    gx = (mrr[c] * RX[c, j] - mxr[c] * RR[c, j]) / dt_
                    gr = (-mxr[c] * RX[c, j] + mxx[c] * RR[c, j]) / dt_
                    if not np.isfinite(gx):
                        gx = 0.0
                    if not np.isfinite(gr):
                        gr = 0.0
                    Gx[c, j] = gx
                    Gr[c, j] = gr
            for k in range(cf_ptr[c], cf_ptr[c + 1]):
                f = cf_idx[k]
                if f < NI:
                    if c == aa[f]:
                        lx = dLx[f]
                        lr = dLr[f]
                        for j in range(5):
                            fv = Uc[c, j] + Gx[c, j] * lx + Gr[c, j] * lr
                            dlt = fv - Uc[c, j]
                            hi = MX[c, j] - Uc[c, j]
                            lo = Uc[c, j] - MN[c, j]
                            if hi <= 1e-30:
                                hi = np.inf
                            if lo <= 1e-30:
                                lo = np.inf
                            if dlt > 0:
                                r = dlt / hi
                            elif dlt < 0:
                                r = dlt / -lo
                            else:
                                r = 1.0
                            if r < 0.0:
                                r = 0.0
                            elif r > 1.0:
                                r = 1.0
                            if r < psi[c, j]:
                                psi[c, j] = r
                    else:
                        rx = dRx[f]
                        rr_ = dRr[f]
                        for j in range(5):
                            fv = Uc[c, j] + Gx[c, j] * rx + Gr[c, j] * rr_
                            dlt = fv - Uc[c, j]
                            hi = MX[c, j] - Uc[c, j]
                            lo = Uc[c, j] - MN[c, j]
                            if hi <= 1e-30:
                                hi = np.inf
                            if lo <= 1e-30:
                                lo = np.inf
                            if dlt > 0:
                                r = dlt / hi
                            elif dlt < 0:
                                r = dlt / -lo
                            else:
                                r = 1.0
                            if r < 0.0:
                                r = 0.0
                            elif r > 1.0:
                                r = 1.0
                            if r < psi[c, j]:
                                psi[c, j] = r

    # ---------------- P6) 逐面 HLLC/HLLE → 写入 FM（无竞争） ----------------
    for f in prange(nf):
        nn0 = nhat[f, 0]
        nn1 = nhat[f, 1]
        nn2 = nhat[f, 2]
        if f < NI:
            a_ = aa[f]
            b_ = bb[f]
            L0 = Uc[a_, 0] + psi[a_, 0] * (Gx[a_, 0] * dLx[f] + Gr[a_, 0] * dLr[f])
            L1 = Uc[a_, 1] + psi[a_, 1] * (Gx[a_, 1] * dLx[f] + Gr[a_, 1] * dLr[f])
            L2 = Uc[a_, 2] + psi[a_, 2] * (Gx[a_, 2] * dLx[f] + Gr[a_, 2] * dLr[f])
            L3 = Uc[a_, 3] + psi[a_, 3] * (Gx[a_, 3] * dLx[f] + Gr[a_, 3] * dLr[f])
            L4 = Uc[a_, 4] + psi[a_, 4] * (Gx[a_, 4] * dLx[f] + Gr[a_, 4] * dLr[f])
            R0 = Uc[b_, 0] + psi[b_, 0] * (Gx[b_, 0] * dRx[f] + Gr[b_, 0] * dRr[f])
            R1 = Uc[b_, 1] + psi[b_, 1] * (Gx[b_, 1] * dRx[f] + Gr[b_, 1] * dRr[f])
            R2 = Uc[b_, 2] + psi[b_, 2] * (Gx[b_, 2] * dRx[f] + Gr[b_, 2] * dRr[f])
            R3 = Uc[b_, 3] + psi[b_, 3] * (Gx[b_, 3] * dRx[f] + Gr[b_, 3] * dRr[f])
            R4 = Uc[b_, 4] + psi[b_, 4] * (Gx[b_, 4] * dRx[f] + Gr[b_, 4] * dRr[f])
            rL = L0
            if rL < 1e-5:
                rL = 1e-5
            vL0 = L1 / rL
            vL1 = L2 / rL
            vL2 = L3 / rL
            eL = L4 / rL - 0.5 * (vL0 * vL0 + vL1 * vL1 + vL2 * vL2)
            if eL < 1.0e5:
                eL = 1.0e5
            elif eL > 3.05e6:
                eL = 3.05e6
            pL, _T, aL, _x = _thermo(rL, eL, V4, n1, n2, x1lo, x1hi,
                                    lgmin, lgs, e2lo, e2hi, e2s, ideal)
            EL = L4
            rR = R0
            if rR < 1e-5:
                rR = 1e-5
            vR0 = R1 / rR
            vR1 = R2 / rR
            vR2 = R3 / rR
            eR = R4 / rR - 0.5 * (vR0 * vR0 + vR1 * vR1 + vR2 * vR2)
            if eR < 1.0e5:
                eR = 1.0e5
            elif eR > 3.05e6:
                eR = 3.05e6
            pR, _T, aR, _x = _thermo(rR, eR, V4, n1, n2, x1lo, x1hi,
                                    lgmin, lgs, e2lo, e2hi, e2s, ideal)
            ER = R4
            bnd = False
            bc = 0
        else:
            c = own[f]
            L0 = Uc[c, 0]
            L1 = Uc[c, 1]
            L2 = Uc[c, 2]
            L3 = Uc[c, 3]
            L4 = Uc[c, 4]
            rL = rho[c]
            vL0 = mom[c, 0] / rL
            vL1 = mom[c, 1] / rL
            vL2 = mom[c, 2] / rL
            pL = outP[c]
            aL = outA[c]
            EL = E[c]
            bc = bcode[f]
            if bc == 1 or bc == 2:
                rR = g_rho[f]
                vR0 = g_u[f]
                vR1 = 0.0
                vR2 = 0.0
                if mf_inlet:
                    pR = outP[c]
                    aR = outA[c]
                else:
                    pR = g_p[f]
                    aR = g_a[f]
                ER = g_E[f]
            elif bc == 3:
                rR = rho[c]
                vR0 = mom[c, 0] / rR
                vR1 = mom[c, 1] / rR
                vR2 = mom[c, 2] / rR
                pR = pO_now
                aR = outA[c]
                ER = E[c]
            else:
                rR = rho[c]
                vr0 = mom[c, 0] / rR
                vr1 = mom[c, 1] / rR
                vr2 = mom[c, 2] / rR
                un = vr0 * nn0 + vr1 * nn1 + vr2 * nn2
                vR0 = vr0 - 2.0 * un * nn0
                vR1 = vr1 - 2.0 * un * nn1
                vR2 = vr2 - 2.0 * un * nn2
                pR = outP[c]
                aR = outA[c]
                ER = E[c]
            R0 = rR
            R1 = rR * vR0
            R2 = rR * vR1
            R3 = rR * vR2
            R4 = ER
            bnd = True

        if pL < PMIN:
            pL = PMIN
        if pR < PMIN:
            pR = PMIN
        aL = aL * 1.05
        aR = aR * 1.05

        unL = vL0 * nn0 + vL1 * nn1 + vL2 * nn2
        unR = vR0 * nn0 + vR1 * nn1 + vR2 * nn2
        SL = unL - aL
        if unR - aR < SL:
            SL = unR - aR
        SR = unL + aL
        if unR + aR > SR:
            SR = unR + aR

        star = (SL < 0.0) and (SR > 0.0)
        den = rL * (SL - unL) - rR * (SR - unR)
        if den > 1e-12 or den < -1e-12:
            SM = ((pR - pL + rL * unL * (SL - unL) - rR * unR * (SR - unR)) / den)
        else:
            SM = 0.0
        if SM < SL:
            SM = SL
        elif SM > SR:
            SM = SR

        if SL >= 0.0:
            fm0 = rL * unL
            fm1 = (rL * unL) * vL0 + pL * nn0
            fm2 = (rL * unL) * vL1 + pL * nn1
            fm3 = (rL * unL) * vL2 + pL * nn2
            fm4 = (EL + pL) * unL
        elif SR <= 0.0:
            fm0 = rR * unR
            fm1 = (rR * unR) * vR0 + pR * nn0
            fm2 = (rR * unR) * vR1 + pR * nn1
            fm3 = (rR * unR) * vR2 + pR * nn2
            fm4 = (ER + pR) * unR
        elif star:
            fl0 = rL * unL
            fl1 = (rL * unL) * vL0 + pL * nn0
            fl2 = (rL * unL) * vL1 + pL * nn1
            fl3 = (rL * unL) * vL2 + pL * nn2
            fl4 = (EL + pL) * unL
            fr0 = rR * unR
            fr1 = (rR * unR) * vR0 + pR * nn0
            fr2 = (rR * unR) * vR1 + pR * nn1
            fr3 = (rR * unR) * vR2 + pR * nn2
            fr4 = (ER + pR) * unR
            dSK = SL - unL
            if dSK > 1e-9 or dSK < -1e-9:
                pass
            else:
                dSK = 1e-9
            dSM = SL - SM
            if dSM > 1e-9 or dSM < -1e-9:
                pass
            else:
                dSM = 1e-9
            fac = rL * dSK / dSM
            us0 = fac
            if rL > 1e-30 or rL < -1e-30:
                us1 = fac * ((rL * vL0) / rL + (SM - unL) * nn0)
                us2 = fac * ((rL * vL1) / rL + (SM - unL) * nn1)
                us3 = fac * ((rL * vL2) / rL + (SM - unL) * nn2)
            else:
                us1 = 0.0
                us2 = 0.0
                us3 = 0.0
            us4 = fac * ((rL * 0.0 + EL) / rL + (SM - unL) * (SM + pL / (rL * dSK)))
            fm0 = fl0 + SL * (us0 - rL)
            fm1 = fl1 + SL * (us1 - rL * vL0)
            fm2 = fl2 + SL * (us2 - rL * vL1)
            fm3 = fl3 + SL * (us3 - rL * vL2)
            fm4 = fl4 + SL * (us4 - EL)
            dSK = SR - unR
            if dSK > 1e-9 or dSK < -1e-9:
                pass
            else:
                dSK = 1e-9
            dSM = SR - SM
            if dSM > 1e-9 or dSM < -1e-9:
                pass
            else:
                dSM = 1e-9
            fac = rR * dSK / dSM
            us0 = fac
            if rR > 1e-30 or rR < -1e-30:
                us1 = fac * ((rR * vR0) / rR + (SM - unR) * nn0)
                us2 = fac * ((rR * vR1) / rR + (SM - unR) * nn1)
                us3 = fac * ((rR * vR2) / rR + (SM - unR) * nn2)
            else:
                us1 = 0.0
                us2 = 0.0
                us3 = 0.0
            us4 = fac * (ER / rR + (SM - unR) * (SM + pR / (rR * dSK)))
            fm0 = fr0 + SR * (us0 - rR)
            fm1 = fr1 + SR * (us1 - rR * vR0)
            fm2 = fr2 + SR * (us2 - rR * vR1)
            fm3 = fr3 + SR * (us3 - rR * vR2)
            fm4 = fr4 + SR * (us4 - ER)
        else:
            fm0 = 0.0
            fm1 = 0.0
            fm2 = 0.0
            fm3 = 0.0
            fm4 = 0.0

        if use_hlle:
            dsr = SR - SL
            if dsr < 1e-30:
                dsr = 1e-30
            fl0 = rL * unL
            fl1 = (rL * unL) * vL0 + pL * nn0
            fl2 = (rL * unL) * vL1 + pL * nn1
            fl3 = (rL * unL) * vL2 + pL * nn2
            fl4 = (EL + pL) * unL
            fr0 = rR * unR
            fr1 = (rR * unR) * vR0 + pR * nn0
            fr2 = (rR * unR) * vR1 + pR * nn1
            fr3 = (rR * unR) * vR2 + pR * nn2
            fr4 = (ER + pR) * unR
            sr_sl = SL * SR
            fm0 = (SR * fl0 - SL * fr0 + sr_sl * (rR - rL)) / dsr
            fm1 = (SR * fl1 - SL * fr1 + sr_sl * (rR * vR0 - rL * vL0)) / dsr
            fm2 = (SR * fl2 - SL * fr2 + sr_sl * (rR * vR1 - rL * vL1)) / dsr
            fm3 = (SR * fl3 - SL * fr3 + sr_sl * (rR * vR2 - rL * vL2)) / dsr
            fm4 = (SR * fl4 - SL * fr4 + sr_sl * (ER - EL)) / dsr

        if bnd and bc == 4:
            fm0 = 0.0
            fm1 = pL * nn0
            fm2 = pL * nn1
            fm3 = pL * nn2
            fm4 = 0.0

        FM[f, 0] = fm0
        FM[f, 1] = fm1
        FM[f, 2] = fm2
        FM[f, 3] = fm3
        FM[f, 4] = fm4
        A = fA[f]
        cw = cfl_w[f]
        LAMF[f, 0] = (abs(unL) + aL) * A * cw
        LAMF[f, 1] = (abs(unR) + aR) * A * cw

    # ---------------- P7) 按单元买回残差与 CFL（面号升序，同串行次序） ----------------
    for c in prange(ncell):
        rm_ = 0.0
        rmx = 0.0
        rmy = 0.0
        rmz = 0.0
        rme = 0.0
        lm_ = 0.0
        for k in range(cf_ptr[c], cf_ptr[c + 1]):
            f = cf_idx[k]
            A = fA[f]
            s = cf_sgn[k]
            rm_ += s * (FM[f, 0] * A)
            rmx += s * (FM[f, 1] * A)
            rmy += s * (FM[f, 2] * A)
            rmz += s * (FM[f, 3] * A)
            rme += s * (FM[f, 4] * A)
            if own[f] == c:
                lm_ += LAMF[f, 0]
            else:
                lm_ += LAMF[f, 1]
        RMASS[c] = rm_
        RMOM[c, 0] = rmx
        RMOM[c, 1] = rmy
        RMOM[c, 2] = rmz
        REN[c] = rme
        LAM[c] = lm_
        lm_ = LAM[c]
        if lm_ < 1e-30:
            lm_ = 1e-30
        cand = V[c] / lm_
        tid = get_thread_id()
        if cand < dtbuf[tid]:
            dtbuf[tid] = cand

    # ---------------- dt（全局 min，只扫 32 个线程槽位） ----------------
    dt = 1.0e30
    for i in range(dtbuf.size):
        if dtbuf[i] < dt:
            dt = dtbuf[i]
    co = CO
    if order == 1:
        co = min(CO, 0.10)
    if nstep == 0:
        co = min(CO, 0.02)
    dt = co * dt
    if TSNAP > 0:
        q = TSNAP / 4.0
        if q < dt:
            dt = q
    rem = TEND - t
    if rem < dt:
        dt = rem
    if dt < 1e-12:
        dt = 1e-12

    # 进口/出口质量流（按面号升序串行，仅 ~950 个面，保住逐位一致）
    fin = 0.0
    fout = 0.0
    for i in range(mff.size):
        f = mff[i]
        bc = bcode[f]
        if bc == 1 or bc == 2:
            fin += FM[f, 0] * fA[f]
        elif bc == 3:
            fout += FM[f, 0] * fA[f]

    # ---------------- P8) 单元更新 + 输出 ----------------
    for c in prange(ncell):
        vv = V[c]
        wn = rho[c] - dt * RMASS[c] / vv
        if wn < RHOMIN:
            wn = RHOMIN
        elif wn > 300.0:
            wn = 300.0
        rho[c] = wn
        mom[c, 0] = mom[c, 0] - dt * RMOM[c, 0] / vv
        mom[c, 1] = mom[c, 1] - dt * RMOM[c, 1] / vv
        mom[c, 2] = mom[c, 2] - dt * RMOM[c, 2] / vv
        nn = mom[c, 0] / wn
        ny = mom[c, 1] / wn
        nz = mom[c, 2] / wn
        en = E[c] - dt * REN[c] / vv
        en = en / wn - 0.5 * (nn * nn + ny * ny + nz * nz)
        if en < 1.6e5:
            en = 1.6e5
        elif en > 3.05e6:
            en = 3.05e6
        E[c] = wn * (en + 0.5 * (nn * nn + ny * ny + nz * nz))

        if need_prim:
            outRmom[c, 0] = RMOM[c, 0]
            outRmom[c, 1] = RMOM[c, 1]
            outRmom[c, 2] = RMOM[c, 2]
            rc = rho[c]
            if rc < 1e-30:
                rc = 1e-30
            vx = mom[c, 0] / rc
            vy = mom[c, 1] / rc
            vz = mom[c, 2] / rc
            kin = 0.5 * (vx * vx + vy * vy + vz * vz)
            ee = E[c] / rc - kin
            if ee < 1.0e5:
                ee = 1.0e5
            elif ee > 3.05e6:
                ee = 3.05e6
            p, T, a, xq = _thermo(rc, ee, V4, n1, n2, x1lo, x1hi,
                                  lgmin, lgs, e2lo, e2hi, e2s, ideal)
            outVel[c, 0] = vx
            outVel[c, 1] = vy
            outVel[c, 2] = vz
            outE[c] = ee
            outP[c] = p
            outT[c] = T
            outA[c] = a
            outXq[c] = xq

    return dt, fin, fout
