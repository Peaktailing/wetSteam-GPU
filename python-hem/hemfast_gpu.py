"""HEM 求解器的 GPU 内核（numba.cuda 版）。

设计约束：
  - 公式、判据、边界处理逐字照抄 hemfast_par.advance_par，一个字符不改；
  - 唯一协商的地方是「谁来累加」：P7 的 dt 归约由每线程 1 槽改成
    block 内 shared 树归约 + 每 block 一个最小值，再由 host 求 min。
    min 与次序无关，因此结果与 CPU 版逐位等价；
  - fin/fout 用 atomicAdd（只用于打印与收敛监控，不参与时间推进，
    所以次序差异不影响解场）；
  - 全部数据常驻显存，每步只往返一个 dt 标量与一个 (fin,fout) 对。

5 个 kernel：K1(P1) K2(P2+P3+P4+P5) K3(P6) K4(P7) K5(P8)
"""
import math
import numpy as np
from numba import cuda

BLK = 256


# ---------------------------------------------------------------- device 热物性
@cuda.jit(device=True, inline=True)
def _tab_dev(r, e, V4, n1, n2, x1lo, x1hi, lgmin, lgs, e2lo, e2hi, e2s):
    if r < x1lo:
        r = x1lo
    elif r > x1hi:
        r = x1hi
    q1 = ((math.log(r) - lgmin) / lgs) * (n1 - 1)
    ec = e
    if ec < e2lo:
        ec = e2lo
    elif ec > e2hi:
        ec = e2hi
    q2 = (ec - e2lo) / e2s * (n2 - 1)
    i1 = int(math.floor(q1))
    if i1 < 0:
        i1 = 0
    elif i1 > n1 - 2:
        i1 = n1 - 2
    j1 = int(math.floor(q2))
    if j1 < 0:
        j1 = 0
    elif j1 > n2 - 2:
        j1 = n2 - 2
    f1 = q1 - i1
    f2 = q2 - j1
    b = (i1 * n2 + j1) * 4
    b01 = b + 4
    b10 = b + n2 * 4
    b11 = b10 + 4
    p = ((V4[b] * (1 - f2) + V4[b01] * f2) * (1 - f1)
         + (V4[b10] * (1 - f2) + V4[b11] * f2) * f1)
    T = ((V4[b + 1] * (1 - f2) + V4[b01 + 1] * f2) * (1 - f1)
         + (V4[b10 + 1] * (1 - f2) + V4[b11 + 1] * f2) * f1)
    a = ((V4[b + 2] * (1 - f2) + V4[b01 + 2] * f2) * (1 - f1)
         + (V4[b10 + 2] * (1 - f2) + V4[b11 + 2] * f2) * f1)
    xq = ((V4[b + 3] * (1 - f2) + V4[b01 + 3] * f2) * (1 - f1)
          + (V4[b10 + 3] * (1 - f2) + V4[b11 + 3] * f2) * f1)
    if p < 100.0:
        p = 100.0
    elif p > 1.0e6:
        p = 1.0e6
    if T < 290.0:
        T = 290.0
    elif T > 700.0:
        T = 700.0
    if a < 10.0:
        a = 10.0
    if xq < 0.0:
        xq = 0.0
    elif xq > 1.0:
        xq = 1.0
    return p, T, a, xq


@cuda.jit(device=True, inline=True)
def _thermo_dev(r, e, V4, n1, n2, x1lo, x1hi, lgmin, lgs, e2lo, e2hi, e2s, ideal):
    if ideal:
        rr = r
        if rr < 1e-9:
            rr = 1e-9
        p = 0.4 * rr * e
        if p < 100.0:
            p = 100.0
        a = 1.4 * p / rr
        if a < 1.0:
            a = 1.0
        a = math.sqrt(a)
        T = p / (rr * 461.5)
        return p, T, a, 1.0
    return _tab_dev(r, e, V4, n1, n2, x1lo, x1hi, lgmin, lgs, e2lo, e2hi, e2s)


# ---------------------------------------------------------------- K1 = P1
@cuda.jit
def k_p1(ncell, rho, mom, E, V4, n1, n2, x1lo, x1hi, lgmin, lgs, e2lo, e2hi, e2s,
         ideal, order, need_prim,
         Uc, RX, RR, outP, outA, outT, outE, outXq, outVel):
    c = cuda.grid(1)
    if c < ncell:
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
        p, T, a, xq = _thermo_dev(rho[c], ec, V4, n1, n2, x1lo, x1hi,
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


# ---------------------------------------------------------------- K2 = P2+P3+P4+P5
@cuda.jit
def k_p2345(ncell, NI, Uc, cf_ptr, cf_idx, aa, bb, Wx, Wr,
            MN, MX, psi, det, mxx, mrr, mxr, Gx, Gr, RX, RR,
            dLx, dLr, dRx, dRr):
    c = cuda.grid(1)
    if c < ncell:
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
        if math.isnan(dt_):
            for j in range(5):
                Gx[c, j] = 0.0
                Gr[c, j] = 0.0
        else:
            for j in range(5):
                gx = (mrr[c] * RX[c, j] - mxr[c] * RR[c, j]) / dt_
                gr = (-mxr[c] * RX[c, j] + mxx[c] * RR[c, j]) / dt_
                if not math.isfinite(gx):
                    gx = 0.0
                if not math.isfinite(gr):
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
                            hi = math.inf
                        if lo <= 1e-30:
                            lo = math.inf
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
                            hi = math.inf
                        if lo <= 1e-30:
                            lo = math.inf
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


# ---------------------------------------------------------------- K3 = P6
@cuda.jit
def k_p6(nf, NI, nhat, aa, bb, Uc, psi, Gx, Gr, dLx, dLr, dRx, dRr,
         rho, mom, E, outP, outA, own, bcode, g_rho, g_u, g_p, g_a, g_E,
         V4, n1, n2, x1lo, x1hi, lgmin, lgs, e2lo, e2hi, e2s, ideal,
         PMIN, pO_now, use_hlle, mf_inlet, FM, LAMF, fA, cfl_w, finout):
    f = cuda.grid(1)
    if f < nf:
        nn0 = nhat[f, 0]
        nn1 = nhat[f, 1]
        nn2 = nhat[f, 2]
        bnd = False
        bc = 0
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
            pL, _T, aL, _x = _thermo_dev(rL, eL, V4, n1, n2, x1lo, x1hi,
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
            pR, _T2, aR, _x2 = _thermo_dev(rR, eR, V4, n1, n2, x1lo, x1hi,
                                           lgmin, lgs, e2lo, e2hi, e2s, ideal)
            ER = R4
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
            SM = (pR - pL + rL * unL * (SL - unL) - rR * unR * (SR - unR)) / den
        else:
            SM = 0.0
        if SM < SL:
            SM = SL
        elif SM > SR:
            SM = SR

        fm0 = 0.0
        fm1 = 0.0
        fm2 = 0.0
        fm3 = 0.0
        fm4 = 0.0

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
        if bnd:
            if bc == 1 or bc == 2:
                cuda.atomic.add(finout, 0, FM[f, 0] * A)
            elif bc == 3:
                cuda.atomic.add(finout, 1, FM[f, 0] * A)


# ---------------------------------------------------------------- K4 = P7
@cuda.jit
def k_p7(ncell, cf_ptr, cf_idx, cf_sgn, FM, LAMF, fA, own, V,
         RMASS, RMOM, REN, LAM, bmin):
    sh = cuda.shared.array(BLK, dtype=np.float64)
    tid = cuda.threadIdx.x
    c = cuda.grid(1)
    v = 1.0e30
    if c < ncell:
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
        v = V[c] / lm_
    sh[tid] = v
    cuda.syncthreads()
    s = BLK // 2
    while s > 0:
        if tid < s:
            if sh[tid + s] < sh[tid]:
                sh[tid] = sh[tid + s]
        cuda.syncthreads()
        s = s // 2
    if tid == 0:
        bmin[cuda.blockIdx.x] = sh[0]


# ---------------------------------------------------------------- K5 = P8
@cuda.jit
def k_p8(ncell, V, rho, mom, E, RMASS, RMOM, REN, dt, RHOMIN, need_prim,
         V4, n1, n2, x1lo, x1hi, lgmin, lgs, e2lo, e2hi, e2s, ideal,
         outP, outA, outT, outE, outXq, outVel, outRmom):
    c = cuda.grid(1)
    if c < ncell:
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
            p, T, a, xq = _thermo_dev(rc, ee, V4, n1, n2, x1lo, x1hi,
                                      lgmin, lgs, e2lo, e2hi, e2s, ideal)
            outVel[c, 0] = vx
            outVel[c, 1] = vy
            outVel[c, 2] = vz
            outE[c] = ee
            outP[c] = p
            outT[c] = T
            outA[c] = a
            outXq[c] = xq


def grid_of(n, blk=BLK):
    return ((n + blk - 1) // blk, blk)
