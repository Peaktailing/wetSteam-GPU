#!/usr/bin/env python3
"""cmp_stage0.py -- outer0 stage-by-stage compare: GPU POC probe results/probe vs OF7 per-outer golden ref/dump_perouter.
Golden outer0 files are prefixed o1_ (rdOuter increments at start of outer loop).
Usage: python3 tools/cmp_stage0.py results/probe ref/dump_perouter
"""
import sys, os
from array import array

def load(p):
    if not os.path.exists(p): return None
    a = array('d'); a.frombytes(open(p, 'rb').read()); return a

def stats(x, y):
    n = len(x)
    if n != len(y): return 'LEN %d vs %d' % (n, len(y))
    ymax = max((abs(v) for v in y), default=0.0); scale = ymax or 1.0
    t1, t2 = 1e-6*scale, 1e-3*scale
    maxAbs = 0.0; worst = -1; n1 = 0; n2 = 0; maxRel = 0.0; wr = 0
    floor = 1e-3*scale
    for i in range(n):
        d = abs(x[i]-y[i])
        if d > maxAbs: maxAbs = d; worst = i
        if d > t1: n1 += 1
        if d > t2: n2 += 1
        den = abs(y[i]) if abs(y[i]) > floor else floor
        r = d/den
        if r > maxRel: maxRel = r; wr = i
    return dict(maxAbs=maxAbs, maxRel=maxRel, worst=worst, worstRel=wr, n1=n1, n2=n2,
                gx=(min(x), max(x)), ry=(min(y), max(y)))

def main():
    P, G = sys.argv[1], sys.argv[2]
    def g(name): return load(os.path.join(P, name + '.bin'))
    def r(name): return load(os.path.join(G, name))
    print('%-38s %10s %10s %8s %8s %8s | %-21s %-21s' % ('stage', 'maxAbs', 'maxRel', 'nBad6', 'nBad3', 'worst', 'gpu[min,max]', 'ref[min,max]'))
    def row(label, x, y):
        if x is None or y is None:
            print('%-38s MISSING gpu=%s ref=%s' % (label, x is not None, y is not None)); return
        s = stats(x, y)
        if isinstance(s, str): print('%-38s %s' % (label, s)); return
        print('%-38s %10.3e %10.3e %8d %8d %8d | %-21s %-21s' % (
            label, s['maxAbs'], s['maxRel'], s['n1'], s['n2'], s['worst'],
            '%.2e..%.2e' % s['gx'], '%.2e..%.2e' % s['ry']))

    print('=== init (loaded / 01_init) ===')
    for gpu, gold in [('init_p_c','o0_p.c'),('init_T_c','o0_T.c'),('init_U_c','o0_U.c'),
                      ('init_rho_c','o0_rho.c'),('init_rho_b','o0_rho.b'),
                      ('init_psi_c','o0_psi_wet.c'),('init_psi_b','o0_psi_wet.b'),
                      ('init_he_c','o0_he.c'),('init_heGas_c','o0_heGas.c'),
                      ('init_psiG_c','o0_psi_gas.c'),('init_w_c','o0_w.c'),
                      ('init_mu_c','o0_mu.c'),('init_alpha_c','o0_alpha.c'),
                      ('init_nut_c','o0_nut.c'),('init_alphat_c','o0_alphat.c'),
                      ('init_phi_f','o0_phi.allf')]:
        row('init ' + gpu, g(gpu), r(gold))

    print('=== outer0 rhoEqn ===')
    row('rhoEqn.diag', g('o0_rhoEqn_diag'), r('o1_rhoEqn.diag'))
    row('rhoEqn.source', g('o0_rhoEqn_source'), r('o1_rhoEqn.source'))
    row('rho after rhoEqn', g('o0_rhoEqn_rho_c'), r('o1_rho_after_rhoEqn.c'))

    print('=== outer0 UEqn matrix / solve ===')
    row('UEqn.diag', g('o0_UEqn_diag'), r('o1_UEqn.diag'))
    row('UEqn.upper', g('o0_UEqn_upper'), r('o1_UEqn.upper'))
    row('UEqn.lower', g('o0_UEqn_lower'), r('o1_UEqn.lower'))
    row('UEqn.source', g('o0_UEqn_source'), r('o1_UEqn.source'))
    row('U after UEqn solve', g('o0_UEqn_U_c'), r('o1_U_after_UEqn.c'))
    row('U.b after UEqn solve', g('o0_UEqn_U_b'), r('o1_U_after_UEqn.b'))

    print('=== outer0 EEqn matrix / solve ===')
    row('EEqn.diag', g('o0_EEqn_diag'), r('o1_EEqn.diag'))
    row('EEqn.upper', g('o0_EEqn_upper'), r('o1_EEqn.upper'))
    row('EEqn.lower', g('o0_EEqn_lower'), r('o1_EEqn.lower'))
    row('EEqn.source', g('o0_EEqn_source'), r('o1_EEqn.source'))
    row('he after EEqn solve', g('o0_EEqn_he_c'), r('o1_he_after_EEqn.c'))
    row('he.b after EEqn solve', g('o0_EEqn_he_b'), r('o1_he_after_EEqn.b'))

    print('=== outer0 w / steam.correct (after wEqn+steam2 vs golden after_cond/after_steam) ===')
    row('w after cond', g('o0_wEqn_w_c'), r('o1_w_after_cond.c'))
    row('T after steam', g('o0_wEqn_T_c'), r('o1_T_after_steam.c'))
    row('psi_wet after steam', g('o0_wEqn_psi_c'), r('o1_psi_wet_after_steam.c'))
    row('rho after steam', g('o0_wEqn_rho_c'), r('o1_rho_after_steam.c'))
    row('mu after steam', g('o0_wEqn_mu_c'), r('o1_mu_after_steam.c'))
    row('alpha after steam', g('o0_wEqn_alpha_c'), r('o1_alpha_after_steam.c'))

    print('=== outer0 pEqn prep / matrix / solve (pc0=c1, pc1=c2) ===')
    for pc, c in [(0,'c1'), (1,'c2')]:
        p = 'pg_c%d_' % (pc+1)
        gg = 'o1_pEqn_%s_' % c
        print('--- pc%d (golden %s) ---' % (pc, c))
        row('  UEqn_A (A=D/V)', None, r(gg+'UEqn_A.c'))
        row('  rAU', g(p+'rAU_c'), r(gg+'rAU.c'))
        row('  rAU.b', None, r(gg+'rAU.b'))
        row('  HbyA', g(p+'HbyA_c'), r(gg+'HbyA.c'))
        row('  rhorAUf', g(p+'rhoRAU_f'), r(gg+'rhorAUf.allf'))
        row('  phiHbyA', g(p+'phiHbyA_f'), r(gg+'phiHbyA.allf'))
        row('  n0.diag', g(p+'diag'), r(gg+'n0.diag'))
        row('  n0.upper', g(p+'upper'), r(gg+'n0.upper'))
        row('  n0.lower', g(p+'lower'), r(gg+'n0.lower'))
        row('  n0.source', g(p+'source'), r(gg+'n0.source'))
        row('  p_sol vs n0_p', g(p+'p_sol_c'), r(gg+'n0_p.c'))
        row('  n1.diag', None, r(gg+'n1.diag'))
        row('  p_post vs n1_p', g(p+'p_c'), r(gg+'n1_p.c'))
        row('  U vs n1_U', g(p+'U_c'), r(gg+'n1_U.c'))
        row('  phi vs n1_phi', g(p+'phi_f'), r(gg+'n1_phi.allf'))
        row('  rho_end vs n1_rho', g(p+'rho_end_c'), r(gg+'n1_rho.c'))

    print('=== outer0 turb ===')
    row('k after turb', g('o0_turb_k_c'), r('o1_k_after_turb.c'))
    row('omega after turb', g('o0_turb_om_c'), r('o1_omega_after_turb.c'))
    row('nut after turb', g('o0_turb_nut_c'), r('o1_nut_after_turb.c'))
    row('alphat after turb', g('o0_turb_alphat_c'), r('o1_alphat_after_turb.c'))

    print('=== golden outer0 self-consistency ===')
    row('o1 UEqn.diag vs c1_UEqn_A', r('o1_UEqn.diag'), r('o1_pEqn_c1_UEqn_A.c'))

if __name__ == '__main__':
    main()
