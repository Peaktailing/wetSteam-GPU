#!/usr/bin/env python3
"""cmp_iter.py -- compare GPU probe per outer/pcorr against OF7 golden pEqn_c<k> anchors.
k mapping: k = 2*outer + pc + 1  (outer 0..3, pc 0..1) since rdPCorr counts globally.
Usage: python3 tools/cmp_iter.py results/probe ref/dump_step1
"""
import sys, os
from array import array

def load(p):
    if not os.path.exists(p): return None
    a = array('d'); a.frombytes(open(p, 'rb').read()); return a

def stats(x, y):
    n = len(x)
    if n != len(y): return 'LEN %d vs %d' % (n, len(y))
    ymax = max(abs(v) for v in y); scale = ymax or 1.0
    t1, t2 = 1e-6*scale, 1e-3*scale
    maxAbs = 0.0; worst = -1; n1 = 0; n2 = 0; maxRel = 0.0
    floor = 1e-3*scale
    for i in range(n):
        d = abs(x[i]-y[i])
        if d > maxAbs: maxAbs = d; worst = i
        if d > t1: n1 += 1
        if d > t2: n2 += 1
        den = abs(y[i]) if abs(y[i]) > floor else floor
        r = d/den
        if r > maxRel: maxRel = r
    return dict(maxAbs=maxAbs, maxRel=maxRel, worst=worst, n1=n1, n2=n2,
                gx=(min(x), max(x)), ry=(min(y), max(y)))

def main():
    P, G = sys.argv[1], sys.argv[2]
    def g(name): return load(os.path.join(P, name + '.bin'))
    def r(name): return load(os.path.join(G, name))
    print('%-30s %10s %10s %8s %8s | %-21s %-21s' % ('stage', 'maxAbs', 'maxRel', 'nBad6', 'worst', 'gpu[min,max]', 'ref[min,max]'))
    def row(label, x, y):
        if x is None or y is None:
            print('%-30s MISSING gpu=%s ref=%s' % (label, x is not None, y is not None)); return
        s = stats(x, y)
        if isinstance(s, str): print('%-30s %s' % (label, s)); return
        print('%-30s %10.3e %10.3e %8d %8d | %-21s %-21s' % (
            label, s['maxAbs'], s['maxRel'], s['n1'], s['worst'],
            '%.2e..%.2e' % s['gx'], '%.2e..%.2e' % s['ry']))
    for ko in range(4):
        k = 2*ko + 1
        row('o%d UEqn.diag vs c%d_UEqn_A' % (ko, k), g('o%d_UEqn_diag' % ko), r('pEqn_c%d_UEqn_A.c' % k))
        for pc in range(2):
            k = 2*ko + pc + 1
            p = 'pg_c%d_' % k
            gg = 'pEqn_c%d_' % k
            print('--- outer %d pc %d (golden c%d) ---' % (ko, pc, k))
            row('  rAU.c', g(p+'rAU_c'), r(gg+'rAU.c'))
            row('  HbyA.c', g(p+'HbyA_c'), r(gg+'HbyA.c'))
            row('  rhorAUf', g(p+'rhoRAU_f'), r(gg+'rhorAUf.allf'))
            row('  phiHbyA', g(p+'phiHbyA_f'), r(gg+'phiHbyA.allf'))
            row('  mat n0.diag', g(p+'diag'), r(gg+'n0.diag'))
            row('  mat n0.upper', g(p+'upper'), r(gg+'n0.upper'))
            row('  mat n0.lower', g(p+'lower'), r(gg+'n0.lower'))
            row('  mat n0.source', g(p+'source'), r(gg+'n0.source'))
            row('  p_sol vs n0_p', g(p+'p_sol_c'), r(gg+'n0_p.c'))
            row('  p_post vs n1_p', g(p+'p_c'), r(gg+'n1_p.c'))
            row('  U vs n1_U', g(p+'U_c'), r(gg+'n1_U.c'))
            row('  rho_end vs n1_rho', g(p+'rho_end_c'), r(gg+'n1_rho.c'))
            row('  phi vs n1_phi', g(p+'phi_f'), r(gg+'n1_phi.allf'))
    print('=== golden self-consistency: pEqn_c7_UEqn_A vs UEqn.diag (both outer3) ===')
    row('  c7_UEqn_A vs UEqn.diag', r('pEqn_c7_UEqn_A.c'), r('UEqn.diag'))
    print('=== our own iteration drift: o0 vs o3 ===')
    for nm in ['UEqn_diag', 'EEqn_diag', 'sc1_T_c', 'sc1_rho_c', 'sc1_psi_c', 'sc1_w_c', 'wEqn_w_c', 'turb_k_c', 'turb_om_c']:
        row('o0 vs o3 ' + nm, g('o0_' + nm), g('o3_' + nm))

if __name__ == '__main__':
    main()
