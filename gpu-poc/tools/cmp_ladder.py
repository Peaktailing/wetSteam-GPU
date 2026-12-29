#!/usr/bin/env python3
"""cmp_ladder.py -- stage-by-stage GPU-probe vs OF7 golden (ref/dump_step1) comparison.

Pure python (array module; server python3.9 has no numpy).

Usage: python3 tools/cmp_ladder.py results/probe ref/dump_step1 [match_substr]

Each pair: (label, gpu_file_or_None, golden_file).  For each pair prints:
  label, n, maxAbs, maxRel (vs max|ref|), relL2, worstIdx, nBad@1e-6, nBad@1e-3,
  gpu range [min,max], ref range [min,max], status
"""
import sys, os, math
from array import array

def load(path):
    if path is None or not os.path.exists(path):
        return None
    sz = os.path.getsize(path)
    if sz % 8 != 0:
        return None
    a = array('d')
    with open(path, 'rb') as f:
        a.frombytes(f.read())
    return a

def stats(x, y):
    n = min(len(x), len(y))
    if len(x) != len(y):
        return dict(n=n, note='LEN %d vs %d' % (len(x), len(y)))
    if n == 0:
        return dict(n=0, note='empty')
    ymax = 0.0; xmax = 0.0; maxAbs = 0.0; worst = -1
    for i in range(n):
        ay = abs(y[i]); ax = abs(x[i])
        if ay > ymax: ymax = ay
        if ax > xmax: xmax = ax
        d = abs(x[i] - y[i])
        if d > maxAbs:
            maxAbs = d; worst = i
    scale = ymax if ymax > 0 else 1.0
    # maxRel: |dx| / max(|y|, 1e-3*scale)  (avoid div by ~0 at zeros)
    floor = 1e-3 * scale
    maxRel = 0.0; worstRel = -1
    n1 = 0; n2 = 0; firstBad = -1; s2 = 0.0; sy2 = 0.0
    t1 = 1e-6 * scale; t2 = 1e-3 * scale
    nan = 0
    for i in range(n):
        dx = abs(x[i] - y[i])
        if x[i] != x[i] or y[i] != y[i]:
            nan += 1; continue
        den = abs(y[i]) if abs(y[i]) > floor else floor
        r = dx / den
        if r > maxRel: maxRel = r; worstRel = i
        if dx > t1:
            n1 += 1
            if firstBad < 0: firstBad = i
        if dx > t2: n2 += 1
        s2 += dx * dx; sy2 += y[i] * y[i]
    relL2 = math.sqrt(s2 / sy2) if sy2 > 0 else float('nan')
    return dict(n=n, maxAbs=maxAbs, maxRel=maxRel, worstIdx=worst, worstRelIdx=worstRel,
                n1=n1, n2=n2, firstBad=firstBad, relL2=relL2, xmax=xmax, ymax=ymax, nan=nan)

def fmt(v):
    if v is None: return '-'
    if isinstance(v, int): return str(v)
    if v == 0: return '0'
    return '%.3e' % v

# ---------------- pairs -------------------------------------------------------
# (label, gpu name (no .bin), golden name)
PAIRS = [
 # ---- init fields (golden initial) ----
 ('init/p.c', 'init_p_c', 'p.c'),
 ('init/p.b', 'init_p_b', 'p.b'),
 ('init/T.c', 'init_T_c', 'T.c'),
 ('init/T.b', 'init_T_b', 'T.b'),
 ('init/U.c', 'init_U_c', 'U.c'),
 ('init/U.b', 'init_U_b', 'U.b'),
 ('init/rho.c', 'init_rho_c', 'rho.c'),
 ('init/rho.b', 'init_rho_b', 'rho.b'),
 ('init/psi_wet.c', 'init_psi_c', 'psi_wet.c'),
 ('init/psi_wet.b', 'init_psi_b', 'psi_wet.b'),
 ('init/psi_gas.c', 'init_psiG_c', 'psi_gas.c'),
 ('init/he.c', 'init_he_c', 'he.c'),
 ('init/he.b', 'init_he_b', 'he.b'),
 ('init/heGas.c', 'init_heGas_c', 'heGas.c'),
 ('init/w.c', 'init_w_c', 'w.c'),
 ('init/w.b', 'init_w_b', 'w.b'),
 ('init/k.c', 'init_k_c', 'k.c'),
 ('init/omega.c', 'init_om_c', 'omega.c'),
 ('init/mu.c', 'init_mu_c', 'mu.c'),
 ('init/mu.b', 'init_mu_b', 'mu.b'),
 ('init/alpha.c', 'init_alpha_c', 'alpha.c'),
 ('init/alpha.b', 'init_alpha_b', 'alpha.b'),
 ('init/alphaEff.c', 'init_alphaEff_c', 'alphaEff.c'),
 ('init/alphaEff.b', 'init_alphaEff_b', 'alphaEff.b'),
 ('init/nut.c', 'init_nut_c', 'nut.c'),
 ('init/alphat.c', 'init_alphat_c', 'alphat.c'),
 ('init/phi.allf', 'init_phi_f', 'phi.allf'),
 # ---- outer0 rhoEqn ----
 ('o0/rhoEqn.diag', 'o0_rhoEqn_diag', 'rhoEqn.diag'),
 ('o0/rhoEqn.upper', 'o0_rhoEqn_upper', 'rhoEqn.upper'),
 ('o0/rhoEqn.lower', 'o0_rhoEqn_lower', 'rhoEqn.lower'),
 ('o0/rhoEqn.source', 'o0_rhoEqn_source', 'rhoEqn.source'),
 ('o0/rho_after_rhoEqn.c', 'o0_rhoEqn_rho_c', 'rho_after_rhoEqn.c'),
 # ---- UEqn / EEqn matrices, last outer (ko=3) ----
 ('o3/UEqn.diag', 'o3_UEqn_diag', 'UEqn.diag'),
 ('o3/UEqn.upper', 'o3_UEqn_upper', 'UEqn.upper'),
 ('o3/UEqn.lower', 'o3_UEqn_lower', 'UEqn.lower'),
 ('o3/UEqn.source', 'o3_UEqn_source', 'UEqn.source'),
 ('o3/U_after_UEqn.c', 'o3_UEqn_U_c', 'U_after_UEqn.c'),
 ('o3/U_after_UEqn.b', 'o3_UEqn_U_b', 'U_after_UEqn.b'),
 ('o3/EEqn.diag', 'o3_EEqn_diag', 'EEqn.diag'),
 ('o3/EEqn.upper', 'o3_EEqn_upper', 'EEqn.upper'),
 ('o3/EEqn.lower', 'o3_EEqn_lower', 'EEqn.lower'),
 ('o3/EEqn.source', 'o3_EEqn_source', 'EEqn.source'),
 ('o3/he_after_EEqn.c', 'o3_EEqn_he_c', 'he_after_EEqn.c'),
 ('o3/he_after_EEqn.b', 'o3_EEqn_he_b', 'he_after_EEqn.b'),
 # ---- outer0 UEqn/EEqn (no golden; own value check vs init not automated) ----
 # ---- steam snapshots, last outer ----
 ('o3/T_after_steam.c', 'o3_sc1_T_c', 'T_after_steam.c'),
 ('o3/T_after_steam.b', 'o3_sc1_T_b', 'T_after_steam.b'),
 ('o3/T_after_wEqnsteam.c', 'o3_wEqn_T_c', 'T_after_steam.c'),
 ('o3/w_after_cond.c', 'o3_wEqn_w_c', 'w_after_cond.c'),
 ('o3/w_c_steam1.c', 'o3_sc1_w_c', 'w_after_cond.c'),
 ('o3/rho_after_steam.c', 'o3_sc1_rho_c', 'rho_after_steam.c'),
 ('o3/rho_after_wEqnsteam.c', 'o3_wEqn_rho_c', 'rho_after_steam.c'),
 ('o3/psi_wet_after_steam.c', 'o3_sc1_psi_c', 'psi_wet_after_steam.c'),
 ('o3/psi_wet_after_wEqn.c', 'o3_wEqn_psi_c', 'psi_wet_after_steam.c'),
 ('o3/mu_after_steam.c', 'o3_sc1_mu_c', 'mu_after_steam.c'),
 ('o3/alpha_after_steam.c', 'o3_sc1_alpha_c', 'alpha_after_steam.c'),
 # ---- pEqn corrections c1..c8 ----
]
for k in range(1, 9):
    p = 'pg_c%d_' % k
    g = 'pEqn_c%d_' % k
    PAIRS += [
     ('c%d/rAU.c' % k, p + 'rAU_c', g + 'rAU.c'),
     ('c%d/HbyA.c' % k, p + 'HbyA_c', g + 'HbyA.c'),
     ('c%d/rhorAUf.allf' % k, p + 'rhoRAU_f', g + 'rhorAUf.allf'),
     ('c%d/phiHbyA.allf' % k, p + 'phiHbyA_f', g + 'phiHbyA.allf'),
     ('c%d/n0.diag' % k, p + 'diag', g + 'n0.diag'),
     ('c%d/n0.upper' % k, p + 'upper', g + 'n0.upper'),
     ('c%d/n0.lower' % k, p + 'lower', g + 'n0.lower'),
     ('c%d/n0.source' % k, p + 'source', g + 'n0.source'),
     ('c%d/n1.diag' % k, p + 'diag', g + 'n1.diag'),
     ('c%d/n1.source' % k, p + 'source', g + 'n1.source'),
     ('c%d/p_sol_vs_n0p' % k, p + 'p_sol_c', g + 'n0_p.c'),
     ('c%d/p_sol_vs_n1p' % k, p + 'p_sol_c', g + 'n1_p.c'),
     ('c%d/p_post_vs_n1p' % k, p + 'p_c', g + 'n1_p.c'),
     ('c%d/U_vs_n1U' % k, p + 'U_c', g + 'n1_U.c'),
     ('c%d/rho_vs_n1rho' % k, p + 'rho_end_c', g + 'n1_rho.c'),
     ('c%d/phi_vs_n1phi' % k, p + 'phi_f', g + 'n1_phi.allf'),
    ]
# ---- turb last outer ----
PAIRS += [
 ('o3/turb_k.c', 'o3_turb_k_c', 'k_after_turb.c'),
 ('o3/turb_omega.c', 'o3_turb_om_c', 'omega_after_turb.c'),
 ('o3/turb_nut.c', 'o3_turb_nut_c', 'nut_after_turb.c'),
 ('o3/turb_alphat.c', 'o3_turb_alphat_c', 'alphat_after_turb.c'),
]

def main():
    probe = sys.argv[1] if len(sys.argv) > 1 else 'results/probe'
    gold = sys.argv[2] if len(sys.argv) > 2 else 'ref/dump_step1'
    filt = sys.argv[3] if len(sys.argv) > 3 else None
    hdr = '%-26s %8s %10s %10s %10s %8s %8s %8s | %-11s %-11s | %s' % (
        'stage/field', 'n', 'maxAbs', 'maxRel', 'relL2', 'worst', 'nBad6', 'nBad3', 'gpu[min,max]', 'ref[min,max]', 'note')
    print(hdr); print('-' * len(hdr))
    nbad_rows = 0
    for label, gname, rname in PAIRS:
        if filt and filt not in label: continue
        gp = os.path.join(probe, gname + '.bin')
        rp = os.path.join(gold, rname)
        x = load(gp); y = load(rp)
        if x is None or y is None:
            print('%-26s MISSING gpu=%s ref=%s' % (label, 'ok' if x is not None else 'no', 'ok' if y is not None else 'no'))
            continue
        st = stats(x, y)
        if 'note' in st and 'maxAbs' not in st:
            print('%-26s %8d %s' % (label, st['n'], st['note'])); continue
        note = ''
        if st['nan']: note += 'NAN=%d ' % st['nan']
        print('%-26s %8d %10s %10s %10s %8d %8d %8d | %-11s %-11s | %s' % (
            label, st['n'], fmt(st['maxAbs']), fmt(st['maxRel']), fmt(st['relL2']),
            st['worstIdx'], st['n1'], st['n2'],
            '%.3e..%.3e' % (min(x), max(x)), '%.3e..%.3e' % (min(y), max(y)), note))
    print('done')

if __name__ == '__main__':
    main()