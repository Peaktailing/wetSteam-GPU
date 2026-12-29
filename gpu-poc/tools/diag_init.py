#!/usr/bin/env python3
"""diag_init.py -- diagnose t=0 (post-loader) discrepancies GPU vs golden.

Usage: python3 tools/diag_init.py results/probe ref/dump_step1
Pure python (array module)."""
import sys, os
from array import array

def ld(p):
    a = array('d'); a.frombytes(open(p, 'rb').read()); return a

probe, gold = sys.argv[1], sys.argv[2]
def g(f): return ld(os.path.join(probe, f + '.bin'))
def r(f): return ld(os.path.join(gold, f))

def patches(path):
    out = []
    for l in open(path):
        if l.startswith('#') or not l.strip(): continue
        t = l.split()
        out.append((int(t[0]), t[1], t[2], int(t[3]), int(t[4]), int(t[5])))
    return out

ps = patches(os.path.join(gold, 'patches.txt'))
nI = ps[0][5]

def patch_stats(label, x, y, ncomp, scale):
    # x,y: boundary arrays (face-major, scalar or interleaved vec)
    print('==', label, 'boundary per-patch')
    for idx, name, typ, sf, nf, ni in ps:
        off = sf
        if ncomp == 1:
            xs = x[off:off+nf]; ys = y[off:off+nf]
        else:
            xs = [x[3*(off+i)+c] for i in range(nf) for c in range(ncomp)]
            ys = [y[3*(off+i)+c] for i in range(nf) for c in range(ncomp)]
        md = max((abs(a-b) for a, b in zip(xs, ys)), default=0)
        nb = sum(1 for a, b in zip(xs, ys) if abs(a-b) > 1e-6*scale)
        if ncomp == 1:
            print('  %-14s %-13s nf=%6d maxAbs=%10.3e nBad=%6d  x0=%12.5e y0=%12.5e' % (name, typ, nf, md, nb, xs[0], ys[0]))
        else:
            print('  %-14s %-13s nf=%6d maxAbs=%10.3e nBad=%6d  x0=(%.5g,%.5g,%.5g) y0=(%.5g,%.5g,%.5g)' % (name, typ, nf, md, nb, xs[0],xs[1],xs[2], ys[0],ys[1],ys[2]))

# ---- 1. initial rho ----
rho_g = g('init_rho_c'); rho_r = r('rho.c'); w = r('w.c'); T = r('T.c'); p = r('p.c')
psiG = g('init_psiG_c'); psi = g('init_psi_c'); psi_r = r('psi_wet.c'); he = r('he.c')
print('### init rho.c: n=%d maxAbs=%.3e' % (len(rho_r), max(abs(a-b) for a, b in zip(rho_g, rho_r))))
bad = [i for i in range(len(rho_g)) if abs(rho_g[i]-rho_r[i]) > 1e-6*max(rho_r)]
print('  nBad(1e-6) =', len(bad))
for i in bad[:8]:
    print('  cell %6d p=%.4e T=%.3f w=%.5e he=%.5e psiG=%.5e rhoG=%.5e ref_rho=%.5e our_rho=%.5e ratio=%.6f'
          % (i, p[i], T[i], w[i], he[i], psiG[i], p[i]*psiG[i], rho_r[i], rho_g[i], rho_g[i]/rho_r[i]))
# distribution of bad vs w
import statistics
wbad = [w[i] for i in bad]; wall = list(w)
print('  w: bad mean=%.4e min=%.4e max=%.4e ; all mean=%.4e min=%.4e max=%.4e'
      % (sum(wbad)/max(len(wbad),1), min(wbad) if wbad else 0, max(wbad) if wbad else 0,
         sum(wall)/len(wall), min(wall), max(wall)))
print('  n cells w>1e-3:', sum(1 for x in w if x > 1e-3), ' w>0:', sum(1 for x in w if x > 0))
# are all bad cells w>0? and do all w>0 cells bad?
s_bad = set(bad)
print('  bad & w>0:', sum(1 for i in bad if w[i] > 0), ' good & w>0:', sum(1 for i in range(len(w)) if i not in s_bad and w[i] > 0))
# test hypothesis: our rho == golden rho * (1-w)/(1-w_shift)? compute implied w_use = 1 - p*psiG/rho_ours
imps = []
for i in bad[:5]:
    imps.append((i, 1 - (p[i]*psiG[i])/rho_g[i]))
print('  implied w (1 - p*psiG/our_rho) for first bad:', [('%.5e' % x[1]) for x in imps])
# check whether our rho == golden rho with w=0? 
print('  ratio our/ref at worst: %.6f' % max((rho_g[i]/rho_r[i] for i in bad if rho_r[i] > 0), default=0))

# ---- 2. initial psi_wet ----
print('### init psi_wet.c: maxAbs=%.3e' % max(abs(a-b) for a, b in zip(psi, psi_r)))
# check golden psi_wet == psiG/(1-w)?
d = max(abs(psi_r[i] - psiG[i]/(1-w[i])) for i in range(len(w)))
print('  max|golden_psi - psiG/(1-w)| = %.3e' % d)
d2 = max(abs(psi[i] - psiG[i]/(1-w[i])) for i in range(len(w)))
print('  max|our_psi    - psiG/(1-w)| = %.3e' % d2)
# where w>1e-3 compare our FD vs psiG/(1-w)
wet = [i for i in range(len(w)) if w[i] > 1e-3]
print('  wet(w>1e-3) cells:', len(wet))
if wet:
    print('  wet: max|golden - psiG/(1-w)|=%.3e  max|our - psiG/(1-w)|=%.3e'
          % (max(abs(psi_r[i] - psiG[i]/(1-w[i])) for i in wet), max(abs(psi[i] - psiG[i]/(1-w[i])) for i in wet)))
    for i in wet[:5]:
        print('  cell %6d w=%.4e psiG=%.5e golden=%.5e ours=%.5e  gasOnly=%.5e' % (i, w[i], psiG[i], psi_r[i], psi[i], psiG[i]/(1-w[i])))

# ---- 3. boundary patches ----
Ub_g = g('init_U_b'); Ub_r = r('U.b')
Us = max(abs(x) for x in Ub_r)
patch_stats('U.b', Ub_g, Ub_r, 3, Us)
aEb_g = g('init_alphaEff_b'); aEb_r = r('alphaEff.b')
patch_stats('alphaEff.b', aEb_g, aEb_r, 1, max(abs(x) for x in aEb_r))
heb_g = g('init_he_b'); heb_r = r('he.b')
patch_stats('he.b', heb_g, heb_r, 1, max(abs(x) for x in heb_r))
# ---- 4. nut.c / alphaEff.c / alphat.c bad cells: near wall? ----
nut_g = g('init_nut_c'); nut_r = r('nut.c'); y = r('y.c')
badn = [i for i in range(len(nut_r)) if abs(nut_g[i]-nut_r[i]) > 1e-6*max(abs(x) for x in nut_r)]
print('### nut.c nBad(1e-6)=%d ; y of bad: min=%.3e max=%.3e ; all y min=%.3e max=%.3e'
      % (len(badn), min((y[i] for i in badn), default=0), max((y[i] for i in badn), default=0), min(y), max(y)))
if badn:
    for i in badn[:5]:
        print('  cell %6d y=%.4e nut_ref=%.6e nut_gpu=%.6e rel=%.3e' % (i, y[i], nut_r[i], nut_g[i], (nut_g[i]-nut_r[i])/max(nut_r[i],1e-30)))