#!/usr/bin/env python3
# Compare GPU PoC final dump (results/poc) against OpenFOAM-7 golden dump_step1.
# Pure python (server python3.9 has no numpy). Usage: python3 tools/cmp_golden.py [pocdir] [golddir]
import sys, os, array

pocdir = sys.argv[1] if len(sys.argv) > 1 else "results/poc"
gold   = sys.argv[2] if len(sys.argv) > 2 else "ref/dump_step1"

def load(p):
    a = array.array('d')
    with open(p, 'rb') as f:
        a.fromfile(f, os.path.getsize(p)//8)
    return a

def rng(b):
    mn=1e300; mx=-1e300; n=0
    for v in b:
        if v!=v: continue
        if v<mn: mn=v
        if v>mx: mx=v
        n+=1
    return mn, mx

def cmp(o, g):
    a = load(os.path.join(pocdir, o)); b = load(os.path.join(gold, g))
    if len(a) != len(b):
        print("%-12s vs %-26s SIZE MISMATCH ours=%d gold=%d" % (o, g, len(a), len(b))); return
    nan = 0; mn=1e300; mx=-1e300; mad=0.0; mrd=0.0
    for i in range(len(a)):
        x=a[i]; y=b[i]
        if x!=x: nan+=1; continue
        if x<mn: mn=x
        if x>mx: mx=x
        d=abs(x-y)
        if d>mad: mad=d
        r=d/max(abs(y),1e-12)
        if r>mrd: mrd=r
    gm, gx = rng(b)
    print("%-12s vs %-26s nan=%-5d ours=[%.4g, %.4g] gold=[%.4g, %.4g] maxAbs=%.4g maxRel=%.4g" %
          (o, g, nan, mn, mx, gm, gx, mad, mrd))

pairs = [
 ("T_c.bin",   "T_after_steam.c"),
 ("T_c.bin",   "T.c"),
 ("p_c.bin",   "p.c"),
 ("rho_c.bin", "pEqn_c8_n1_rho.c"),
 ("rho_c.bin", "rho.c"),
 ("psi_c.bin", "psi_wet_after_steam.c"),
 ("psi_c.bin", "psi_wet.c"),
 ("he_c.bin",  "he_after_EEqn.c"),
 ("he_c.bin",  "he.c"),
 ("alpha_c.bin","alpha_after_steam.c"),
 ("mu_c.bin",  "mu_after_steam.c"),
 ("w_c.bin",   "w_after_cond.c"),
 ("w_c.bin",   "w.c"),
 ("k_c.bin",   "k_after_turb.c"),
 ("k_c.bin",   "k.c"),
 ("om_c.bin",  "omega_after_turb.c"),
 ("om_c.bin",  "omega.c"),
 ("U_c.bin",   "pEqn_c8_n1_U.c"),
 ("U_c.bin",   "U_after_UEqn.c"),
 ("U_c.bin",   "U.c"),
]
have = set(os.listdir(gold))
for o, g in pairs:
    if os.path.exists(os.path.join(pocdir, o)) and g in have:
        cmp(o, g)
print("--- golden candidate names containing final/c8/last/end ---")
for f in sorted(have):
    if any(k in f for k in ("final", "last", "c8", "_end")): print("  ", f)