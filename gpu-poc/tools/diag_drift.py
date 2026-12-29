#!/usr/bin/env python3
# 逐 outer 漂移诊断（纯 python3，无 numpy）。
# 用法: python3 tools/diag_drift.py [pocdir] [golddir]
#   pocdir : 含 po0..po3_{p_c,p_b,phi_f,psi_c,psiG_c,rho_c,rhoG_c,he_c,T_c,w_c,
#            tsat_c,Cp_c,Lf_c}.bin 的探针目录（每步最后一版覆盖）
#   golddir: ref/dump_step1  golden 裸 double 场
#
# 输出:
#   1) po3(末 outer) 各场 vs golden 的 maxAbs/maxRel/worst cell
#   2) 跟踪单元 1696/4920/1519 的 po0..po3 轨迹 vs golden
#   3) 1696 Wilson weq 分解: weq = w + (1-w)*Cp*(Tsat-T)/L, wCrit=0.03
#   4) rho/psi 一致性: rho - rhoG/(1-w), psi - psiG/(1-w)
import sys, os, array, math

pocdir = sys.argv[1] if len(sys.argv) > 1 else "results/probe2_new3"
gold   = sys.argv[2] if len(sys.argv) > 2 else "ref/dump_step1"
TRACK  = [1696, 4920, 1519, 4914, 4912]
WCrit  = 0.03
NOUT   = 4

def load(p):
    a = array.array('d')
    if not os.path.exists(p):
        return None
    with open(p, 'rb') as f:
        a.fromfile(f, os.path.getsize(p)//8)
    return a

def g(name):
    return load(os.path.join(gold, name))

def po(ko, fld):
    return load(os.path.join(pocdir, "po%d_%s.bin" % (ko, fld)))

def cmp(a, b):
    if a is None or b is None:
        return None
    n = min(len(a), len(b)); ma=0.0; mr=0.0; ia=-1; bad=0
    for i in range(n):
        x=a[i]; y=b[i]
        if x!=x: bad+=1; continue
        d=abs(x-y); r=d/(abs(y)+1e-300)
        if d>ma: ma=d; ia=i
        if r>mr: mr=r
        if d>1e-6*abs(y)+1e-12: bad+=1
    return ma, mr, ia, bad

# ---- 1) po3 vs golden ----
gold_map = [
    ("T_c",   "T_after_steam.c"),
    ("p_c",   "p.c"),
    ("rho_c", "rho_after_steam.c"),
    ("psi_c", "psi_wet_after_steam.c"),
    ("he_c",  "he_after_EEqn.c"),
    ("w_c",   "w_after_cond.c"),
]
print("=== po3 vs golden (%s) ===" % pocdir)
for fld, gn in gold_map:
    a = po(NOUT-1, fld); b = g(gn)
    r = cmp(a, b)
    if r is None:
        print("  %-8s MISSING (ours=%s gold=%s)" % (fld, a is not None, b is not None))
        continue
    ma, mr, ia, bad = r
    print("  %-8s maxAbs=%.4e maxRel=%.4f bad=%d worst=%d" % (fld, ma, mr, bad, ia))

# ---- 2) tracked-cell trajectory ----
print("\n=== tracked cell trajectory (po0..po3) vs gold ===")
fields = ["p_c", "rho_c", "rhoG_c", "psi_c", "psiG_c", "he_c", "T_c", "w_c", "tsat_c", "Cp_c", "Lf_c"]
gold_for = {"T_c":"T_after_steam.c","p_c":"p.c","rho_c":"rho_after_steam.c",
            "psi_c":"psi_wet_after_steam.c","he_c":"he_after_EEqn.c","w_c":"w_after_cond.c"}
for c in TRACK:
    print("--- cell %d ---" % c)
    for fld in fields:
        seq = []
        for ko in range(NOUT):
            v = po(ko, fld)
            seq.append("%.4g" % v[c] if v is not None and c < len(v) else "-")
        gv = g(gold_for[fld]) if fld in gold_for else None
        gs = ("gold=%.4g" % gv[c]) if gv is not None and c < len(gv) else ""
        print("  %-9s po=[%s] %s" % (fld, " ".join(seq), gs))

# ---- 3) Wilson weq decomposition at 1696 ----
print("\n=== Wilson weq decomposition (wCrit=%.3f) ===" % WCrit)
for c in TRACK:
    T = po(NOUT-1, "T_c"); Ts = po(NOUT-1, "tsat_c"); Cp = po(NOUT-1, "Cp_c")
    L = po(NOUT-1, "Lf_c"); w = po(NOUT-1, "w_c")
    if None in (T, Ts, Cp, L, w) or c >= len(w):
        print("  cell %d: snapshot missing" % c); continue
    weq = w[c] + (1-w[c])*Cp[c]*(Ts[c]-T[c])/L[c] if abs(L[c])>1e-30 else float('nan')
    print("  cell %d: w=%.4g T=%.3f Tsat=%.3f Cp=%.4g L=%.4g | weq=%.4g  %s" %
          (c, w[c], T[c], Ts[c], Cp[c], L[c], weq,
           "TRIGGER(weq>wCrit)" if weq > WCrit else "no trigger"))

# ---- 4) rho/psi consistency at po3 ----
print("\n=== rho = rhoG/(1-w) ; psi fallback psiG/(1-w) consistency (po3) ===")
rho = po(NOUT-1, "rho_c"); rhoG = po(NOUT-1, "rhoG_c"); w = po(NOUT-1, "w_c")
psi = po(NOUT-1, "psi_c"); psiG = po(NOUT-1, "psiG_c")
if rho is not None and rhoG is not None and w is not None:
    n=len(rho); mrho=0; imr=-1
    for i in range(n):
        pred = rhoG[i]/(1.0-w[i])
        d=abs(rho[i]-pred)
        if d>mrho: mrho=d; imr=i
    print("  rho-rhoG/(1-w) maxAbs=%.4e worst=%d" % (mrho, imr))
if psi is not None and psiG is not None and w is not None:
    n=len(psi); mp=0; imp=-1
    for i in range(n):
        pred = psiG[i]/(1.0-w[i])
        d=abs(psi[i]-pred)
        if d>mp: mp=d; imp=i
    print("  psi-psiG/(1-w) maxAbs=%.4e worst=%d" % (mp, imp))

# ---- 5) continuity: gSum(div phi) per outer (phi not div; here just phi range) ----
print("\n=== phi range per outer ===")
for ko in range(NOUT):
    ph = po(ko, "phi_f")
    if ph is None: continue
    print("  po%d phi min=%.4g max=%.4g" % (ko, min(ph), max(ph)))
