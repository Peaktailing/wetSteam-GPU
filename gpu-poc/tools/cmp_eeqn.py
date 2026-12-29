#!/usr/bin/env python3
import sys, os, array
def load(p):
    a=array.array('d')
    with open(p,'rb') as f: a.fromfile(f, os.path.getsize(p)//8)
    return a
pairs=[("init_alphaEff_c.bin","o0_alphaEff.c"),("init_alphaEff_b.bin","o0_alphaEff.b"),
       ("o0_EEqn_diag.bin","o1_EEqn.diag"),("o0_EEqn_pre_diag.bin","o1_EEqn.diag"),
       ("o0_EEqn_source.bin","o1_EEqn.source"),("o0_EEqn_pre_source.bin","o1_EEqn.source"),
       ("o0_EEqn_upper.bin","o1_EEqn.upper"),("o0_EEqn_lower.bin","o1_EEqn.lower"),
       ("o0_EEqn_he_c.bin","o1_he_after_EEqn.c"),("o0_EEqn_he_b.bin","o1_he_after_EEqn.b")]
prd=sys.argv[1] if len(sys.argv)>1 else "results/probe2"
gld=sys.argv[2] if len(sys.argv)>2 else "ref/dump_perouter"
for g,r in pairs:
    pg=os.path.join(prd,g); pr=os.path.join(gld,r)
    if not os.path.exists(pg) or not os.path.exists(pr): print("MISSING",g,r); continue
    a=load(pg); b=load(pr); n=min(len(a),len(b))
    ma=0; mr=0; bad=0; ia=-1; amn=1e300; amx=-1e300; bmn=1e300; bmx=-1e300
    for i in range(n):
        x=a[i]; y=b[i]
        if x!=x: bad+=1; continue
        amn=min(amn,x); amx=max(amx,x); bmn=min(bmn,y); bmx=max(bmx,y)
        d=abs(x-y); rl=d/(abs(y)+1e-300)
        if d>ma: ma=d; ia=i
        if rl>mr: mr=rl
        if d>1e-6*abs(y)+1e-12: bad+=1
    print("%-22s vs %-18s n=%d maxAbs=%.3e maxRel=%.3e bad=%d worst=%d gpu=[%.3e,%.3e] ref=[%.3e,%.3e]"%(g,r,n,ma,mr,bad,ia,amn,amx,bmn,bmx))

for fn in ["o0_Es_ddt.bin","o0_Es_div.bin","o0_Es_K1.bin","o0_Es_tmpN.bin","o0_Es_tmpN2.bin","o0_Es_ddtdivK.bin","o0_Es_lap.bin","o0_EEqn_pre_source.bin","o0_EEqn_source.bin","o0_EEqn_pre_diag.bin"]:
    p=os.path.join(prd,fn)
    if os.path.exists(p):
        a=load(p); vals=[a[7840],a[0],a[2503]]
        print(fn, "min=%.3e max=%.3e"%(min(a),max(a)), "at7840,0,2503=", ["%.3e"%v for v in vals])
# implied EEqn post-relax source from golden diag*he? print he_init cells
for fn in ["o0_EEqn_he_c.bin","o0_he.c"]:
    pass

a=load(os.path.join(prd,"init_he_b.bin")); b=load(os.path.join(gld,"o0_he.b"))
ma=0; ia=0
for i in range(min(len(a),len(b))):
    d=abs(a[i]-b[i])
    if d>ma: ma=d; ia=i
print("init_he_b vs o0_he.b maxAbs=%.3e worst=%d gpu=[%.3e,%.3e] ref=[%.3e,%.3e]"%(ma,ia,min(a),max(a),min(b),max(b)))

for fn in ["o0_Es_K_c.bin","o0_Es_KF.bin","o0_Es_phiF.bin"]:
    p=os.path.join(prd,fn)
    if os.path.exists(p):
        a=load(p); mi=min(range(len(a)), key=lambda i:a[i]); ma=max(range(len(a)), key=lambda i:a[i])
        print(fn,"min %.3e@%d max %.3e@%d at7840=%s"%(a[mi],mi,a[ma],ma,("%.3e"%a[7840]) if len(a)>7840 else "-"))
