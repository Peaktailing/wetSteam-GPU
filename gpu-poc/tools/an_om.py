import sys, math
from array import array

d = sys.argv[1] if len(sys.argv) > 1 else "/home/hpcuser/ws/wsGpu/results/turbdbg/"


def rd(nm, typ="d"):
    a = array(typ)
    with open(d + nm + ".bin", "rb") as f:
        a.fromfile(f, int(f.seek(0, 2) or 0) // 0) if False else None
    import os
    sz = os.path.getsize(d + nm + ".bin")
    a = array(typ)
    with open(d + nm + ".bin", "rb") as f:
        a.frombytes(f.read(sz))
    return a


diag = rd("om_diag"); src = rd("om_source"); psi = rd("om_psi0")
up = rd("om_upper"); lo = rd("om_lower")
own = rd("owner", "i"); nb = rd("neighbour", "i")
n = len(diag); nf = len(up)
print("n", n, nf)
print("diag [%.3e, %.3e] src [%.3e, %.3e] psi [%.3e, %.3e] up [%.3e, %.3e] lo [%.3e, %.3e]" % (
    min(diag), max(diag), min(src), max(src), min(psi), max(psi), min(up), max(up), min(lo), max(lo)))
offabs = [0.0] * n
for f in range(nf):
    offabs[own[f]] += abs(up[f]); offabs[nb[f]] += abs(lo[f])
r = list(src)
for i in range(n):
    r[i] -= diag[i] * psi[i]
for f in range(nf):
    r[own[f]] -= up[f] * psi[nb[f]]
    r[nb[f]] -= lo[f] * psi[own[f]]
print("init res norm %.4e max %.4e (at %d)" % (math.sqrt(sum(v * v for v in r)), max(abs(v) for v in r), max(range(n), key=lambda i: abs(r[i]))))
rat = [(offabs[i] / diag[i], i) for i in range(n)]
bad = [x for x in rat if x[0] > 1.0]
bad.sort(reverse=True)
print("non-DD cells:", len(bad), "max ratio %.3e" % bad[0][0])
for rt, i in bad[:5]:
    print("  cell %d ratio %.3e diag %.3e src %.3e psi %.3e offabs %.3e" % (i, rt, diag[i], src[i], psi[i], offabs[i]))
top = sorted(range(n), key=lambda i: -abs(psi[i]))[:5]
for i in top:
    print("psi top %d: %.3e diag %.3e src %.3e offabs %.3e" % (i, psi[i], diag[i], src[i], offabs[i]))
top = sorted(range(n), key=lambda i: -abs(r[i]))[:5]
for i in top:
    print("res top %d: %.3e diag %.3e src %.3e offabs %.3e psi %.3e" % (i, r[i], diag[i], src[i], offabs[i], psi[i]))
sd = sorted(diag); so = sorted(offabs)
for q in (0, 0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 1):
    print("q%.3f diag %.3e offabs %.3e" % (q, sd[min(n - 1, int(q * n))], so[min(n - 1, int(q * n))]))

# damped Jacobi trajectory
om = 0.7
p = list(psi)
for k in range(12):
    s = list(src)
    for f in range(nf):
        s[own[f]] -= up[f] * p[nb[f]]
        s[nb[f]] -= lo[f] * p[own[f]]
    pn = [(1 - om) * p[i] + om * s[i] / diag[i] for i in range(n)]
    rr = list(src)
    for i in range(n):
        rr[i] -= diag[i] * pn[i]
    for f in range(nf):
        rr[own[f]] -= up[f] * pn[nb[f]]
        rr[nb[f]] -= lo[f] * pn[own[f]]
    print("jac it %d |r|=%.4e pmax=%.4e" % (k + 1, math.sqrt(sum(v * v for v in rr)), max(abs(v) for v in pn)))
    p = pn
    if not all(map(math.isfinite, p)):
        break