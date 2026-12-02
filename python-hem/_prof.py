import sys
import numpy as np

f = sys.argv[1]
D = np.load(f)
C, r, rho, p, T = D["C"], D["r"], D["rho"], D["p"], D["T"]
U = D["U"]
um = np.sqrt((U ** 2).sum(1))
x = C[:, 0]
print("cells %d  t=%.3e" % (x.size, D["t"] if "t" in D else float("nan")))
print("|u| max=%.1f  p=%.0f..%.0f  rho=%.4f..%.4f  T=%.1f..%.1f"
      % (um.max(), p.min(), p.max(), rho.min(), rho.max(), T.min(), T.max()))

k = np.argsort(um)[-8:]
print("\n-- |u| 最大的 8 个单元 --")
for i in k[::-1]:
    print("  x=%.5f r=%.5f |u|=%.0f ux=%.0f ur=%.0f p=%.0f rho=%.3f T=%.1f"
          % (x[i], r[i], um[i], U[i, 0], U[i, 1], p[i], rho[i], T[i]))

print("\n-- 轴向剖面（取近壁那一行 r 在 0.6R..0.95R）--")
for xv in np.unique(np.round(x, 4))[::2]:
    sel = np.abs(np.round(x, 4) - xv) < 1e-9
    if sel.sum() == 0:
        continue
    rr = r[sel]
    if rr.max() <= 0:
        continue
    j = np.argmax(np.where(rr > 0.55 * rr.max(), rr, -1))
    idx = np.where(sel)[0][j]
    print("  x=%.4f r=%.5f |u|=%.0f p=%.0f rho=%.3f T=%.1f"
          % (x[idx], r[idx], um[idx], p[idx], rho[idx], T[idx]))
