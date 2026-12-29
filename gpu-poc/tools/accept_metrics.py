#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""同口径验收门禁指标: golden 最终态 vs ours 1 步快照。
冻结口径: 同一物理时刻 t=0.0019617331, 同 final/outer 相位, 精确 dump。
注意: ref/dump_step1 里 T/p/rho/w/U/k/omega/nut/alphat 的 .c 是最初 dump
(等于 o0 初场), 不是末态; 末态必须取 refdump/case1step/0.0019617331 的
OpenFOAM 最终写盘场 + after_steam/after_turb 字段。本脚本已固定此映射。
"""
import argparse, array, json, math, os, re, sys

FIELDS = [
    # name, ours ascii, golden source ('of'=final OF dir, 'raw'=dump_step1/<file>), dim
    ("p", "p", "of", 1), ("T", "T", "of", 1), ("rho", "rho", "of", 1),
    ("w", "w", "of", 1), ("k", "k", "of", 1), ("omega", "omega", "of", 1),
    ("U", "U", "of", 3), ("he", "he", "he_after_EEqn.c", 1),
    ("psi_wet", "psi", "psi_wet_after_steam.c", 1),
    ("mu", "mu", "mu_after_steam.c", 1),
    ("nut", "nut", "of", 1), ("alpha", "alpha", "alpha_after_steam.c", 1),
    ("alphat", "alphat", "of", 1),
]

def rd_raw(path, n=None):
    a = array.array("d")
    with open(path, "rb") as f:
        a.fromfile(f, os.path.getsize(path) // 8)
    if n is not None and len(a) != n:
        raise RuntimeError(f"{path}: expected {n} doubles, got {len(a)}")
    return list(a)

def read_patches(path):
    out = []
    for ln in open(path):
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        t = ln.split()
        if len(t) >= 5:
            out.append((t[1], t[2], int(t[3]), int(t[4]), int(t[5])))
    return out

def _nums(s):
    return [float(x) for x in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", s)]

def _nonuniform(body):
    mm = re.match(r"\s*(\d+)\s*\((.*)\)\s*$", body, re.S)
    return _nums(mm.group(2)) if mm else _nums(body)

def read_of_ascii(path, ncell, nbfaces, patches):
    txt = open(path, errors="ignore").read()
    m = re.search(r"internalField\s+(nonuniform|uniform)\s+(?:List<(\w+)>\s*)?(.*?);", txt, re.S)
    if not m:
        raise RuntimeError("internalField not found: " + path)
    kind, typ, body = m.group(1), m.group(2) or "scalar", m.group(3)
    isvec = (typ == "vector")
    if kind == "uniform":
        vals = _nums(body)
        internal = (vals[:3] * ncell) if isvec else ([vals[0]] * ncell)
    else:
        internal = _nonuniform(body)
    exp = (3 if isvec else 1) * ncell
    if len(internal) < exp:
        raise RuntimeError(f"{path}: internal len {len(internal)} < {exp}")
    internal = internal[:exp]
    bm = re.search(r"boundaryField\s*\{(.*)\}", txt, re.S)
    if not bm:
        raise RuntimeError("boundaryField not found: " + path)
    blocks = {}
    for mm in re.finditer(r"(?m)^\s*(\w+)\s*\{\s*(.*?)\n\s*\}", bm.group(1), re.S):
        blocks[mm.group(1)] = mm.group(2)
    bchars = []
    for name, typ2, sf, nf, nint in patches:
        blk = blocks.get(name)
        vals = []
        if blk is not None:
            vm = re.search(r"value\s+(nonuniform|uniform)\s+(?:List<\w+>\s*)?(.*?);", blk, re.S)
            if vm:
                vkind, vbody = vm.group(1), vm.group(2)
                need = (3 if isvec else 1) * nf
                nums = _nums(vbody) if vkind == "uniform" else _nonuniform(vbody)
                if vkind == "uniform":
                    vals = (nums[:3] * nf) if isvec else ([nums[0]] * nf)
                else:
                    vals = nums[:need] + [0.0] * max(0, need - len(nums))
        need = (3 if isvec else 1) * nf
        if len(vals) < need:
            vals += [0.0] * (need - len(vals))
        bchars.extend(vals[:need])
    needb = (3 if isvec else 1) * nbfaces
    if len(bchars) < needb:
        bchars += [0.0] * (needb - len(bchars))
    return internal, bchars[:needb], isvec

def pct(sv, q):
    n = len(sv)
    if n == 0: return 0.0
    if n == 1: return sv[0]
    x = (n - 1) * q / 100.0
    lo = int(math.floor(x)); hi = min(lo + 1, n - 1); w = x - lo
    return sv[lo] * (1 - w) + sv[hi] * w

def cell_mags(v, isvec):
    if not isvec: return list(v)
    return [math.sqrt(v[3*i]**2 + v[3*i+1]**2 + v[3*i+2]**2) for i in range(len(v)//3)]

def field_metrics(g, o, isvec, mask):
    n = len(g) // (3 if isvec else 1)
    gm, om = cell_mags(g, isvec), cell_mags(o, isvec)
    absd, rel = [], []
    for i in range(n):
        if isvec:
            d = math.sqrt(sum((o[3*i+k]-g[3*i+k])**2 for k in range(3)))
        else:
            d = abs(o[i] - g[i])
        absd.append(d); rel.append(d / max(gm[i], 1e-30))
    idx = [i for i in range(n) if not mask[i]]
    if not idx: return {}
    relL2 = math.sqrt(sum(absd[i]**2 for i in idx) / max(sum(gm[i]**2 for i in idx), 1e-300))
    rels = sorted(rel[i] for i in idx); abss = sorted(absd[i] for i in idx)
    imax = max(idx, key=lambda i: rel[i]); iabs = max(idx, key=lambda i: absd[i])
    return {"relL2": relL2, "p50": pct(rels, 50), "p95": pct(rels, 95), "p99": pct(rels, 99),
            "maxRel": rel[imax], "maxRelCell": imax, "maxAbs": absd[iabs], "maxAbsCell": iabs}

def bistable_from_probe(op, gp, wg, wo):
    ow, gw = [], []
    for k in range(4):
        p = os.path.join(op, f"o{k}_wEqn_w_c.bin")
        if os.path.exists(p): ow.append(rd_raw(p, len(wg)))
    for k in range(1, 5):
        p = os.path.join(gp, f"o{k}_w_after_cond.c")
        if os.path.exists(p): gw.append(rd_raw(p, len(wg)))
    if not ow or not gw:
        raise RuntimeError("outer w dumps unavailable; pass --bistable-list")
    cells = []
    for i in range(len(wg)):
        so = [x[i] for x in ow] + [wo[i]]
        sg = [x[i] for x in gw] + [wg[i]]
        cross = (min(so) < 1e-3 < max(so)) or (min(sg) < 1e-3 < max(sg))
        near = abs(wg[i]-1e-3) < 1e-4 or abs(wo[i]-1e-3) < 1e-4
        opp = (wg[i]-1e-3) * (wo[i]-1e-3) < 0.0
        switch = False
        for arr in (so, sg):
            lo, hi = min(arr), max(arr)
            if hi > 0.02 and (hi - lo) > 0.005 and hi / max(lo, 1e-12) > 1.2:
                switch = True
        if cross or near or opp or switch:
            cells.append(i)
    return cells

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden-final", default="refdump/case1step/0.0019617331")
    ap.add_argument("--golden-dump", default="ref/dump_step1")
    ap.add_argument("--ours", required=True)
    ap.add_argument("--ours-probe", required=True)
    ap.add_argument("--gold-probe", default="ref/dump_perouter")
    ap.add_argument("--bistable-list", default=None)
    ap.add_argument("--write-bistable", default=None)
    ap.add_argument("--dt", type=float, default=1e-7)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-md", default=None)
    ap.add_argument("--compare-json", default=None)
    args = ap.parse_args()
    GF, GD, O, P = args.golden_final, args.golden_dump, args.ours, args.ours_probe
    patches = read_patches(os.path.join(GD, "patches.txt"))
    V = rd_raw(os.path.join(GD, "V.c")); ncell = len(V); Vt = sum(V)
    nbf = sum(p[3] for p in patches); nint = patches[0][4]
    gfields, ofields = {}, {}
    for gname, oname, src, dim in FIELDS:
        if src == "of":
            g, _, _ = read_of_ascii(os.path.join(GF, gname), ncell, nbf, patches)
        else:
            g = rd_raw(os.path.join(GD, src), ncell * dim)
        gfields[gname] = g
        if not os.path.exists(os.path.join(O, oname)):
            print("WARN missing ours field", oname, file=sys.stderr); ofields[gname] = None; continue
        o, _, _ = read_of_ascii(os.path.join(O, oname), ncell, nbf, patches)
        ofields[gname] = o
    wg, wo = gfields["w"], ofields["w"]
    if args.bistable_list:
        bl = [int(l.split()[0]) for l in open(args.bistable_list) if l.strip() and not l.startswith("#")]
    else:
        bl = bistable_from_probe(P, args.gold_probe, wg, wo)
    bset = set(bl); mask = [i in bset for i in range(ncell)]
    if args.write_bistable:
        with open(args.write_bistable, "w") as f:
            f.write("# cells excluded from main stats: w crosses 1e-3 / near 1e-3 / final opposite side / outer jump (>20%, range>0.005, max>0.02)\n")
            f.write("# idx w_gold w_ours\n")
            for i in sorted(bset): f.write(f"{i} {wg[i]:.9g} {wo[i]:.9g}\n")
    main_metrics = {}
    for gname, oname, src, dim in FIELDS:
        if ofields[gname] is not None:
            main_metrics[gname] = field_metrics(gfields[gname], ofields[gname], dim == 3, mask)
    thr_metrics = {}
    for gname, oname, src, dim in FIELDS:
        if ofields[gname] is None: continue
        g, o = gfields[gname], ofields[gname]
        gm = cell_mags(g, dim == 3)
        rels, abss = [], []
        for i in bl:
            if dim == 3:
                d = math.sqrt(sum((o[3*i+k]-g[3*i+k])**2 for k in range(3)))
            else:
                d = abs(o[i]-g[i])
            rels.append(d / max(gm[i], 1e-30)); abss.append(d)
        rels.sort(); abss.sort()
        thr_metrics[gname] = {"n": len(bl), "p95_rel": pct(rels, 95), "p99_rel": pct(rels, 99),
                              "p95_abs": pct(abss, 95), "p99_abs": pct(abss, 99),
                              "max_rel": rels[-1] if rels else 0.0, "max_abs": abss[-1] if abss else 0.0}
    def branch(w):
        wet = [i for i in range(ncell) if w[i] >= 1e-3]
        dry = [i for i in range(ncell) if w[i] < 1e-3]
        return {"wet_cells": len(wet), "dry_cells": len(dry), "wet_vol_frac": sum(V[i] for i in wet)/Vt,
                "dry_vol_frac": sum(V[i] for i in dry)/Vt}
    g_br, o_br = branch(wg), branch(wo)
    mismatch = [i for i in range(ncell) if (wg[i] >= 1e-3) != (wo[i] >= 1e-3)]
    br_mis = {"cells": len(mismatch), "vol_frac": sum(V[i] for i in mismatch)/Vt,
              "nonbist_cells": sum(1 for i in mismatch if not mask[i]),
              "bist_cells": sum(1 for i in mismatch if mask[i])}
    g_mass = sum(gfields["rho"][i]*V[i] for i in range(ncell)); o_mass = sum(ofields["rho"][i]*V[i] for i in range(ncell))
    g_cond = sum(wg[i]*gfields["rho"][i]*V[i] for i in range(ncell)); o_cond = sum(wo[i]*ofields["rho"][i]*V[i] for i in range(ncell))
    def flux_residual(rho_i, he_i, U_i, rho_f, he_f, U_f, phi_b, he_b, U_b):
        Mi = sum(rho_i[i]*V[i] for i in range(ncell)); Mf = sum(rho_f[i]*V[i] for i in range(ncell))
        m_res = (Mf-Mi) + args.dt*sum(phi_b)
        Ei = sum(rho_i[i]*(he_i[i] + 0.5*(U_i[3*i]**2+U_i[3*i+1]**2+U_i[3*i+2]**2))*V[i] for i in range(ncell))
        Ef = sum(rho_f[i]*(he_f[i] + 0.5*(U_f[3*i]**2+U_f[3*i+1]**2+U_f[3*i+2]**2))*V[i] for i in range(ncell))
        eflux = sum(phi_b[b]*(he_b[b] + 0.5*(U_b[3*b]**2+U_b[3*b+1]**2+U_b[3*b+2]**2)) for b in range(len(phi_b)))
        e_res = (Ef-Ei) + args.dt*eflux
        return {"mass_initial": Mi, "mass_final": Mf, "mass_residual": m_res,
                "mass_residual_rel": abs(m_res)/max(abs(Mi), 1e-30),
                "energy_initial": Ei, "energy_final": Ef, "energy_residual": e_res,
                "energy_residual_rel": abs(e_res)/max(abs(Ei), 1e-30)}
    # golden final boundary phi/he/U
    gphi_i, gphi_b, _ = read_of_ascii(os.path.join(GF, "phi"), nint, nbf, patches)
    _, gU_b, _ = read_of_ascii(os.path.join(GF, "U"), ncell, nbf, patches)
    ghe_b = rd_raw(os.path.join(GD, "he_after_EEqn.b"), nbf)
    g_res = flux_residual(rd_raw(os.path.join(args.gold_probe, "o0_rho.c"), ncell),
                          rd_raw(os.path.join(args.gold_probe, "o0_he.c"), ncell),
                          rd_raw(os.path.join(args.gold_probe, "o0_U.c"), 3*ncell),
                          gfields["rho"], gfields["he"], gfields["U"], gphi_b, ghe_b, gU_b)
    # ours initial + final boundary
    o_phi_i, o_phi_b, _ = read_of_ascii(os.path.join(O, "phi"), nint, nbf, patches)
    _, o_he_b, _ = read_of_ascii(os.path.join(O, "he"), ncell, nbf, patches)
    _, o_U_b, _ = read_of_ascii(os.path.join(O, "U"), ncell, nbf, patches)
    o_res = flux_residual(rd_raw(os.path.join(P, "init_rho_c.bin"), ncell),
                          rd_raw(os.path.join(P, "init_he_c.bin"), ncell),
                          rd_raw(os.path.join(P, "init_U_c.bin"), 3*ncell),
                          ofields["rho"], ofields["he"], ofields["U"], o_phi_b, o_he_b, o_U_b)
    out = {
        "meta": {"golden_final": GF, "golden_dump": GD, "ours": O, "t": 0.0019617331, "dt": args.dt,
                 "nCells": ncell, "nBistable": len(bl), "bistableCells": sorted(bset),
                 "golden_field_map": {gname: src for gname, _, src, _ in FIELDS},
                 "note": "golden final = refdump/case1step/<t> OpenFOAM fields + after_steam/after_EEqn dumps; ref/dump_step1 primary .c are initial (o0) and must not be used as final."},
        "main": main_metrics, "threshold": thr_metrics,
        "branch": {"golden": g_br, "ours": o_br, "mismatch": br_mis},
        "integral": {"golden_mass": g_mass, "ours_mass": o_mass,
                     "mass_rel_diff": abs(o_mass-g_mass)/max(abs(g_mass), 1e-30),
                     "golden_cond": g_cond, "ours_cond": o_cond,
                     "cond_rel_diff": abs(o_cond-g_cond)/max(abs(g_cond), 1e-30)},
        "conservation": {"golden": g_res, "ours": o_res},
    }
    if args.out_json:
        json.dump(out, open(args.out_json, "w"), indent=2)
    lines = []
    lines.append(f"## 主统计（剔除 {len(bl)} 个阈值/跳变格，体积 {sum(V[i] for i in bset)/Vt*100:.4f}%）")
    lines.append("| field | relL2 | p50 | p95 | p99 | maxRel | maxAbs | maxRel@cell | maxAbs@cell |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for gname, _, _, _ in FIELDS:
        m = main_metrics.get(gname)
        if not m: continue
        lines.append(f"| {gname} | {m['relL2']:.4e} | {m['p50']:.3e} | {m['p95']:.3e} | {m['p99']:.3e} | {m['maxRel']:.3e} | {m['maxAbs']:.3e} | {m['maxRelCell']} | {m['maxAbsCell']} |")
    if args.compare_json and os.path.exists(args.compare_json):
        old = json.load(open(args.compare_json))
        lines.append("\n## 相对上一版变化（relL2）")
        lines.append("| field | 上一版 | 当前 | 变化% | 结论 |")
        lines.append("|---|---:|---:|---:|---|")
        for gname, _, _, _ in FIELDS:
            if gname in old.get("main", {}) and gname in main_metrics:
                a = old["main"][gname]["relL2"]; b = main_metrics[gname]["relL2"]
                d = (b-a)/max(a, 1e-300)*100
                tag = "改善" if d < -1.0 else ("回退" if d > 1.0 else "基本不变")
                lines.append(f"| {gname} | {a:.4e} | {b:.4e} | {d:+.2f}% | {tag} |")
    lines.append(f"\n## 阈值/跳变格单独统计（n={len(bl)}，体积 {sum(V[i] for i in bset)/Vt*100:.4f}%）")
    lines.append("ids 见 `--write-bistable` 文件；规则: 跨 w=1e-3 / 终态异侧 / near 1e-3 / outer w 跳变(>20%, 范围>0.005, 最大>0.02)。")
    lines.append("| field | p95_rel | p99_rel | p95_abs | p99_abs | max_rel | max_abs |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for gname, _, _, _ in FIELDS:
        t = thr_metrics.get(gname)
        if not t: continue
        lines.append(f"| {gname} | {t['p95_rel']:.3e} | {t['p99_rel']:.3e} | {t['p95_abs']:.3e} | {t['p99_abs']:.3e} | {t['max_rel']:.3e} | {t['max_abs']:.3e} |")
    lines.append("\n## 客观量")
    lines.append(f"- wet cells: golden {g_br['wet_cells']} ({g_br['wet_vol_frac']*100:.4f}% vol), ours {o_br['wet_cells']} ({o_br['wet_vol_frac']*100:.4f}% vol); branch mismatch {br_mis['cells']} cells ({br_mis['vol_frac']*100:.4f}% vol; nonbist {br_mis['nonbist_cells']}, bist {br_mis['bist_cells']})")
    lines.append(f"- condensation integral sum(w*rho*V): golden {g_cond:.8e}, ours {o_cond:.8e}, relDiff {out['integral']['cond_rel_diff']:.3e}")
    lines.append(f"- mass integral sum(rho*V): golden {g_mass:.8e}, ours {o_mass:.8e}, relDiff {out['integral']['mass_rel_diff']:.3e}")
    lines.append(f"- mass balance residual_rel: golden {g_res['mass_residual_rel']:.3e}, ours {o_res['mass_residual_rel']:.3e}")
    lines.append(f"- energy balance residual_rel: golden {g_res['energy_residual_rel']:.3e}, ours {o_res['energy_residual_rel']:.3e}")
    md = "\n".join(lines)
    print(md)
    if args.out_md:
        open(args.out_md, "w").write(md + "\n")

if __name__ == "__main__":
    main()
