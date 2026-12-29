#!/usr/bin/env python3
"""walldist_check.py -- meshWave 壁面距离离线复核（任务①诊断脚本，供服务器端运行）。

用途
----
复现 src/turb.cu :: wallDistY() 的两阶段 FaceCellWave（face-centre origin + 邻点壁面
校正），并独立计算"壁面多边形精确最近点距离"作为参考，逐格区分 69 个 ~1e-4 量级 y
偏差属于哪一类：
  A. cyclic 对面 wave 缺传（候选壁面只经 cyclic 片可达，本地 BFS 未跨片）
  B. face-centre / fan 三角投影近似（精确最近点在棱/顶点，face-centre -origin 偏大）
  C. plane 法向校正阶段口径偏差
  D. 队列序 / propagationTol tie（同距离两邻壁，origin 选中面不同）

输入两种来源（可混用）：
  --mesh <polyMesh 目录>   读 points/faces/owner/neighbour/boundary，可算多边形精确距离
  --dump <ctx dump 目录>   读 g_cellC/g_cf/g_sf/g_magSf/b_bndPatch/b_bndFaceCell/
                           owner/neighbour（TURB_DUMP_CTX 产物），仅算面心/法向距离

golden / ours y 为 array('d') 二进制（与本地 dump 同口径）；也可直接给 OF 文本
volScalarField（脚本自动识别头部 nonuniform/uniform）。

示例
----
python3 tools/walldist_check.py --mesh case/constant/polyMesh \\
        --gold results/ref/o4_y.c.bin --ours results/probe/o3_y.c.bin \\
        --cells 3520,5763,5764,1517,1714,15290
"""
import sys, os, math, argparse
from array import array


# --------------------------------------------------------------------------
# 二进制 / OF 场读取
# --------------------------------------------------------------------------
def rd_bin(path, typ="d"):
    a = array(typ)
    with open(path, "rb") as f:
        a.frombytes(f.read(os.path.getsize(path)))
    return a


def read_of_field(path):
    """读 OF 文本/二进制 volScalarField，返回 list[float]。头部识别 nonuniform。"""
    with open(path, "rb") as f:
        raw = f.read()
    if b"nonuniform" not in raw[:4096].replace(b" ", b""):
        raise ValueError("uniform 字段不支持离线解析：%s" % path)
    txt = raw.decode("utf-8", "replace")
    # 定位最后一个 "(" 之后的数值块（labels 之后）
    tail = txt[txt.rfind("internalField"):]
    # 抓 nonuniform List<scalar>  N  ( ... )
    import re
    m = re.search(r"nonuniform\s*List<scalar>\s*\n?\s*(\d+)\s*\((.*?)\)", tail, re.S)
    if not m:
        raise ValueError("未能解析 internalField：%s" % path)
    n = int(m.group(1))
    vals = [float(x) for x in m.group(2).split()]
    if len(vals) != n:
        raise ValueError("数值个数不符 %d vs %d: %s" % (len(vals), n, path))
    return vals


def load_field(path):
    if path is None:
        return None
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path, "rb") as f:
        head = f.read(64)
    if head[:2] in (b"",) or head[:1] == b"\x00" or head[:1].isdigit():
        return list(rd_bin(path))
    try:
        return read_of_field(path)
    except Exception:
        return list(rd_bin(path))


# --------------------------------------------------------------------------
# polyMesh 解析（stdlib，仿 meshio.cpp token 口径）
# --------------------------------------------------------------------------
def _tokens(text):
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if c.isspace() or c == ";":
            i += 1; continue
        if c == "#":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if c in "(){}":
            out.append(c); i += 1; continue
        j = i
        while j < n and not text[j].isspace() and text[j] not in "(){};":
            j += 1
        out.append(text[i:j]); i = j
    return out


def parse_mesh(mesh_dir):
    def slurp(name):
        with open(os.path.join(mesh_dir, name), "r") as f:
            return _tokens(f.read())

    def scalar_list(toks, start):
        # 形如 ( v0 v1 ... )
        assert toks[start] == "("
        j = start + 1; vals = []
        while toks[j] != ")":
            vals.append(float(toks[j])); j += 1
        return vals, j + 1

    def label_list(toks, start):
        vals, j = scalar_list(toks, start)
        return [int(round(v)) for v in vals], j

    def face_entry(toks, start):
        # OF7 紧凑格式：4( v0 v1 v2 v3 )；旧格式：( v0 v1 ... )
        if toks[start] == "(":
            j = start + 1; vals = []
            while toks[j] != ")":
                vals.append(int(round(float(toks[j])))); j += 1
            return vals, j + 1
        n = int(toks[start]); start += 1
        assert toks[start] == "(", "面条目缺 '('：%s" % toks[start:start+3]
        vals = [int(round(float(toks[start + 1 + k]))) for k in range(n)]
        return vals, start + n + 2

    pts_t = slurp("points")
    i = pts_t.index("(") + 1
    pts = []
    while pts_t[i] != ")":
        x, i = scalar_list(pts_t, i)
        pts.append(x)

    faces_t = slurp("faces")
    i = faces_t.index("(") + 1
    faces = []
    while faces_t[i] != ")":
        fv, i = face_entry(faces_t, i)
        faces.append(fv)

    own_t = slurp("owner")
    own, _ = label_list(own_t, own_t.index("("))

    try:
        nei_t = slurp("neighbour")
        nei, _ = label_list(nei_t, nei_t.index("("))
    except FileNotFoundError:
        nei = []

    # boundary dict
    bd = {"patches": []}
    bnd_t = slurp("boundary")
    i = bnd_t.index("(") + 1
    while bnd_t[i] != ")":
        name = bnd_t[i]; i += 1
        assert bnd_t[i] == "{"; i += 1
        info = {"name": name, "nFaces": 0, "startFace": 0, "type": "patch"}
        while bnd_t[i] != "}":
            k = bnd_t[i]; i += 1
            if k in ("nFaces",):
                info["nFaces"] = int(bnd_t[i]); i += 1
            elif k == "startFace":
                info["startFace"] = int(bnd_t[i]); i += 1
            elif k == "type":
                info["type"] = bnd_t[i]; i += 1
            elif k == "otherPatch":
                info["otherPatch"] = bnd_t[i]; i += 1
            else:
                i += 1
        i += 1
        bd["patches"].append(info)

    return {"pts": pts, "faces": faces, "owner": own, "neighbour": nei, "bnd": bd}


# --------------------------------------------------------------------------
# 几何工具
# --------------------------------------------------------------------------
def vsub(a, b):
    return (a[0]-b[0], a[1]-b[1], a[2]-b[2])


def vdot(a, b):
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]


def vlen(a):
    return math.sqrt(vdot(a, a))


def pt_tri(p, a, b, c):
    """点 p 到三角形 abc 的最近距离（fan 三角，对齐 C++ ptTri）。"""
    ab = vsub(b, a); ac = vsub(c, a); ap = vsub(p, a)
    d1 = vdot(ab, ap); d2 = vdot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return vlen(ap)
    bp = vsub(p, b); d3 = vdot(ab, bp); d4 = vdot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return vlen(bp)
    vc = d1*d4 - d3*d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1/(d1-d3); q = (a[0]+v*ab[0], a[1]+v*ab[1], a[2]+v*ab[2])
        return vlen(vsub(p, q))
    cp = vsub(p, c); d5 = vdot(ab, cp); d6 = vdot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return vlen(cp)
    vb = d5*d2 - d1*d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2/(d2-d6); q = (a[0]+w*ac[0], a[1]+w*ac[1], a[2]+w*ac[2])
        return vlen(vsub(p, q))
    va = d3*d6 - d5*d4
    if va <= 0.0 and (d4-d3) >= 0.0 and (d5-d6) >= 0.0:
        w = (d4-d3)/((d4-d3)+(d5-d6))
        q = (b[0]+w*(c[0]-b[0]), b[1]+w*(c[1]-b[1]), b[2]+w*(c[2]-b[2]))
        return vlen(vsub(p, q))
    den = 1.0/(va+vb+vc); v = vb*den; w = vc*den
    q = (a[0]+ab[0]*v+ac[0]*w, a[1]+ab[1]*v+ac[1]*w, a[2]+ab[2]*v+ac[2]*w)
    return vlen(vsub(p, q))


def face_centre(pts, fv):
    c = [0.0, 0.0, 0.0]
    for v in fv:
        p = pts[v]
        c[0] += p[0]; c[1] += p[1]; c[2] += p[2]
    s = 1.0/len(fv)
    return (c[0]*s, c[1]*s, c[2]*s)


def face_area_normal(pts, fv, cf):
    n = [0.0, 0.0, 0.0]
    for k in range(len(fv)):
        a = pts[fv[k]]; b = pts[fv[(k+1) % len(fv)]]
        n[0] += (a[1]-cf[1])*(b[2]-cf[2]) - (a[2]-cf[2])*(b[1]-cf[1])
        n[1] += (a[2]-cf[2])*(b[0]-cf[0]) - (a[0]-cf[0])*(b[2]-cf[2])
        n[2] += (a[0]-cf[0])*(b[1]-cf[1]) - (a[1]-cf[1])*(b[0]-cf[0])
    return n


def face_nearest_polygon(pts, fv, cf, p):
    """点 p 到多边形各 fan 三角的最近距离（精确最近点参考）。"""
    best = 1e300
    for k in range(len(fv)):
        a = pts[fv[k]]; b = pts[fv[(k+1) % len(fv)]]
        dd = pt_tri(p, a, b, cf)
        if dd < best:
            best = dd
    return best


# --------------------------------------------------------------------------
# 复现 wallDistY：阶段 1 wave（face-centre origin），阶段 2 邻点壁面校正
# --------------------------------------------------------------------------
def replicate_wave(nC, nI, owner, nei, cf, cellC, wall_face_bi,
                   bnd_face_cell, bnd_patch):
    """返回 (y_wave, wave_origin, adj_wall_faces)。

    y_wave : 面心 origin 的两阶段 BFS 距离（对应 C++ cd2 sqrt）。
    阶段 2 邻点壁面校正（法向投影/多边形最近点）在 main() 用几何量补算。
    """
    nF = len(cf)//3
    fo = [0.0]*(3*nF); fd2 = [-1e300]*nF
    co = [0.0]*(3*nC); cd2 = [-1e300]*nC
    changedF = []; changedC = []
    seenF = [0]*nF; seenC = [0]*nC

    for bi in wall_face_bi:
        f = nI + bi
        fd2[f] = 0.0
        fo[3*f:3*f+3] = cf[3*f:3*f+3]
        seenF[f] = 1; changedF.append(f)

    small = 1e-15; tol = 0.01

    def upd(pt, wo, cur_o, cur_d):
        d2 = vlen(vsub(pt, wo))**2
        if cur_d[0] <= -small:
            cur_d[0] = d2; cur_o[0:3] = wo; return True
        diff = cur_d[0]-d2
        if diff < 0:
            return False
        if diff < small or (cur_d[0] > small and diff/cur_d[0] < tol):
            return False
        cur_d[0] = d2; cur_o[0:3] = wo; return True

    for _ in range(10000):
        for f in changedF:
            wo = fo[3*f:3*f+3]
            c0 = owner[f]
            if not (cd2[c0] > -small and co[3*c0:3*c0+3] == wo):
                od = [cd2[c0]]
                if upd(cellC[3*c0:3*c0+3], wo, co[3*c0:3*c0+3], od):
                    cd2[c0] = od[0]
                    if not seenC[c0]:
                        seenC[c0] = 1; changedC.append(c0)
            if f < nI:
                c1 = nei[f]
                if not (cd2[c1] > -small and co[3*c1:3*c1+3] == wo):
                    od = [cd2[c1]]
                    if upd(cellC[3*c1:3*c1+3], wo, co[3*c1:3*c1+3], od):
                        cd2[c1] = od[0]
                        if not seenC[c1]:
                            seenC[c1] = 1; changedC.append(c1)
            seenF[f] = 0
        changedF = []
        if not changedC:
            break
        for c in changedC:
            wo = co[3*c:3*c+3]
            for f in adj_cell_faces(c, owner, nei, nI, bnd_face_cell):
                if fd2[f] > -small and fo[3*f:3*f+3] == wo:
                    continue
                od = [fd2[f]]
                if upd(cf[3*f:3*f+3], wo, fo[3*f:3*f+3], od):
                    fd2[f] = od[0]
                    if not seenF[f]:
                        seenF[f] = 1; changedF.append(f)
            seenC[c] = 0
        changedC = []
        if not changedF:
            break

    y_wave = [math.sqrt(max(v, 0.0)) if v >= 0 else 0.0 for v in cd2]

    adj_wall = {c: [] for c in range(nC)}
    for bi in wall_face_bi:
        f = nI + bi
        c = bnd_face_cell[bi]
        adj_wall[c].append(f)
    return y_wave, co, adj_wall


def adj_cell_faces(c, owner, nei, nI, bnd_face_cell):
    faces = []
    for f in range(len(owner)):
        if owner[f] == c:
            faces.append(f)
        elif f < nI and nei[f] == c:
            faces.append(f)
        elif f >= nI and bnd_face_cell[f-nI] == c:
            faces.append(f)
    return faces


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", help="polyMesh 目录（含 points/faces/owner/neighbour/boundary）")
    ap.add_argument("--dump", help="TURB_DUMP_CTX 产物目录（几何 bin）")
    ap.add_argument("--gold", help="golden y 二进制 / OF 场")
    ap.add_argument("--ours", help="ours y 二进制 / OF 场（缺省用复现 wave 值）")
    ap.add_argument("--cells", help="逗号分隔格号清单；缺省自动取 diff>tol 的前 30 格")
    ap.add_argument("--tol", type=float, default=1e-4, help="判读阈值（绝对距离）")
    args = ap.parse_args()

    nC = nI = nF = 0
    cellC = cf = sf = magSf = None
    owner = nei = bnd_patch = bnd_face_cell = None
    wall_patch = []
    mesh = None

    if args.mesh:
        mesh = parse_mesh(args.mesh)
        pts = mesh["pts"]; faces = mesh["faces"]
        owner = mesh["owner"]; nei = mesh["neighbour"]
        nF = len(owner); nI = len(nei)
        nC = max(owner)+1
        cf = []
        for fv in faces:
            cf += list(face_centre(pts, fv))
        cellC = [0.0]*(3*nC)
        # 体心近似（与 meshio 一致：面心按 owner 聚合）
        cAcc = [0.0]*(3*nC); cCnt = [0]*nC
        for f in range(nF):
            c = owner[f]
            for k in range(3):
                cAcc[3*c+k] += cf[3*f+k]
            cCnt[c] += 1
            if f < nI:
                c = nei[f]
                for k in range(3):
                    cAcc[3*c+k] += cf[3*f+k]
                cCnt[c] += 1
        for c in range(nC):
            if cCnt[c] > 0:
                for k in range(3):
                    cellC[3*c+k] = cAcc[3*c+k]/cCnt[c]
        # 边界
        bnd_face_cell = []; bnd_patch = []
        cyclic_ids = set()
        wall_bi = []
        for pi, pa in enumerate(mesh["bnd"]["patches"]):
            for j in range(pa["nFaces"]):
                bi = len(bnd_face_cell)
                f = pa["startFace"]+j
                bnd_face_cell.append(owner[f])
                bnd_patch.append(pi)
                if pa["type"] == "wall":
                    wall_bi.append(bi)
                if pa["type"] == "cyclic":
                    cyclic_ids.add(pi)
        wall_patch = [1 if mesh["bnd"]["patches"][pi]["type"] == "wall" else 0
                      for pi in range(len(mesh["bnd"]["patches"]))]
    elif args.dump:
        d = args.dump.rstrip("/")
        cellC = list(rd_bin(d+"/g_cellC"))
        cf = list(rd_bin(d+"/g_cf"))
        owner = list(rd_bin(d+"/owner", "i"))
        nei = list(rd_bin(d+"/neighbour", "i"))
        bnd_patch = list(rd_bin(d+"/b_bndPatch", "i"))
        bnd_face_cell = list(rd_bin(d+"/b_bndFaceCell", "i"))
        nF = len(owner); nI = len(nei); nC = len(cellC)//3
        try:
            sf = list(rd_bin(d+"/g_sf")); magSf = list(rd_bin(d+"/g_magSf"))
        except FileNotFoundError:
            sf = magSf = None
        try:
            wp = rd_bin(d+"/b_wallPatch", "i"); wall_patch = list(wp)
        except FileNotFoundError:
            wall_patch = []
        wall_bi = [bi for bi, pi in enumerate(bnd_patch) if wall_patch and wall_patch[pi]]
    else:
        sys.exit("需要 --mesh 或 --dump 至少一项")

    gold = load_field(args.gold)
    ours = load_field(args.ours) if args.ours else None
    if gold is None:
        sys.exit("需要 --gold golden y 场")
    if len(gold) != nC:
        sys.exit("gold 格数 %d != nCells %d" % (len(gold), nC))

    # 复现 wave（阶段 1 面心 origin；阶段 2 邻壁法向校正）
    y_wave, origin, adj_wall = replicate_wave(
        nC, nI, owner, nei, cf, cellC, wall_bi, bnd_face_cell, bnd_patch)

    # 阶段 2：邻壁格用相邻壁面法向投影距离校正（对齐 kWallPlaneCorrect）
    y_corr = y_wave[:]
    for c, fl in adj_wall.items():
        p = cellC[3*c:3*c+3]
        best = 1e300
        for f in fl:
            cff = cf[3*f:3*f+3]
            if sf is not None:
                nrm = sf[3*f:3*f+3]; L = vlen(nrm)
                d_norm = abs(vdot(vsub(p, cff), nrm)/L) if L > 0 else vlen(vsub(p, cff))
            elif mesh is not None:
                nrm = face_area_normal(pts, faces[f], cff); L = vlen(nrm)
                d_norm = abs(vdot(vsub(p, cff), nrm)/L) if L > 0 else vlen(vsub(p, cff))
            else:
                d_norm = vlen(vsub(p, cff))
            best = min(best, d_norm)
        if best < 1e300:
            y_corr[c] = min(y_wave[c], best)

    if ours is None:
        ours = y_wave  # 未单独导出 ours 时用复现值

    # 选格
    if args.cells:
        cells = [int(x) for x in args.cells.split(",") if x.strip()]
    else:
        diff = sorted(((abs(ours[i]-gold[i]), i) for i in range(nC)), reverse=True)
        cells = [i for _, i in diff if _ > args.tol][:30]

    # 精确多边形参考（仅 mesh 模式）
    def exact_wall(c):
        if mesh is None:
            return None
        p = cellC[3*c:3*c+3]; best = 1e300
        for bi in wall_bi:
            f = nI+bi
            best = min(best, face_nearest_polygon(pts, faces[f], cf[3*f:3*f+3], p))
        return best

    def normal_wall(c):
        """邻壁格法向投影最小距离（dump 模式可用，作为校正阶段参考）。"""
        p = cellC[3*c:3*c+3]; best = 1e300
        for f in adj_wall.get(c, []):
            cff = cf[3*f:3*f+3]
            if sf is not None:
                nrm = sf[3*f:3*f+3]; L = vlen(nrm)
                d = abs(vdot(vsub(p, cff), nrm)/L) if L > 0 else vlen(vsub(p, cff))
            elif mesh is not None:
                nrm = face_area_normal(pts, faces[f], cff); L = vlen(nrm)
                d = abs(vdot(vsub(p, cff), nrm)/L) if L > 0 else vlen(vsub(p, cff))
            else:
                d = vlen(vsub(p, cff))
            best = min(best, d)
        return best

    print("nCells=%d nInternal=%d nBnd=%d wallFaces=%d  tol=%.2e" % (
        nC, nI, len(bnd_face_cell), len(wall_bi), args.tol))
    nBad = sum(1 for i in range(nC) if abs(ours[i]-gold[i]) > args.tol)
    maxAbs = max(abs(ours[i]-gold[i]) for i in range(nC))
    print("全场 |ours-gold| maxAbs=%.3e  nBad(>tol)=%d" % (maxAbs, nBad))
    print()
    hdr = "%-6s %-11s %-11s %-11s %-11s %-11s %-9s %s"
    print(hdr % ("cell", "y_ours", "y_gold", "y_wave", "y_corr", "y_exact", "|diff|", "判读"))
    for c in cells:
        ex = exact_wall(c)
        d_norm = normal_wall(c)
        d = abs(ours[c]-gold[c])
        flags = []
        # 邻接非壁面边界面（cyclic/symmetry 候选）
        bnd_kinds = [bnd_patch[bi] for bi in range(len(bnd_face_cell)) if bnd_face_cell[bi] == c]
        touches_nonwall = any((not wall_patch or not wall_patch[pi]) for pi in bnd_kinds)
        if touches_nonwall:
            flags.append("邻非壁边界面(cyclic?)")
        if ex is not None:
            if y_wave[c] > ex + args.tol and abs(ex-y_wave[c]) > args.tol:
                flags.append("面心/ fan 投影偏大")
            if abs(y_wave[c]-gold[c]) > args.tol and abs(ex-gold[c]) <= args.tol:
                flags.append("精确距离=gold，本地 wave 取值偏差")
        if d_norm < 1e300 and abs(y_corr[c]-gold[c]) <= args.tol and abs(y_wave[c]-gold[c]) > args.tol:
            flags.append("校正后吻合(法向校正阶段口径)")
        if ours[c] < gold[c] - args.tol:
            flags.append("本地偏小(校正/缺传?)")
        elif ours[c] > gold[c] + args.tol:
            flags.append("本地偏大(面心近似?)")
        exs = "%.4e" % ex if ex is not None else "  -  "
        print("%-6d %-11.4e %-11.4e %-11.4e %-11.4e %-11s %-9.2e %s" % (
            c, ours[c], gold[c], y_wave[c], y_corr[c], exs, d, "; ".join(flags)))

        # 逐面分解（mesh 模式）
        if mesh is None:
            continue
        p = cellC[3*c:3*c+3]
        for f in adj_wall[c]:
            cff = cf[3*f:3*f+3]
            d_center = vlen(vsub(p, cff))
            nrm = face_area_normal(pts, faces[f], cff)
            L = vlen(nrm)
            d_norm_f = abs(vdot(vsub(p, cff), nrm)/L) if L > 0 else d_center
            d_poly = face_nearest_polygon(pts, faces[f], cff, p)
            print("        face %4d patch=%-16s 面心距=%.3e 法向距=%.3e 多边形距=%.3e" % (
                f, mesh["bnd"]["patches"][bnd_patch[f-nI]]["name"], d_center, d_norm_f, d_poly))

    # 候选 A：cyclic 缺传 —— 打印经 cyclic 邻接、且 wave origin 来自较远壁面的格
    print()
    print("提示：cyclic 缺传判定需对照 OF mesh 中 cyclicMinus/Plus 配对面；本地 BFS 未跨片。")


if __name__ == "__main__":
    main()
