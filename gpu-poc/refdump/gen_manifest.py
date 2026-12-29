#!/usr/bin/env python3
# 生成 dump_step1/MANIFEST.txt：文件名 + 字节数 + 元素数 + 口径 + 含义
# 在服务器上运行（dump 目录在服务器）；产物 MANIFEST.txt 已随报告同步回 vm。
import os, re, datetime

DUMP = os.path.expanduser("~/ws/wsGpu/ref/dump_step1")
NCELLS, NINT, NFACES, NBND, NPOINTS = 35200, 69770, 141430, 71660, 71662

MEANING = {
    "C": "单元中心坐标向量 (m)",
    "V": "单元体积 (m^3)",
    "Cf": "面中心坐标向量 (m)",
    "Sf": "面法向向量, 指向 owner 外侧 (m^2)",
    "magSf": "面面积 (m^2)",
    "weights": "面插值权重 w = 1 - 面心距/邻居距 (内部面)",
    "deltaCoeffs": "1/面中心到邻居中心距离 (1/m)",
    "corr": "非正交修正向量 correctedSnGrad 用 (m)",
    "owner": "每个面的 owner 单元号, int32, 全部面",
    "neighbour": "每个内部面的 neighbour 单元号, int32",
    "patches.txt": "patch 元数据: idx name type startFace nFaces nInternalFaces",
    "log": "求解器运行日志(Info 输出), 非二进制",

    "p": "静压 (Pa), 初态",
    "T": "温度 (K), 初态",
    "rho": "密度 (kg/m^3), 初态",
    "w": "蒸汽质量分数(干度记号) [-], 初态",
    "U": "速度向量 (m/s), 初态",
    "k": "湍动能 (m^2/s^2), 初态",
    "omega": "比耗散率 (1/s), 初态",
    "nut": "涡运动粘度 nu_t (m^2/s), 初态",
    "alphat": "湍流热扩散系数 alpha_t (kg/m/s), 初态",
    "phi": "体积通量 phi = rho U·Sf (m^3/s 量纲, 面存储), 初态",
    "he": "混合物比焓 (J/kg), 初态",
    "heGas": "气相比焓 gas().he() (J/kg), 初态",
    "psi_gas": "气相压缩率 psi = 1/(RT) (1/Pa), 初态",
    "psi_wet": "湿蒸汽系统压缩率 steam.psi() (1/Pa), 初态",
    "mu": "动力粘度 (kg/m/s), 初态",
    "alpha": "热扩散系数 kappa/cp (kg/m/s), 初态",
    "alphaEff": "有效热扩散系数 alpha_eff (kg/m/s), 初态",
    "muEff": "有效动力粘度 mu_eff (kg/m/s), 初态",
    "y": "壁面距离场 wallDist::New(mesh).y() (m), 初态",

    "grad_p": "压强梯度 fvc::grad(p) 向量 (Pa/m), 初态算子",
    "interpolate_rho": "rho 面插值 fvc::interpolate(rho), 初态算子",
    "interpolate_U": "U 面插值 fvc::interpolate(U) 向量, 初态算子",
    "interpolate_psigas": "气相 psi 面插值, 初态算子",
    "div_phi": "通量散度 fvc::div(phi) (1/s), 初态算子",
    "snGrad_p": "压强面法向梯度 fvc::snGrad(p) (Pa/m), 初态算子",

    "w_after_cond": "Wilson 凝结修正后的干度",
    "T_after_steam": "steam.correct() 后的温度",
    "psi_wet_after_steam": "steam.correct() 后的湿蒸汽压缩率",
    "rho_after_steam": "steam.correct() 后的密度",
    "mu_after_steam": "steam.correct() 后的动力粘度",
    "alpha_after_steam": "steam.correct() 后的热扩散系数",
    "rho_after_rhoEqn": "rho 连续性方程求解并夹逼后的密度",
    "rho_after_corrRho": "压力修正 thermo.correctRho 后的密度",
    "U_after_UEqn": "动量方程求解后的速度向量",
    "he_after_EEqn": "能量方程求解后的比焓",
    "alphaEff_f": "alphaEff 的面插值(能量方程用)",
    "k_after_turb": "turbulence->correct() 后的 k",
    "omega_after_turb": "turbulence->correct() 后的 omega",
    "nut_after_turb": "turbulence->correct() 后的 nut",
    "alphat_after_turb": "turbulence->correct() 后的 alphat",
    "y_after_turb": "turbulence->correct() 后的壁面距离(与初态一致, 供 S6 复核)",
}

MATRIX_SUFFIX = {".diag", ".upper", ".lower", ".source"}
MATRIX_TAGS = {"rhoEqn", "UEqn", "EEqn"}
MATRIX_DESC = {
    "rhoEqn": "连续性方程(密度) fvScalarMatrix; 纯对角, upper/lower 为 0 字节空文件",
    "UEqn": "动量方程 fvVectorMatrix; source 为 3*nCells 向量交错 xyz",
    "EEqn": "能量方程 fvScalarMatrix",
}

def base_of(fname):
    for s in MATRIX_SUFFIX:
        if fname.endswith(s):
            return fname[:-len(s)], s
    for s in (".c", ".b", ".f", ".allf"):
        if fname.endswith(s):
            return fname[:-len(s)], s
    return fname, ""

def peqn_field_desc(base):
    m = re.match(r"pEqn_c(\d+)_(n\d+)?_?(.*)", base)
    if not m:
        return None
    k, n, field = m.group(1), m.group(2) or "", m.group(3)
    pmap = {
        "rAU": "1/A 动量对角松弛系数",
        "UEqn_A": "动量方程对角元 A",
        "HbyA": "H/A 预测速度向量",
        "rhorAUf": "rho*rAU 面插值",
        "phiHbyA": "体积通量预测 phiHbyA",
        "p": "压力修正后 p",
        "phid": "密度加权面通量 phid",
        "phi": "最终非正交迭代后修正通量 phi",
        "U": "最终迭代后速度 U",
        "rho": "最终迭代后密度 rho",
    }
    if field in pmap:
        return "pEqn 第 %s 次压力修正%s: %s" % (k, (" " + n) if n else "", pmap[field])
    return None

def elements(fname, size):
    base, suf = base_of(fname)
    if fname == "owner.allf":
        return NFACES, "int32"
    if fname == "neighbour.f":
        return NINT, "int32"
    if suf in MATRIX_SUFFIX:
        if base == "UEqn" and suf == ".source":
            return 3 * NCELLS, "float64(向量)"
        if suf in (".upper", ".lower"):
            return NINT, "float64"
        return NCELLS, "float64"
    if suf == ".c":
        if size == 3 * NCELLS * 8:
            return 3 * NCELLS, "float64(向量)"
        return NCELLS, "float64"
    if suf == ".b":
        if size == 3 * NBND * 8:
            return 3 * NBND, "float64(向量)"
        return NBND, "float64"
    if suf == ".f":
        if size == 3 * NINT * 8:
            return 3 * NINT, "float64(向量)"
        return NINT, "float64"
    if suf == ".allf":
        if size == 3 * NFACES * 8:
            return 3 * NFACES, "float64(向量)"
        return NFACES, "float64"
    return size, "text"

def meaning(fname):
    base, suf = base_of(fname)
    d = peqn_field_desc(base)
    if d:
        return d
    if base in MATRIX_DESC:
        return MATRIX_DESC[base] + " (" + suf.lstrip(".") + ")"
    if base in MEANING:
        return MEANING[base]
    if suf in MATRIX_SUFFIX:
        return "压力/动量/能量方程矩阵分量: " + suf.lstrip(".")
    return "未分类"

files = sorted(f for f in os.listdir(DUMP) if f != "MANIFEST.txt")
groups = {"几何": [], "初态场与算子": [], "方程矩阵": [], "压力修正 pEqn 场": [], "求解后标签场": [], "其它": []}

for f in files:
    size = os.path.getsize(os.path.join(DUMP, f))
    base, suf = base_of(f)
    if f == "patches.txt" or f == "log":
        groups["其它"].append((f, size))
    elif base in ("C", "V", "Cf", "Sf", "magSf", "weights", "deltaCoeffs", "corr", "owner", "neighbour"):
        groups["几何"].append((f, size))
    elif base in MATRIX_TAGS:
        groups["方程矩阵"].append((f, size))
    elif re.match(r"pEqn_c\d+", base):
        if suf in MATRIX_SUFFIX:
            groups["方程矩阵"].append((f, size))
        else:
            groups["压力修正 pEqn 场"].append((f, size))
    elif base in MEANING and not base.startswith("pEqn"):
        if base.endswith(("_after_cond", "_after_steam", "_after_rhoEqn", "_after_corrRho",
                          "_after_UEqn", "_after_EEqn", "_after_turb")):
            groups["求解后标签场"].append((f, size))
        else:
            groups["初态场与算子"].append((f, size))
    else:
        groups["其它"].append((f, size))

lines = []
A = lines.append
A("# S1 refdump 单步 golden 数据 MANIFEST")
A("# 生成时间: %s" % datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
A("# 主机: hpc-node hpc-rhel.example  求解器: OpenFOAM-7 湿蒸汽 wetSteamFoam 插桩探针")
A("# 算例: ~/ws/wsGpu/refdump/case1step; 冻结时刻 0.0019616331; 固定 dt=1e-7; 串行 1 步(4 外迭代 × 2 压力校正)")
A("#")
A("# 二进制口径: 裸二进制, IEEE float64 小端, 无文件头/填充; 索引(owner/neighbour)为 int32 小端")
A("# 网格: nCells=%d  nInternalFaces=%d  nFaces=%d  nBndFaces=%d  nPoints=%d" % (NCELLS, NINT, NFACES, NBND, NPOINTS))
A("#")
A("# 字段后缀:")
A("#   .c      单元中心值; 标量 %d, 向量 3*%d (交错 xyz)" % (NCELLS, NCELLS))
A("#   .b      边界面值, 按 patches.txt 的 patch 顺序拼接; 标量 %d, 向量 3*%d" % (NBND, NBND))
A("#   .f      内部面值; 标量 %d" % NINT)
A("#   .allf   全部面值; 内部面在前, patch 面在后; 标量 %d, 向量 3*%d" % (NFACES, NFACES))
A("# 矩阵分量:")
A("#   <tag>.diag   对角元, %d" % NCELLS)
A("#   <tag>.upper  上邻面元, %d; 对角矩阵时为 0 字节空文件" % NINT)
A("#   <tag>.lower  下邻面元, %d; 同上" % NINT)
A("#   <tag>.source 右端项, %d; 向量矩阵(UEqn)为 3*%d 交错 xyz" % (NCELLS, NCELLS))
A("# pEqn 标签: pEqn_c<k>_n<m>_<field>, k=压力修正序号(1..8), m=非正交序号(0 首次/1 最终)")
A("")

for gname, items in groups.items():
    if not items:
        continue
    A("## %s (%d 个文件)" % (gname, len(items)))
    A("%-34s %10s %10s  %s" % ("文件名", "字节数", "元素数", "含义"))
    A("-" * 120)
    for f, size in items:
        n, dtype = elements(f, size)
        A("%-34s %10d %10d  [%s] %s" % (f, size, n, dtype, meaning(f)))
    A("")

total = sum(os.path.getsize(os.path.join(DUMP, f)) for f in files)
A("## 汇总")
A("文件数: %d (不含本 MANIFEST.txt)" % len(files))
A("总字节: %d" % total)
A("")

with open(os.path.join(DUMP, "MANIFEST.txt"), "w") as fh:
    fh.write("\n".join(lines))
print("written", os.path.join(DUMP, "MANIFEST.txt"), "files:", len(files), "bytes:", total)
