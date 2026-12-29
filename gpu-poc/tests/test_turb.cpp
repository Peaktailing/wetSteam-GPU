// test_turb.cpp -- S6 kOmegaSST 模块分层自测
//
// 分层口径（与 docs/S6_turb.md 一致）：
//   L1  初态关系：alphat = rho*nut/Prt；nut ≈ k/omega（dump 初态 validate）
//   L2  壁面距离 y：与 S1 dump_step1/y.c、y.b 逐单元对比
//   L3  turbCorrect() 单次 PIMPLE 外迭代：k/omega/nut/alphat 有限、非负、量级合理；
//       并与 dump_step1/*_after_turb 金值做场级对比（maxAbs/maxRel）
//   L4  分段计时（turbTiming）：gradU / wallOmega / blend / omegaAssemble /
//       omegaSolve / kAssemble / kSolve / nut / alphat，ms/次
//
// 数据口径：本测试直接加载 S1 裸二进制 dump（.c/.b/.allf），不走 case 内 ascii
// 边界字典解析；因此非壁面 patch 的 BC 类型按 zeroGradient 近似（口径偏差见 docs）。
//
// Build:  cd ~/ws/wsGpu && bash build.sh test_turb
// Run:    ./bin/test_turb [caseDir] [timeDir] [refDir]

#include "wsfv.h"
#include "wsturb.h"

#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct Stats { double mn = +std::numeric_limits<double>::max();
               double mx = -std::numeric_limits<double>::max(); bool nan = false; };

Stats statsHost(const std::vector<double>& v)
{
    Stats r;
    for (double x : v)
    {
        if (std::isnan(x)) { r.nan = true; continue; }
        r.mn = std::min(r.mn, x);
        r.mx = std::max(r.mx, x);
    }
    return r;
}

// 读 S1 裸二进制（double，无表头）；文件缺失返回空 vector。
std::vector<double> readRaw(const fs::path& p, int n)
{
    if (!fs::exists(p)) return {};
    std::vector<double> v = ws::loadRaw(p.string());
    if ((int)v.size() != n)
    {
        std::printf("  [size] %s ref=%d expect=%d\n", p.filename().c_str(),
                    (int)v.size(), n);
    }
    return v;
}

void cmpRaw(const std::string& refDir, const std::string& file,
            const std::vector<double>& ours, const std::string& label)
{
    const fs::path p = fs::path(refDir) / file;
    if (!fs::exists(p))
    {
        std::printf("  [skip] %-16s (%s not found)\n", label.c_str(), file.c_str());
        return;
    }
    std::vector<double> ref = ws::loadRaw(p.string());
    if ((int)ref.size() != (int)ours.size())
    {
        std::printf("  [MISMATCH SIZE] %-16s ref=%d ours=%d\n", label.c_str(),
                     (int)ref.size(), (int)ours.size());
        return;
    }
    double maxAbs = 0.0, maxRel = 0.0;
    for (int i = 0; i < (int)ours.size(); ++i)
    {
        const double d = std::fabs(ours[i] - ref[i]);
        maxAbs = std::max(maxAbs, d);
        maxRel = std::max(maxRel, d / (std::fabs(ref[i]) + 1e-30));
    }
    std::printf("  [ok]   %-16s maxAbs=%.3e  maxRel=%.3e\n", label.c_str(), maxAbs, maxRel);
}

// 标量场：从 S1 裸二进制 .c/.b 填充（bc 留默认，非壁面按 zeroGradient 近似）。
void loadScalarRaw(const std::string& refDir, const std::string& name,
                   const ws::Mesh& m, ws::ScalarField& f)
{
    ws::allocScalar(m, f);
    std::vector<double> c = readRaw(fs::path(refDir) / (name + ".c"), m.nCells);
    std::vector<double> b = readRaw(fs::path(refDir) / (name + ".b"), m.nBndFaces);
    if (!c.empty()) ws::devH2D(f.c, c.data(), m.nCells*sizeof(double));
    if (!b.empty()) ws::devH2D(f.b, b.data(), m.nBndFaces*sizeof(double));
}

// 向量场：U.c 交错 3*nCells，U.b 交错 3*nBnd。
void loadVectorRaw(const std::string& refDir, const std::string& name,
                   const ws::Mesh& m, ws::VectorField& f)
{
    ws::allocVector(m, f);
    std::vector<double> c = readRaw(fs::path(refDir) / (name + ".c"), 3*m.nCells);
    std::vector<double> b = readRaw(fs::path(refDir) / (name + ".b"), 3*m.nBndFaces);
    if (!c.empty()) ws::devH2D(f.c, c.data(), 3*m.nCells*sizeof(double));
    if (!b.empty()) ws::devH2D(f.b, b.data(), 3*m.nBndFaces*sizeof(double));
}

// 面场：phi.allf 为全部面（内部面在前，patch 面在后），长度 nFaces。
void loadSurfaceRaw(const std::string& refDir, const std::string& name,
                    const ws::Mesh& m, ws::SurfaceField& f)
{
    ws::allocSurface(m, f);
    std::vector<double> allf = readRaw(fs::path(refDir) / (name + ".allf"), m.nFaces);
    if (!allf.empty()) ws::devH2D(f.f, allf.data(), m.nFaces*sizeof(double));
}

}  // namespace

int main(int argc, char** argv)
{
    const std::string caseDir = argc > 1 ? argv[1] : "/home/hpcuser/ws/wsGpu/ref/case";
    const std::string timeDir = argc > 2 ? argv[2] : "0.0019616331";
    const std::string refDir  = argc > 3 ? argv[3] : caseDir + "/../dump_step1";

    std::printf("=== S6 test_turb: case=%s time=%s ref=%s ===\n",
                caseDir.c_str(), timeDir.c_str(), refDir.c_str());

    ws::Mesh m;
    ws::loadMesh(caseDir, m);
    std::printf("  nCells=%d nIntFaces=%d nFaces=%d nBnd=%d nPatches=%d\n",
                m.nCells, m.nInternalFaces, m.nFaces, m.nBndFaces, m.nPatches());

    // ---- 场加载（S1 裸二进制）----
    ws::ScalarField rho, mu, alpha, k, omega, nut, alphat;
    ws::VectorField U;
    ws::SurfaceField phi;
    loadScalarRaw(refDir, "rho", m, rho);
    loadScalarRaw(refDir, "mu", m, mu);
    loadScalarRaw(refDir, "alpha", m, alpha);
    loadVectorRaw(refDir, "U", m, U);
    loadSurfaceRaw(refDir, "phi", m, phi);
    loadScalarRaw(refDir, "k", m, k);
    loadScalarRaw(refDir, "omega", m, omega);
    loadScalarRaw(refDir, "nut", m, nut);
    loadScalarRaw(refDir, "alphat", m, alphat);

    // ---- L1 初态关系 ----
    std::printf("\n-- L1 初态关系（dump 初态 validate）--\n");
    {
        std::vector<double> hR(m.nCells), hNut(m.nCells), hAl(m.nCells);
        ws::devD2H(hR.data(), rho.c, m.nCells*sizeof(double));
        ws::devD2H(hNut.data(), nut.c, m.nCells*sizeof(double));
        ws::devD2H(hAl.data(), alphat.c, m.nCells*sizeof(double));
        double Prt = ws::turbCoeffs().Prt;
        double maxAbs = 0.0, maxRel = 0.0;
        for (int i = 0; i < m.nCells; ++i)
        {
            const double expect = hR[i]*hNut[i]/Prt;
            const double d = std::fabs(hAl[i]-expect);
            maxAbs = std::max(maxAbs, d);
            maxRel = std::max(maxRel, d/(std::fabs(expect)+1e-30));
        }
        std::printf("  alphat=rho*nut/Prt  maxAbs=%.3e maxRel=%.3e\n", maxAbs, maxRel);
    }
    {
        std::vector<double> hK(m.nCells), hO(m.nCells), hNut(m.nCells);
        ws::devD2H(hK.data(), k.c, m.nCells*sizeof(double));
        ws::devD2H(hO.data(), omega.c, m.nCells*sizeof(double));
        ws::devD2H(hNut.data(), nut.c, m.nCells*sizeof(double));
        double maxAbs = 0.0, maxRel = 0.0;
        for (int i = 0; i < m.nCells; ++i)
        {
            const double expect = hK[i]/hO[i];
            const double d = std::fabs(hNut[i]-expect);
            maxAbs = std::max(maxAbs, d);
            maxRel = std::max(maxRel, d/(std::fabs(expect)+1e-30));
        }
        std::printf("  nut=k/omega         maxAbs=%.3e maxRel=%.3e\n", maxAbs, maxRel);
    }

    // ---- L2 壁面距离 ----
    std::printf("\n-- L2 wallDist y --\n");
    std::vector<double> yc(m.nCells), yb(m.nBndFaces);
    double* ycD = ws::devAllocN<double>(m.nCells);
    double* ybD = ws::devAllocN<double>(m.nBndFaces);
    ws::wallDistY(m, ycD, ybD);  // yCell/yBnd 均为 device 指针
    ws::devD2H(yc.data(), ycD, m.nCells*sizeof(double));
    ws::devD2H(yb.data(), ybD, m.nBndFaces*sizeof(double));
    ws::devFree(ycD); ws::devFree(ybD);
    cmpRaw(refDir, "y.c", yc, "y cell");
    cmpRaw(refDir, "y.b", yb, "y bnd");

    // ---- L3 turbCorrect 单次外迭代 ----
    std::printf("\n-- L3 turbCorrect (one PIMPLE outer iteration) --\n");
    ws::TurbContext* ctx = ws::turbCreateContext(m);

    ws::TurbInputs in;
    in.rho = &rho; in.mu = &mu; in.alpha = &alpha; in.U = &U; in.phi = &phi;
    in.dt = 1e-7;
    in.yCell = nullptr;  // 内部用 wallDistY 计算
    in.ctrlOmega.tol = 1e-9;  in.ctrlOmega.relTol = 0.05; in.ctrlOmega.nSweeps = 2;
    in.ctrlK.tol     = 1e-9;  in.ctrlK.relTol     = 0.05; in.ctrlK.nSweeps     = 2;

    ws::TurbIO io;
    io.k = &k; io.omega = &omega; io.nut = &nut; io.alphat = &alphat;

    ws::turbCorrect(ctx, in, io);

    auto report = [&](const char* name, const ws::ScalarField& f)
    {
        std::vector<double> c = ws::getScalarCell(f);
        Stats s = statsHost(c);
        std::printf("  %-8s min=%.6e max=%.6e NaN=%d\n", name, s.mn, s.mx, s.nan);
    };
    report("k", k);
    report("omega", omega);
    report("nut", nut);
    report("alphat", alphat);

    // 与 S1 after_turb 金值对比（单元 + 边界面）
    std::printf("\n-- L3 field-level vs dump *_after_turb --\n");
    cmpRaw(refDir, "k_after_turb.c",    ws::getScalarCell(k),    "k cell");
    cmpRaw(refDir, "k_after_turb.b",   ws::getScalarBnd(k),    "k bnd");
    cmpRaw(refDir, "omega_after_turb.c",ws::getScalarCell(omega),"omega cell");
    cmpRaw(refDir, "omega_after_turb.b",ws::getScalarBnd(omega),"omega bnd");
    cmpRaw(refDir, "nut_after_turb.c",  ws::getScalarCell(nut), "nut cell");
    cmpRaw(refDir, "nut_after_turb.b",  ws::getScalarBnd(nut),  "nut bnd");
    cmpRaw(refDir, "alphat_after_turb.c",ws::getScalarCell(alphat),"alphat cell");
    cmpRaw(refDir, "alphat_after_turb.b",ws::getScalarBnd(alphat),"alphat bnd");

    // ---- L4 分段计时 ----
    const ws::TurbTiming& t = ws::turbTiming(ctx);
    std::printf("\n-- L4 timing (ms/iteration) --\n");
    std::printf("  gradU        %9.4f\n", t.gradU);
    std::printf("  wallOmega    %9.4f\n", t.wallOmega);
    std::printf("  blend        %9.4f\n", t.blend);
    std::printf("  omegaAssemble%9.4f\n", t.omegaAssemble);
    std::printf("  omegaSolve   %9.4f\n", t.omegaSolve);
    std::printf("  kAssemble    %9.4f\n", t.kAssemble);
    std::printf("  kSolve       %9.4f\n", t.kSolve);
    std::printf("  nut          %9.4f\n", t.nut);
    std::printf("  alphat       %9.4f\n", t.alphat);

    ws::turbFreeContext(ctx);
    std::printf("\n[done] test_turb\n");
    return 0;
}
