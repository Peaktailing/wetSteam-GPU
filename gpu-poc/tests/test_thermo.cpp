// test_thermo.cpp -- S5 自测：设备常驻物性内核 vs 冻结黄金场 / 旧内核 libwsgpu.so
//
// 对照口径（优先级）：
//   1) 黄金场 0.0019616331：Cp / TSat / L / S / rho 逐点比（rho 为滞后维护量，不要求逐位）；
//   2) 旧 host 接口（~/ws/gpuThermo/libwsgpu.so）：h/cp/s/psi/Tsat/mix 逐项比，差异只应在
//      eqPsi 上界夹逼处（新内核按 12-16 源码补了 [psiG, 20*psiG] 截断，旧内核没有）；
//   3) 计时：每函数 warmup 50、200 次 cudaEvent，报平均/中位 µs 与 ns/单元；
//   4) 极端点：p/w/T 边界组合，不 NaN/Inf。
//
// 构建： cd ~/ws/wsGpu && bash build.sh test_thermo
// 运行： ./bin/test_thermo [caseDir] [timeDir]

#include "wsfv.h"
#include "wsthermo.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

// --------------------------------------------------------------------------
// 最简 OF7 ASCII 标量场读取（只取 internalField，支持 uniform / nonuniform）
// --------------------------------------------------------------------------
static const char* skipWs(const char* p)
{
    while (*p && std::isspace((unsigned char)*p)) ++p;
    return p;
}

std::vector<double> readField(const std::string& path)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::printf("  [open fail] %s\n", path.c_str()); return {}; }
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

    size_t k = s.find("internalField");
    if (k == std::string::npos) return {};
    const char* p = s.c_str() + k;

    // 先跳过标签本身 internalField
    while (*p && !std::isspace((unsigned char)*p)) ++p;
    p = skipWs(p);

    char kind[32] = {0};
    int kl = 0;
    while (*p && !std::isspace((unsigned char)*p) && kl < 31) kind[kl++] = *p++;
    kind[kl] = 0;

    std::vector<double> out;
    if (std::strcmp(kind, "uniform") == 0)
    {
        out.push_back(std::strtod(p, nullptr));
        return out;
    }

    // nonuniform List<scalar>  N  ( ... )：先 skipWs，再跳过 List<scalar> 标记读单元数
    p = skipWs(p);
    while (*p && !std::isspace((unsigned char)*p)) ++p;
    p = skipWs(p);
    int n = (int)std::strtol(p, nullptr, 10);
    const char* q = strchr(p, '(');
    if (!q || n <= 0) return out;
    ++q;
    out.reserve(n);
    for (int i = 0; i < n; ++i)
    {
        out.push_back(std::strtod(q, const_cast<char**>(&q)));
    }
    return out;
}

// --------------------------------------------------------------------------
// 误差统计
// --------------------------------------------------------------------------
struct CmpRes
{
    int n = 0;
    double maxAbs = 0.0, maxRel = 0.0, medAbs = 0.0;
};

CmpRes compare(const std::vector<double>& ref, const std::vector<double>& out)
{
    CmpRes r;
    r.n = std::min(ref.size(), out.size());
    std::vector<double> abs;
    abs.reserve(r.n);
    for (int i = 0; i < r.n; ++i)
    {
        const double d = std::fabs(out[i] - ref[i]);
        abs.push_back(d);
        r.maxAbs = std::max(r.maxAbs, d);
        if (std::fabs(ref[i]) > 1e-30) r.maxRel = std::max(r.maxRel, d / std::fabs(ref[i]));
    }
    std::sort(abs.begin(), abs.end());
    if (r.n > 0) r.medAbs = abs[r.n / 2];
    return r;
}

void printCmp(const char* label, const CmpRes& r, double relExpect = 1e-8)
{
    std::printf("  %-22s n=%-6d maxAbs=%-12.4e maxRel=%-12.4e medAbs=%-12.4e %s\n",
                label, r.n, r.maxAbs, r.maxRel, r.medAbs,
                r.maxRel <= relExpect ? "[ok]" : "[check]");
}

bool finiteVec(const std::vector<double>& v)
{
    for (double x : v) if (!std::isfinite(x)) return false;
    return true;
}

// 计时：host 稳态时钟 + 设备同步，返回 {平均 µs, 中位 µs}
template <class F>
std::pair<double, double> bench(F fn, int warmup, int reps)
{
    using clock = std::chrono::steady_clock;
    for (int w = 0; w < warmup; ++w) fn();
    ws::devSync();

    std::vector<double> ms(reps);
    for (int k = 0; k < reps; ++k)
    {
        const auto t0 = clock::now();
        fn();
        ws::devSync();
        const auto t1 = clock::now();
        ms[k] = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    std::vector<double> s = ms;
    std::sort(s.begin(), s.end());
    double avg = 0.0;
    for (double x : ms) avg += x;
    avg /= reps;
    return {avg * 1000.0, s[reps / 2] * 1000.0};  // ms -> µs
}

}  // namespace

static void stage(const char* m) { std::fprintf(stderr, "[stage] %s\n", m); std::fflush(stderr); }

int main(int argc, char** argv)
{
    const std::string caseDir = argc > 1 ? argv[1] : std::string("~/ws/wsGpu/ref/case");
    const std::string timeDir = argc > 2 ? argv[2] : std::string("0.0019616331");
    const fs::path base = fs::path(caseDir) / timeDir;
    std::printf("== S5 thermo self-test ==\ncase=%s time=%s\n", caseDir.c_str(), timeDir.c_str());

    // ---- 读黄金场 ----
    std::vector<double> hp  = readField((base / "p").string());
    std::vector<double> hT  = readField((base / "T").string());
    std::vector<double> hw  = readField((base / "w").string());
    std::vector<double> hCp = readField((base / "Cp").string());
    std::vector<double> hL  = readField((base / "L").string());
    std::vector<double> hS  = readField((base / "S").string());
    std::vector<double> hTs = readField((base / "TSat").string());
    std::vector<double> hRho=readField((base / "rho").string());
    const int n = (int)hp.size();
    std::printf("cells=%d  (T=%zu w=%zu Cp=%zu L=%zu S=%zu TSat=%zu rho=%zu)\n",
                n, hT.size(), hw.size(), hCp.size(), hL.size(), hS.size(),
                hTs.size(), hRho.size());
    if (n == 0) { std::printf("no reference field, abort\n"); return 1; }
    stage("fields read");

    // ---- device 输入 ----
    double *dp, *dT, *dw, *dCp, *dL, *dS, *dTsat;
    dp = ws::devAllocN<double>(n); dT = ws::devAllocN<double>(n);
    dw = ws::devAllocN<double>(n); dCp = ws::devAllocN<double>(n);
    dL = ws::devAllocN<double>(n); dS = ws::devAllocN<double>(n);
    dTsat = ws::devAllocN<double>(n);
    ws::devH2D(dp, hp.data(), n * 8);  ws::devH2D(dT, hT.data(), n * 8);
    ws::devH2D(dw, hw.data(), n * 8);
    ws::devH2D(dCp, hCp.data(), n * 8); ws::devH2D(dTsat, hTs.data(), n * 8);

    // ---- device 输出 ----
    double *dh, *dcp, *ds, *drhoG, *dpsiG, *dmuG, *daG, *dtsat, *ddpsdT;
    dh = ws::devAllocN<double>(n);   dcp = ws::devAllocN<double>(n);
    ds = ws::devAllocN<double>(n);   drhoG = ws::devAllocN<double>(n);
    dpsiG = ws::devAllocN<double>(n); dmuG = ws::devAllocN<double>(n);
    daG = ws::devAllocN<double>(n);  dtsat = ws::devAllocN<double>(n);
    ddpsdT = ws::devAllocN<double>(n);

    ws::gasPropsPts(n, dp, dT, dh, dcp, ds, drhoG, dpsiG, dmuG, daG, dtsat, ddpsdT);

    std::vector<double> oh(n), ocp(n), os(n), orhoG(n), opsiG(n), omuG(n), oaG(n),
                        otsat(n), odpsdT(n);
    ws::devD2H(oh.data(), dh, n * 8);     ws::devD2H(ocp.data(), dcp, n * 8);
    ws::devD2H(os.data(), ds, n * 8);     ws::devD2H(orhoG.data(), drhoG, n * 8);
    ws::devD2H(opsiG.data(), dpsiG, n * 8); ws::devD2H(omuG.data(), dmuG, n * 8);
    ws::devD2H(oaG.data(), daG, n * 8);   ws::devD2H(otsat.data(), dtsat, n * 8);
    ws::devD2H(odpsdT.data(), ddpsdT, n * 8);
    ws::devSync();
    stage("gasProps done");

    // 混合修正 L/S/rhoMix（设备内核，口径同 wetSteamSystem::L()/S()/correct()）
    double* dRhoMix = ws::devAllocN<double>(n);
    ws::mixPropsPts(n, dp, dT, dtsat, dcp, ds, dw, dL, dS, dRhoMix);
    std::vector<double> oL(n), oS(n), oRhoMix(n);
    ws::devD2H(oL.data(), dL, n * 8);     ws::devD2H(oS.data(), dS, n * 8);
    ws::devD2H(oRhoMix.data(), dRhoMix, n * 8);
    ws::devSync();

    std::printf("\n-- 1) gasPropsPts / mixPropsPts vs 黄金场 --\n");
    printCmp("Cp", compare(hCp, ocp), 1e-8);
    printCmp("TSat", compare(hTs, otsat), 1e-8);
    printCmp("L", compare(hL, oL), 1e-8);
    printCmp("S", compare(hS, oS), 1e-8);
    printCmp("rho(滞后)", compare(hRho, oRhoMix), 1e-3);

    // ---- T 反解：h(p,T) -> T，初值用场 T ----
    double* dTinv = ws::devAllocN<double>(n);
    ws::devH2D(dTinv, hT.data(), n * 8);
    ws::invertTPts(n, dp, dh, dTinv);
    std::vector<double> Tinv(n);
    ws::devD2H(Tinv.data(), dTinv, n * 8);
    ws::devSync();
    stage("invertT done");
    std::printf("\n-- 2) invertTPts --\n");
    printCmp("T(反解)", compare(hT, Tinv), 1e-8);

    // 扰动焓反解：验证 Newton 确实迭代（不是原样返回初值）
    std::vector<double> hePert(n), TPert = hT;
    for (int i = 0; i < n; ++i) hePert[i] = oh[i] - 2.0e5;
    double* dhePert = ws::devAllocN<double>(n);
    double* dTPert = ws::devAllocN<double>(n);
    ws::devH2D(dhePert, hePert.data(), n * 8);
    ws::devH2D(dTPert, TPert.data(), n * 8);
    ws::invertTPts(n, dp, dhePert, dTPert);
    ws::devD2H(TPert.data(), dTPert, n * 8);
    ws::devSync();
    {
        double dMin = 1e30, dMax = -1e30; int neg = 0;
        for (int i = 0; i < n; ++i)
        {
            const double d = TPert[i] - hT[i];
            dMin = std::min(dMin, d); dMax = std::max(dMax, d);
            if (d < 0) ++neg;
        }
        std::printf("  扰动 he=-200kJ/kg: max|ΔT|=%.4e 最小ΔT=%.4e 降温单元=%d/%d\n",
                    std::max(-dMin, dMax), dMin, neg, n);
    }

    // ---- 平衡 psi：heMix = h_g - w*L ----
    std::vector<double> heMix(n);
    for (int i = 0; i < n; ++i) heMix[i] = oh[i] - hw[i] * oL[i];
    double* dheMix = ws::devAllocN<double>(n);
    double* dpsi = ws::devAllocN<double>(n);
    ws::devH2D(dheMix, heMix.data(), n * 8);
    ws::eqPsiPts(n, dp, dw, dheMix, dpsiG, dpsi);
    std::vector<double> psiEq(n);
    ws::devD2H(psiEq.data(), dpsi, n * 8);
    ws::devSync();
    stage("eqPsi done");

    std::printf("\n-- 3) eqPsiPts（无写盘场，报统计 + 界内检查）--\n");
    {
        double mn = 1e30, mx = -1e30, sum = 0.0;
        int atLo = 0, atHi = 0, outOfBound = 0;
        for (int i = 0; i < n; ++i)
        {
            mn = std::min(mn, psiEq[i]); mx = std::max(mx, psiEq[i]);
            sum += psiEq[i];
            const double lo = opsiG[i], hi = 20.0 * opsiG[i];
            if (psiEq[i] <= lo * (1 + 1e-12)) ++atLo;
            if (psiEq[i] >= hi * (1 - 1e-12)) ++atHi;
            if (psiEq[i] < lo || psiEq[i] > hi) ++outOfBound;
        }
        std::printf("  psi: min=%.6e mean=%.6e max=%.6e\n", mn, sum / n, mx);
        std::printf("  压下界(=psiG)=%d  压上界(=20psiG)=%d  越界=%d  finite=%d\n",
                    atLo, atHi, outOfBound, finiteVec(psiEq));
    }

    // ---- 液相 ----
    double *dmuL, *daL, *drhoL;
    dmuL = ws::devAllocN<double>(n); daL = ws::devAllocN<double>(n);
    drhoL = ws::devAllocN<double>(n);
    ws::liquidPropsPts(n, dp, dT, dmuL, daL, drhoL);
    std::vector<double> muL(n), aL(n), rhoL(n);
    ws::devD2H(muL.data(), dmuL, n * 8); ws::devD2H(aL.data(), daL, n * 8);
    ws::devD2H(rhoL.data(), drhoL, n * 8);
    ws::devSync();
    stage("liquid done");
    std::printf("\n-- 4) liquidPropsPts（无写盘场，报统计）--\n");
    {
        auto stat = [&](const char* lab, const std::vector<double>& v) {
            double mn = 1e30, mx = -1e30, s = 0.0;
            for (double x : v) { mn = std::min(mn, x); mx = std::max(mx, x); s += x; }
            std::printf("  %-8s min=%.6e mean=%.6e max=%.6e finite=%d\n",
                        lab, mn, s / n, mx, finiteVec(v));
        };
        stat("muL", muL); stat("alphaL", aL); stat("rhoL", rhoL);
    }

    // ---- HEM 凝结闭合（dt=1e-7, wTau=1e-4, wMax=0.4, wRateMax=1e6，同算例 thermophysicalProperties）----
    double* dwOut = ws::devAllocN<double>(n);
    ws::devH2D(dwOut, hw.data(), n * 8);
    ws::hemCondensePts(n, dp, dtsat, dL, dheMix, dwOut,
                       1e-7, 1e-4, 0.4, 1e6);
    std::vector<double> wOut(n);
    ws::devD2H(wOut.data(), dwOut, n * 8);
    ws::devSync();
    stage("HEM done");
    std::printf("\n-- 5) hemCondensePts --\n");
    {
        double mn = 1e30, mx = -1e30, dwMax = 0.0;
        int over = 0;
        for (int i = 0; i < n; ++i)
        {
            mn = std::min(mn, wOut[i]); mx = std::max(mx, wOut[i]);
            dwMax = std::max(dwMax, std::fabs(wOut[i] - hw[i]));
            if (wOut[i] < -1e-12 || wOut[i] > 0.4 + 1e-12) ++over;
        }
        std::printf("  w: min=%.6e max=%.6e  max|dw|=%.6e  越界=%d  finite=%d\n",
                    mn, mx, dwMax, over, finiteVec(wOut));
    }

    // ---- Wilson 判据修正（WilsonLine=0.97 → wCrit=0.03；隐式标量方程由 poc/S3/S4 求解）----
    double* dWils = ws::devAllocN<double>(n);
    ws::devH2D(dWils, hw.data(), n * 8);
    ws::wilsonUpdatePts(n, dp, dT, dtsat, dcp, dL, dWils, 0.03);
    std::vector<double> wWilson(n);
    ws::devD2H(wWilson.data(), dWils, n * 8);
    ws::devSync();
    stage("Wilson done");
    std::printf("\n-- 5b) wilsonUpdatePts（wCrit=0.03）--\n");
    {
        int trig = 0, bad = 0;
        double dwMax = 0.0, mn = 1e30, mx = -1e30;
        for (int i = 0; i < n; ++i)
        {
            const double weq = hw[i] + (1.0 - hw[i]) * ocp[i] * (otsat[i] - hT[i]) / oL[i];
            const double expect = (weq > 0.03) ? weq : hw[i];
            if (std::fabs(wWilson[i] - expect) > 1e-12 * std::max(1.0, std::fabs(expect))) ++bad;
            if (weq > 0.03) ++trig;
            dwMax = std::max(dwMax, std::fabs(wWilson[i] - hw[i]));
            mn = std::min(mn, wWilson[i]); mx = std::max(mx, wWilson[i]);
        }
        std::printf("  w: min=%.6e max=%.6e  触发 weq>wCrit=%d/%d  max|dw|=%.6e  不符点=%d  finite=%d\n",
                    mn, mx, trig, n, dwMax, bad, finiteVec(wWilson));
    }

    // ---- 旧内核 libwsgpu.so 交叉比对 ----
    // 注：旧库经未定义 CUDA 符号挂到本进程 libcudart 上，在本环境 dlopen 后会段错误，
    // 故默认跳过；需要旧库交叉比对时显式 WS_RUN_OLD=1 再运行。
    std::printf("\n-- 6) 旧 host 内核 libwsgpu.so 交叉比对 --\n");
    const std::string oldLib = std::string(getenv("HOME") ? getenv("HOME") : "")
                             + "/ws/gpuThermo/libwsgpu.so";
    void* h = nullptr;
    if (getenv("WS_RUN_OLD") != nullptr)
    {
        h = dlopen(oldLib.c_str(), RTLD_NOW | RTLD_LOCAL);
    }
    if (!h)
    {
        std::printf("  [skip] %s%s\n", oldLib.c_str(),
                    getenv("WS_RUN_OLD") ? dlerror() : " (默认跳过，WS_RUN_OLD=1 开启)");
    }
    else
    {
        using propsFn = void (*)(int, const double*, const double*,
                                  double*, double*, double*, double*, double*, double*);
        using invFn    = void (*)(int, const double*, const double*, double*);
        using mixFn    = void (*)(int, const double*, const double*, const double*,
                                  double*, double*, double*, double*);
        using psiFn    = void (*)(int, const double*, const double*, const double*,
                                  double*, double*, double*);

        auto props = (propsFn)dlsym(h, "wsgpu_props");
        auto invert= (invFn)dlsym(h, "wsgpu_invertT");
        auto mix   = (mixFn)dlsym(h, "wsgpu_mix");
        auto psi   = (psiFn)dlsym(h, "wsgpu_psi");

        std::vector<double> oH(n), oCp(n), oS(n), oTs(n), oPsi(n), oV(n);
        if (props)
        {
            props(n, hp.data(), hT.data(), oH.data(), oCp.data(), oS.data(),
                  oTs.data(), oV.data(), oPsi.data());
            printCmp("old h",  compare(oh, oH));
            printCmp("old cp", compare(ocp, oCp));
            printCmp("old s",  compare(os, oS));
            printCmp("old Tsat", compare(otsat, oTs));
            printCmp("old psi(无夹逼)", compare(opsiG, oPsi));
        }
        std::vector<double> oldT = hT;
        if (invert) { invert(n, hp.data(), oh.data(), oldT.data()); printCmp("old T", compare(Tinv, oldT)); }

        std::vector<double> oRhoM(n), oSM(n), oLM(n), oTM(n);
        if (mix)
        {
            mix(n, hp.data(), hT.data(), hw.data(), oRhoM.data(), oSM.data(),
                oLM.data(), oTM.data());
            printCmp("old mix rho", compare(oRhoMix, oRhoM));
            printCmp("old mix S",  compare(oS, oSM));
            printCmp("old mix L",  compare(oL, oLM));
        }
        std::vector<double> oPsiM(n), oRhoPs(n), oHeM(n);
        if (psi)
        {
            psi(n, hp.data(), hT.data(), hw.data(), oPsiM.data(), oRhoPs.data(), oHeM.data());
            std::printf("  old eqPsi vs new eqPsi: maxAbs=%.4e maxRel=%.4e\n",
                        compare(psiEq, oPsiM).maxAbs, compare(psiEq, oPsiM).maxRel);
        }
        dlclose(h);
    }

    // ---- 计时 ----
    std::printf("\n-- 7) 计时（warmup 50，reps 200，n=%d）--\n", n);
    auto benchRow = [&](const char* lab, auto fn) {
        auto [avg, med] = bench(fn, 50, 200);
        std::printf("  %-18s avg=%8.2f µs  median=%8.2f µs  %6.2f ns/cell\n",
                    lab, avg, med, avg * 1000.0 / n);
    };
    benchRow("gasProps", [&] { ws::gasPropsPts(n, dp, dT, dh, dcp, ds, drhoG, dpsiG,
                                               dmuG, daG, dtsat, ddpsdT); });
    benchRow("invertT",  [&] { ws::invertTPts(n, dp, dh, dTinv); });
    benchRow("liquidProps", [&] { ws::liquidPropsPts(n, dp, dT, dmuL, daL, drhoL); });
    benchRow("eqPsi",    [&] { ws::eqPsiPts(n, dp, dw, dheMix, dpsiG, dpsi); });
    benchRow("hemCondense", [&] { ws::hemCondensePts(n, dp, dtsat, dL, dheMix, dwOut,
                                                    1e-7, 1e-4, 0.4, 1e6); });
    benchRow("wilsonUpdate", [&] { ws::wilsonUpdatePts(n, dp, dT, dtsat, dcp, dL, dWils, 0.03); });

    // ---- 极端/边界点 ----
    std::printf("\n-- 8) 极端点有限性检查 --\n");
    {
        const double pp[] = {1e3, 1e4, 1e5, 2e6, 3e6};
        const double tt[] = {273.15, 300.0, 450.0, 623.15};
        const double ww[] = {0.0, 0.5, 0.95, 0.99};
        const int m = 5 * 4 * 4;
        std::vector<double> ep(m), eT(m), ew(m), ehe(m);
        for (int i = 0; i < m; ++i)
        {
            ep[i] = pp[i % 5]; eT[i] = tt[(i / 5) % 4]; ew[i] = ww[(i / 20) % 4];
            ehe[i] = -1.0e6;
        }
        double *dp2, *dT2, *dw2, *dhe2, *dpsi2, *dout, *dout2, *dout3;
        dp2 = ws::devAllocN<double>(m); dT2 = ws::devAllocN<double>(m);
        dw2 = ws::devAllocN<double>(m); dhe2 = ws::devAllocN<double>(m);
        dpsi2 = ws::devAllocN<double>(m);
        dout = ws::devAllocN<double>(m); dout2 = ws::devAllocN<double>(m);
        dout3 = ws::devAllocN<double>(m);
        ws::devH2D(dp2, ep.data(), m * 8); ws::devH2D(dT2, eT.data(), m * 8);
        ws::devH2D(dw2, ew.data(), m * 8); ws::devH2D(dhe2, ehe.data(), m * 8);

        ws::gasPropsPts(m, dp2, dT2, dout, dout2, dout3, dout, dout2, dout3,
                        dout, dout2, dout3);
        ws::devD2H(ep.data(), dout, m * 8);
        ws::invertTPts(m, dp2, dout3, dT2);
        ws::liquidPropsPts(m, dp2, dT2, dout, dout2, dout3);
        ws::eqPsiPts(m, dp2, dw2, dhe2, dout2, dpsi2);
        ws::hemCondensePts(m, dp2, dT2, dout3, dhe2, dw2, 1e-7, 1e-4, 0.4, 1e6);
        ws::wilsonUpdatePts(m, dp2, dT2, dT2, dout2, dout3, dw2, 0.03);
        ws::devSync();

        int bad = 0;
        std::vector<double> chk(m);
        ws::devD2H(chk.data(), dpsi2, m * 8); if (!finiteVec(chk)) ++bad;
        ws::devD2H(chk.data(), dw2, m * 8);  if (!finiteVec(chk)) ++bad;
        std::printf("  极端点 m=%d  非有限输出=%d  %s\n", m, bad, bad == 0 ? "[ok]" : "[FAIL]");

        ws::devFree(dp2); ws::devFree(dT2); ws::devFree(dw2); ws::devFree(dhe2);
        ws::devFree(dpsi2); ws::devFree(dout); ws::devFree(dout2); ws::devFree(dout3);
    }

    // 清理
    ws::devFree(dp); ws::devFree(dT); ws::devFree(dw); ws::devFree(dCp);
    ws::devFree(dL); ws::devFree(dS); ws::devFree(dTsat);
    ws::devFree(dh); ws::devFree(dcp); ws::devFree(ds); ws::devFree(drhoG);
    ws::devFree(dpsiG); ws::devFree(dmuG); ws::devFree(daG);
    ws::devFree(dtsat); ws::devFree(ddpsdT);
    ws::devFree(dTinv); ws::devFree(dheMix); ws::devFree(dpsi);
    ws::devFree(dmuL); ws::devFree(daL); ws::devFree(drhoL); ws::devFree(dwOut);
    ws::devFree(dWils);
    ws::devFree(dRhoMix); ws::devFree(dhePert); ws::devFree(dTPert);

    std::printf("\n== done ==\n");
    return 0;
}
