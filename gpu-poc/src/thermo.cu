// thermo.cu -- S5 湿蒸汽物性 / T 反解 / 平衡 psi / HEM 凝结，设备常驻内核
// 直接读写 device 指针，无 host 拷贝。口径逐条对齐现行 12-16 源码：
//   * 气相 IF97 reg2meta：v/psi/h/cp/s（reg2meta.H）
//   * 饱和线：IAPWS95 牛顿反解（saturationIAPWS95.C，10 次、|f|<1e-4*p）
//   * 平衡 psi：沿平衡湿路径 FD（wetSteamSystem::correct()），w>1e-3 才差分，
//     回退 psiG/(1-w)，最后夹逼 [psiG, 20*psiG]
//   * 液相 H2O_IAPWS：mu/kappa/Cp/rhoSat（H2O_IAPWSI.H / .C）
//   * 输运夹逼：p∈[1e4,2e6]、T∈[273.15,623.15]、rho∈[1e-3,1e4]，粘度指数 [-50,50]
//   * HEM：a=dt/wTau（wTau≤SMALL 时 1e6），weq∈[0,wMax]，dw∈[-wRateMax,wRateMax]
#include "wsthermo.h"
#include "thermo_internal.h"

namespace ws {

namespace {

constexpr int BLK = 256;

// ---- 气相物性：(p,T) -> h/cp/s/rhoG/psiG/muG/alphaG/tsat/dpsdT ----
__global__ void k_gasProps(
    int n,
    const double* __restrict__ p,
    const double* __restrict__ T,
    double* __restrict__ h,
    double* __restrict__ cp,
    double* __restrict__ s,
    double* __restrict__ rhoG,
    double* __restrict__ psiG,
    double* __restrict__ muG,
    double* __restrict__ alphaG,
    double* __restrict__ tsat,
    double* __restrict__ dpsdT)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const double pi = p[i];
    const double Ti = T[i];
    const double v  = thermo::regV(pi, Ti);
    const double rho = 1.0 / v;
    const double psi = 1.0 / (pi * v);

    if (h)      h[i]      = thermo::regH(pi, Ti);
    if (cp)     cp[i]     = thermo::regCp(pi, Ti);
    if (s)      s[i]      = thermo::regS(pi, Ti);
    if (rhoG)   rhoG[i]   = rho;
    if (psiG)   psiG[i]   = psi;
    if (muG)    muG[i]    = thermo::gasMu(pi, Ti);
    if (alphaG) alphaG[i] = thermo::gasAlpha(pi, Ti);

    double Ts = 0.0;
    if (tsat)     { Ts = thermo::Tsat95(pi); tsat[i] = Ts; }
    if (dpsdT)    dpsdT[i] = thermo::dpsdT95(tsat ? Ts : thermo::Tsat95(pi));
}

// ---- T = TH(heGas, p)：OpenFOAM thermo 牛顿反解（T 为 in/out 初值） ----
__global__ void k_invertT(
    int n,
    const double* __restrict__ p,
    const double* __restrict__ heGas,
    double* __restrict__ T)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const double p_i = p[i];
    const double he  = heGas[i];
    const double T0 = T[i];
    const double tol = T0 * 1e-4;                 // generic thermo tol_ = 1e-4
    double Test = T0;
    double Tnew = T0;

    for (int it = 0; it < 100; ++it)              // maxIter = 100
    {
        Test = Tnew;
        const double F  = thermo::regH(p_i, Test);
        const double dF = thermo::regCp(p_i, Test);
        Tnew = thermo::dClamp(Test - (F - he) / dF, 273.15, 623.15);
        if (fabs(Tnew - Test) <= tol) break;
    }
    T[i] = Tnew;
}

// ---- 液相物性：(p,T) -> muL/alphaL/rhoL（H2O_IAPWS 口径） ----
__global__ void k_liquidProps(
    int n,
    const double* __restrict__ p,
    const double* __restrict__ T,
    double* __restrict__ muL,
    double* __restrict__ alphaL,
    double* __restrict__ rhoL)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const double Ti = T[i];
    const double mu  = thermo::liquidMu(Ti);
    const double kap = thermo::liquidKappa(Ti);
    const double cpL = thermo::liquidCp(Ti);

    if (muL)    muL[i]    = mu;
    if (alphaL) alphaL[i] = kap / cpL;            // liquidProperties::alphah = kappa/Cp
    if (rhoL)   rhoL[i]   = thermo::liquidRho(Ti);
}

// ---- 平衡湿蒸汽 psi（wetSteamSystem::correct() FD 口径，含 [psiG,20*psiG] 夹逼） ----
__global__ void k_eqPsi(
    int n,
    const double* __restrict__ p,
    const double* __restrict__ w,
    const double* __restrict__ heMix,
    const double* __restrict__ psiG,
    double* __restrict__ psi)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const double pi   = p[i];
    const double wi   = w[i];
    const double heM  = heMix[i];
    const double psiGi = psiG[i];

    const double p1 = fmax(pi, 1e4);
    const double dp = 1e-3 * p1;

    // rhoEq(pp)：沿平衡湿路径，wq 夹 [0,0.95]
    auto rhoEq = [&](double pp) -> double
    {
        const double Ts   = thermo::Tsat95(pp);
        const double rhog = thermo::regRho(pp, Ts);
        const double Hs   = thermo::regH(pp, Ts);
        const double Ls   = thermo::dpsdT95(Ts) * Ts / rhog;
        const double wq   = thermo::dClamp((Hs - heM) / Ls, 0.0, 0.95);
        return rhog / (1.0 - wq);
    };

    double psi_i = psiGi / (1.0 - wi);
    if (wi > 1e-3)
    {
        const double num = (rhoEq(p1 + dp) - rhoEq(p1)) / dp;
        if (num > thermo::OF_VSMALL) psi_i = num;
    }
    psi_i = thermo::dClamp(psi_i, psiGi, 20.0 * psiGi);
    psi[i] = psi_i;
}

// ---- 混合修正 L/S/rhoMix（wetSteamSystem::L()/S()/correct() 口径） ----
// L = Cp*(T-Tsat) + dpsdT(Tsat)*Ts/rhos, rhos = rho_g(p, Tsat)（不是 rho_g(p,T)）
// S = S_g - w*L/Ts ;  rhoMix = rho_g(p,T)/(1-w)
__global__ void k_mixProps(
    int n,
    const double* __restrict__ p,
    const double* __restrict__ T,
    const double* __restrict__ tsat,
    const double* __restrict__ cp,
    const double* __restrict__ sg,
    const double* __restrict__ w,
    double* __restrict__ L,
    double* __restrict__ S,
    double* __restrict__ rhoMix)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const double Ts   = tsat[i];
    const double rhos = thermo::regRho(p[i], Ts);
    const double Li   = cp[i] * (T[i] - Ts)
                      + thermo::dpsdT95(Ts) * Ts / rhos;
    if (L)      L[i] = Li;
    if (S)      S[i] = sg[i] - w[i] * Li / Ts;
    if (rhoMix) rhoMix[i] = thermo::regRho(p[i], T[i]) / (1.0 - w[i]);
}

// ---- Wilson 平衡湿度修正（condensationWilson::correct 判据段） ----
__global__ void k_wilsonUpdate(
    int n,
    const double* __restrict__ p,
    const double* __restrict__ T,
    const double* __restrict__ tsat,
    const double* __restrict__ cp,
    const double* __restrict__ L,
    double* __restrict__ w,
    double wCrit)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const double weq = w[i] + (1.0 - w[i]) * cp[i] * (tsat[i] - T[i]) / L[i];
    if (weq > wCrit) w[i] = weq;
}

// ---- HEM 凝结闭合：逐点更新 w（backward Euler，单调有界） ----
__global__ void k_hemCondense(
    int n,
    const double* __restrict__ p,
    const double* __restrict__ tsat,
    const double* __restrict__ L,
    const double* __restrict__ he,
    double* __restrict__ w,
    double dt, double wTau, double wMax, double wRateMax)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const double a = (wTau > thermo::OF_SMALL) ? dt / wTau : 1e6;
    const double Li = L[i];
    double wi = w[i];

    if (Li > thermo::OF_SMALL)
    {
        const double hs  = thermo::regH(p[i], tsat[i]);   // Hs(p, Tsat)
        const double weq = thermo::dClamp((hs - he[i]) / Li, 0.0, wMax);
        const double wn = (wi + a * weq) / (1.0 + a);
        const double dw  = thermo::dClamp(wn - wi, -wRateMax, wRateMax);
        wi += dw;
    }
    w[i] = wi;
}

}  // namespace

// ===========================================================================
// 设备常驻接口（device 指针，直接启动内核）
// ===========================================================================

void gasPropsPts(int n, const double* p, const double* T,
                 double* h, double* cp, double* s, double* rhoG, double* psiG,
                 double* muG, double* alphaG, double* tsat, double* dpsdT)
{
    if (n <= 0) return;
    const int grd = (n + BLK - 1) / BLK;
    k_gasProps<<<grd, BLK>>>(n, p, T, h, cp, s, rhoG, psiG, muG, alphaG, tsat, dpsdT);
}

void invertTPts(int n, const double* p, const double* heGas, double* T)
{
    if (n <= 0) return;
    const int grd = (n + BLK - 1) / BLK;
    k_invertT<<<grd, BLK>>>(n, p, heGas, T);
}

void liquidPropsPts(int n, const double* p, const double* T,
                    double* muL, double* alphaL, double* rhoL)
{
    if (n <= 0) return;
    const int grd = (n + BLK - 1) / BLK;
    k_liquidProps<<<grd, BLK>>>(n, p, T, muL, alphaL, rhoL);
}

void eqPsiPts(int n, const double* p, const double* w, const double* heMix,
              const double* psiG, double* psi)
{
    if (n <= 0) return;
    const int grd = (n + BLK - 1) / BLK;
    k_eqPsi<<<grd, BLK>>>(n, p, w, heMix, psiG, psi);
}

void mixPropsPts(int n, const double* p, const double* T, const double* tsat,
                 const double* cp, const double* sg, const double* w,
                 double* L, double* S, double* rhoMix)
{
    if (n <= 0) return;
    const int grd = (n + BLK - 1) / BLK;
    k_mixProps<<<grd, BLK>>>(n, p, T, tsat, cp, sg, w, L, S, rhoMix);
}

void hemCondensePts(int n, const double* p, const double* tsat, const double* L,
                    const double* he, double* w, double dt, double wTau,
                    double wMax, double wRateMax)
{
    if (n <= 0) return;
    const int grd = (n + BLK - 1) / BLK;
    k_hemCondense<<<grd, BLK>>>(n, p, tsat, L, he, w, dt, wTau, wMax, wRateMax);
}

void wilsonUpdatePts(int n, const double* p, const double* T, const double* tsat,
                     const double* cp, const double* L, double* w, double wCrit)
{
    if (n <= 0) return;
    const int grd = (n + BLK - 1) / BLK;
    k_wilsonUpdate<<<grd, BLK>>>(n, p, T, tsat, cp, L, w, wCrit);
}

}  // namespace ws
