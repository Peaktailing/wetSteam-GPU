// thermo_internal.h -- S5 设备内核共享常量与内联函数（仅被 src/thermo.cu 包含）
// 系数逐条取自现行 12-16 源码：
//   steamThermo/IF97/reg2meta.H            (气相 IF97 区域2 吉布斯能)
//   steamThermo/IF97/viscosity.H           (气相动力粘度)
//   steamThermo/IF97/conductivity.H         (气相导热系数)
//   saturationCurves/saturationIAPWS95/...  (IAPWS95 饱和线 ps/dpsdT/Ts 反解)
//   liquidProperties/H2O_IAPWS/...           (液相 mu/kappa/Cp/rhoSat)
// 夹逼与迭代判据保持与 CPU 源码一致，不改 eps、不改上下限。
#ifndef WSTHERMO_INTERNAL_H
#define WSTHERMO_INTERNAL_H

#include <cuda_runtime.h>
#include <cmath>

namespace ws {
namespace thermo {

// ---- IF97 reg2meta 常数（reg2meta.H） ----
constexpr double R       = 461.526;
constexpr double P_STAR  = 1e6;
constexpr double T_STAR  = 540.0;

__constant__ static const double n0[9] = {
    -0.96937268393049E+01,  0.10087275970006E+02, -0.56087911283020E-02,
    +0.71452738081455E-01, -0.40710498223928E+00,  0.14240819171444E+01,
    -0.43839511319450E+01, -0.28408632460772E+00,  0.21268463753307E-01 };
__constant__ static const int J0[9] = { 0, 1, -5, -4, -3, -2, -1, 2, 3 };

__constant__ static const double nr[13] = {
    -0.73362260186506E-02, -0.88223831943146E-01, -0.72334555213245E-01,
    -0.40813178534455E-02,  0.20097803380207E-02, -0.53045921898642E-01,
    -0.76190409086970E-02, -0.63498037657313E-02, -0.86043093028588E-01,
    +0.75321581522770E-02, -0.79238375446139E-02, -0.22888160778447E-03,
    -0.26456501482810E-02 };
__constant__ static const int Ir[13] = { 1, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5 };
__constant__ static const int Jr[13] = { 0, 2, 5, 11, 1, 7, 16, 4, 16, 7, 10, 9, 10 };

// ---- OpenFOAM-7 小量常量（scalar.H：SMALL=epsilon, VSMALL=double min） ----
constexpr double OF_SMALL  = 2.2204460492503131e-16;   // numeric_limits<double>::epsilon()
constexpr double OF_VSMALL = 2.2250738585072014e-308;  // numeric_limits<double>::min()

__device__ inline double dClamp(double x, double lo, double hi)
{
    return fmin(fmax(x, lo), hi);
}

// ---- 理想部分吉布斯能对 tau 的偏导（order=1 一阶，2 二阶） ----
__device__ inline double gamma0Tau(double p, double T, int order)
{
    const double tau = T_STAR / T;
    double g = 0.0;
    for (int i = 0; i < 9; ++i)
    {
        const double c = n0[i];
        const int J = J0[i];
        if (order == 1)      g += c * J * pow(tau, J - 1);
        else if (order == 2) g += c * J * (J - 1) * pow(tau, J - 2);
        else                  g += c * J * (J - 1) * (J - 2) * pow(tau, J - 3);
    }
    return g;
}

// ---- 残余部分吉布斯能对 pi 的偏导（order=0/1/2） ----
__device__ inline double gammarPi(double p, double T, int order)
{
    const double pi = p / P_STAR;
    const double tau5 = T_STAR / T - 0.5;
    double g = 0.0;
    for (int i = 0; i < 13; ++i)
    {
        const double c = nr[i];
        const int I = Ir[i];
        const int J = Jr[i];
        if (order == 0)      g += c * pow(pi, I) * pow(tau5, J);
        else if (order == 1) g += c * I * pow(pi, I - 1) * pow(tau5, J);
        else                 g += c * I * (I - 1) * pow(pi, I - 2) * pow(tau5, J);
    }
    return g;
}

// ---- 残余部分吉布斯能对 tau 的偏导（order=1/2） ----
__device__ inline double gammarTau(double p, double T, int order)
{
    const double pi = p / P_STAR;
    const double tau5 = T_STAR / T - 0.5;
    double g = 0.0;
    for (int i = 0; i < 13; ++i)
    {
        const double c = nr[i];
        const int I = Ir[i];
        const int J = Jr[i];
        if (order == 1)      g += c * pow(pi, I) * J * pow(tau5, J - 1);
        else if (order == 2) g += c * pow(pi, I) * J * (J - 1) * pow(tau5, J - 2);
        else                  g += c * pow(pi, I) * J * (J - 1) * (J - 2) * pow(tau5, J - 3);
    }
    return g;
}

// ---- IF97 气相导出量（reg2meta.H） ----
__device__ inline double regV(double p, double T)
{
    return R * T / p + R * T / P_STAR * gammarPi(p, T, 1);
}
__device__ inline double regRho(double p, double T) { return 1.0 / regV(p, T); }
__device__ inline double regPsi(double p, double T) { return 1.0 / (p * regV(p, T)); }
__device__ inline double regH(double p, double T)
{
    return R * T_STAR * gamma0Tau(p, T, 1) + R * T_STAR * gammarTau(p, T, 1);
}
__device__ inline double regCp(double p, double T)
{
    const double tau2 = T_STAR * T_STAR / (T * T);
    return -R * tau2 * gamma0Tau(p, T, 2) - R * tau2 * gammarTau(p, T, 2);
}
__device__ inline double regS(double p, double T)
{
    const double tau = T_STAR / T;
    const double pi = p / P_STAR;
    double g0 = log(pi);
    for (int i = 0; i < 9; ++i) g0 += n0[i] * pow(tau, J0[i]);
    double gr = 0.0;
    const double tau5 = T_STAR / T - 0.5;
    for (int i = 0; i < 13; ++i)
        gr += nr[i] * pow(pi, Ir[i]) * pow(tau5, Jr[i]);
    return R * (tau * gamma0Tau(p, T, 1) - g0)
         + R * (tau * gammarTau(p, T, 1) - gr);
}

// ---- IAPWS95 饱和线（saturationIAPWS95.C） ----
__device__ inline double ps95(double T)
{
    const double Tc = 647.096, pc = 22.064e6;
    const double a1 = -7.85951783, a2 = 1.84408259, a3 = -11.7866497,
                 a4 = 22.6807411, a5 = -15.9618719, a6 = 1.80122502;
    const double theta = 1.0 - T / Tc;
    const double th05 = sqrt(theta), th15 = theta * th05,
                 th30 = theta * theta * theta, th35 = th30 * th05,
                 th40 = th30 * theta, th75 = th40 * th35;
    return pc * exp(Tc / T * (a1 * theta + a2 * th15 + a3 * th30 + a4 * th35
                            + a5 * th40 + a6 * th75));
}

__device__ inline double dpsdT95(double T)
{
    const double Tc = 647.096, pc = 22.064e6;
    const double a1 = -7.85951783, a2 = 1.84408259, a3 = -11.7866497,
                 a4 = 22.6807411, a5 = -15.9618719, a6 = 1.80122502;
    const double theta = 1.0 - T / Tc;
    const double th05 = sqrt(theta), th15 = theta * th05,
                 th20 = theta * theta, th25 = th20 * th05,
                 th30 = th20 * theta, th35 = th30 * th05,
                 th40 = th20 * th20, th65 = th40 * th25,
                 th75 = th40 * th35;
    const double lnP = Tc / T * (a1 * theta + a2 * th15 + a3 * th30 + a4 * th35
                               + a5 * th40 + a6 * th75);
    const double p = pc * exp(lnP);
    return -p / T * (lnP + a1 + 1.5 * a2 * th05 + 3.0 * a3 * th20 + 3.5 * a4 * th25
                   + 4.0 * a5 * th30 + 7.5 * a6 * th65);
}

// Ts(p) 牛顿反解：初值 647.096，最多 10 次，|f| < 1e-4*p 即停（同 saturationIAPWS95.C）
__device__ inline double Tsat95(double p)
{
    double T = 647.096;
    for (int iter = 0; iter < 10; ++iter)
    {
        const double f = ps95(T) - p;
        if (fabs(f) < 1e-4 * p) break;
        T -= f / dpsdT95(T);
    }
    return T;
}

// ---- IF97 气相输运（viscosity.H / conductivity.H） ----
__device__ inline double muIF97(double rho, double T)
{
    const double Tc = 647.096, rhoc = 322.0, muStar = 1e-6;
    const double delta = rho / rhoc;
    const double tau = Tc / T;

    const double H0[4] = { 1.67752, 2.20462, 0.6366564, -0.241605 };
    double s = 0.0;
    for (int i = 0; i < 4; ++i) s += H0[i] * pow(tau, i);
    const double mu0 = 100.0 / sqrt(tau) / s;

    const double H1[6][7] = {
        { 5.20094E-1, 2.22531E-1, -2.81378E-1, 1.61913E-1, -3.25372E-2, 0.0,         0.0},
        { 8.50895E-2, 9.99115E-1, -9.06851E-1, 2.57399E-1,  0.0,        0.0,         0.0},
        {-1.08374,    1.88797,    -7.72479E-1, 0.0,         0.0,        0.0,         0.0},
        {-2.89555E-1, 1.26613,    -4.89837E-1, 0.0,         6.98452E-2, 0.0,        -4.35673E-3},
        { 0.0,        0.0,        -2.57040E-1, 0.0,         0.0,        8.72102E-3,  0.0},
        { 0.0,        1.20573E-1,  0.0,        0.0,         0.0,        0.0,        -5.93264E-4}
    };
    double s1 = 0.0;
    for (int i = 0; i < 6; ++i)
    {
        const double tau1 = pow(tau - 1.0, i);
        for (int j = 0; j < 7; ++j)
            if (H1[i][j] != 0.0) s1 += H1[i][j] * tau1 * pow(delta - 1.0, j);
    }
    const double arg = dClamp(delta * s1, -50.0, 50.0);   // [1216 guard] 指数夹逼
    return muStar * mu0 * exp(arg);
}

__device__ inline double lambdaIF97(double rho, double T)
{
    const double tau = T / 647.3, delta = rho / 317.7;
    const double a[4] = { 0.0102811, 0.0299621, 0.0156146, -0.00422464 };
    double lambda0 = 0.0;
    for (int i = 0; i < 4; ++i) lambda0 += a[i] * pow(tau, i);
    lambda0 *= sqrt(tau);
    const double b0 = -0.397070, b1 = 0.400302, b2 = 1.060000,
                 B1 = -0.171587, B2 = 2.392190;
    const double lambda1 = b0 + b1 * delta
        + b2 * exp(B1 * (delta + B2) * (delta + B2));
    return lambda0 + lambda1;
}

// 气相 mu(p,T)：传输层夹逼 [1216 guard]（IAPWSIF97TransportI.H）
__device__ inline double gasMu(double p, double T)
{
    const double p1 = dClamp(p, 1e4, 2e6);
    const double T1 = dClamp(T, 273.15, 623.15);
    double rho = regRho(p1, T1);
    rho = dClamp(rho, 1e-3, 1e4);
    return muIF97(rho, T1);
}

// 气相导热 kappa(p,T)：同样夹逼
__device__ inline double gasKappa(double p, double T)
{
    const double p1 = dClamp(p, 1e4, 2e6);
    const double T1 = dClamp(T, 273.15, 623.15);
    double rho = regRho(p1, T1);
    rho = dClamp(rho, 1e-3, 1e4);
    return lambdaIF97(rho, T1);
}

// 气相热扩散 alpha = kappa / Cp（transport_.alphah，Cp 不夹逼）
__device__ inline double gasAlpha(double p, double T)
{
    return gasKappa(p, T) / regCp(p, T);
}

// ---- 液相 H2O_IAPWS（mu/kappa/Cp 为 NSRDSfunc1/0，rho 为 IAPWS 饱和密度） ----
__device__ inline double liquidMu(double T)
{
    // NSRDSfunc1: ln mu = a + b/T + c ln T + d T^e
    const double a = -51.964, b = 3670.6, c = 5.7331,
                 d = -5.3495e-29, e = 10.0;
    return exp(a + b / T + c * log(T) + d * pow(T, e));
}

__device__ inline double liquidKappa(double T)
{
    // NSRDSfunc0: kappa = a0 + a1 T + a2 T^2 + a3 T^3 + a4 T^4 + a5 T^5
    const double a[6] = { -0.4267, 0.0056903, -8.0065e-06, 1.815e-09, 0.0, 0.0 };
    double Tp = 1.0, k = 0.0;
    for (int i = 0; i < 6; ++i) { k += a[i] * Tp; Tp *= T; }
    return k;
}

__device__ inline double liquidCp(double T)
{
    // NSRDSfunc0，系数同 H2O_IAPWS.C / stock OF7 H2O.C
    const double a[6] = {
        15341.1046350264, -116.019983347211, 0.451013044684985,
        -0.000783569247849015, 5.20127671384957e-07, 0.0 };
    double Tp = 1.0, c = 0.0;
    for (int i = 0; i < 6; ++i) { c += a[i] * Tp; Tp *= T; }
    return c;
}

__device__ inline double liquidRho(double T)
{
    // IAPWS_rhoSat（H2O_IAPWSI.H）
    const double Tc = 647.096, rhoc = 322.0;
    const double tau = fmax(1.0 - T / Tc, 0.0);
    const double tau1  = pow(tau, 1.0 / 3.0);
    const double tau2  = tau1 * tau1;
    const double tau5  = tau2 * tau1;
    const double tau11 = tau5 * tau5 * tau1;
    const double tau16 = tau11 * tau5;
    const double tau43 = tau16 * tau16 * tau11;
    const double tau110= pow(tau11, 10);
    return rhoc * (1.0 + 1.99274064 * tau1 + 1.09965342 * tau2
        - 0.510839303 * tau5 - 1.75493479 * tau16 - 45.5170352 * tau43
        - 6.74694450e5 * tau110);
}

}  // namespace thermo
}  // namespace ws

#endif  // WSTHERMO_INTERNAL_H
