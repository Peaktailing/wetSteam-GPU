// wsthermo.h -- 湿蒸汽物性 / T 反解 / 平衡 psi / HEM 凝结，设备常驻 CUDA 内核接口
// 依据 ~/ws/gpuThermo/kern.cu 的设备内核，按现行 12-16 源码 (~/ws/wetSteamFoam) 对齐：
//   1) Tsat: saturationCurve = IAPWS95 Newton 反解（不是 IF97 闭式）
//   2) 平衡 psi 有限差分后夹逼到 [psiG, 20*psiG]
//   3) 混合修正口径：rho=rho_g/(1-w), S=S_g - w*L/Ts, L=Cp*(T-Tsat)+dpsdT(Tsat)*Ts/rho_g(p,Tsat),
//      mu=(1-w)*mu_g + w*mu_l, alpha=(1-w)*alpha_g + w*alpha_l
//
// 所有函数对 device 指针的 n 个点（单元或边界面）逐点计算；输出指针允许为 nullptr。
#ifndef WSTHERMO_H
#define WSTHERMO_H

namespace ws {

// (p,T) -> 气相物性: 任意输出指针可为 nullptr
//   h: 气相显焓 h_g(p,T) [J/kg]（与 OpenFOAM thermo 的 he 一致，参考态同 IAPWSIF97metaGas）
//   cp, s: 定压比热 / 熵;  rhoG: 气相密度;  psiG: 气相压缩性 (1/(p*v)? 同 thermo.psi())
//   muG, alphaG: 气相动力粘度 / 热扩散系数(alphaEff 里的 alpha=kappa/Cp)
//   tsat: 饱和温度 T_sat(p) (IAPWS95 牛顿反解);  dpsdT: d(p_sat)/dT 在 T=tsat 处的值
void gasPropsPts(int n, const double* p, const double* T,
                 double* h, double* cp, double* s, double* rhoG, double* psiG,
                 double* muG, double* alphaG, double* tsat, double* dpsdT);

// T = TH(heGas, p)（OpenFOAM thermo 的 T(he,p) 牛顿反解）; T 为 in/out 初值
void invertTPts(int n, const double* p, const double* heGas, double* T);

// 液相物性（wetSteamSystem::liquidThermo，liquidProperties H2O 口径）
void liquidPropsPts(int n, const double* p, const double* T,
                    double* muL, double* alphaL, double* rhoL);

// 混合修正 L/S/rhoMix（wetSteamSystem::L()/S()/correct() 口径）:
//   L = Cp*(T-Tsat) + dpsdT(Tsat)*Ts/rho_g(p,Tsat);  S = S_g - w*L/Ts;
//   rhoMix = rho_g(p,T)/(1-w)；输出指针可为 nullptr
void mixPropsPts(int n, const double* p, const double* T, const double* tsat,
                 const double* cp, const double* sg, const double* w,
                 double* L, double* S, double* rhoMix);

// 平衡湿蒸汽 psi（wetSteamSystem::correct 的 FD 口径, 含夹逼 [psiG, 20*psiG]）
//   p,w,heMix(=输运的 h = h_g - w*L),psiG 输入; psi 输出
void eqPsiPts(int n, const double* p, const double* w, const double* heMix,
              const double* psiG, double* psi);

// condensationHEM::correct 逐单元更新 w（backward Euler, 单调有界）:
//   weq = clamp((Hs(p,tsat) - he)/L, 0, wMax); wn = (w + a*weq)/(1+a), a = dt/wTau;
//   dw = clamp(wn - w, -wRateMax, wRateMax); w += dw
// 逐点量: p, tsat, L, he (混合物焓), w in/out
// 注：冻结算例实际选的是 Wilson（不是 HEM）；本内核保留备用，主线不调用。
void hemCondensePts(int n, const double* p, const double* tsat, const double* L,
                    const double* he, double* w, double dt, double wTau,
                    double wMax, double wRateMax);

// condensationWilson::correct 的平衡湿度修正（Wilson 线之后的饱和判据）:
//   weq = w + (1 - w)*Cp*(tsat - T)/L;  若 weq > wCrit 则 w = weq
//   wCrit = 1 - WilsonLine（dict: WilsonLine 0.97 → wCrit 0.03）
// w 的隐式标量方程（fvm::ddt(rho,w)+fvm::div(phi,w)）由 poc/S3/S4 装配求解，本内核只做
// Wilson 判据之后的逐点 weq 更新。p 当前未参与公式，保留参数以对齐上游调用。
void wilsonUpdatePts(int n, const double* p, const double* T, const double* tsat,
                     const double* cp, const double* L, double* w, double wCrit);

}  // namespace ws

#endif  // WSTHERMO_H