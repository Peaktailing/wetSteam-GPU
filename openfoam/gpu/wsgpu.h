// C ABI for the wet-steam GPU property backend (libwsgpu.so)
// All arrays are host (pageable) double/int buffers of length n = number of cells.
#ifndef WSGPU_H
#define WSGPU_H

#ifdef __cplusplus
extern "C" {
#endif

// p,T -> h (sensible enthalpy), Cp, S (gas), Tsat, optional v (specific volume) / psi (1/(p v))
void wsgpu_props(int n, const double* p, const double* T,
                 double* h, double* cp, double* s, double* Ts,
                 double* v, double* psi);

// T = TH(he, p) : Newton inversion identical to OpenFOAM thermo::T(...), T is in/out (T0)
void wsgpu_invertT(int n, const double* p, const double* he, double* T);

// HEM condensation closure: w in/out (backward Euler on dw/dt = (weq-w)/wTau)
void wsgpu_hem(int n, const double* p, const double* he, const double* Ts,
               const double* L, double* w,
               double dt, double wTau, double wMax, double wRateMax);

// wet mixture fields: rho = rho_g/(1-w), S = S_g - w*L/Ts, L, Ts (any output may be NULL except rho)
void wsgpu_mix(int n, const double* p, const double* T, const double* w,
               double* rho, double* S, double* L, double* Ts);

// equilibrium psi (FD along the wet path, as in wetSteamSystem::correct), rho = psi*p, he_mix
void wsgpu_psi(int n, const double* p, const double* T, const double* w,
               double* psi, double* rho, double* he);

// full per-cell thermo update: T from he, psi, mu, alphah (replaces hePsiThermo::calculate)
void wsgpu_calc(int n, const double* p, const double* he, double* T,
                double* psi, double* mu, double* alpha);

// boundary-patch variant: fixedT=1 -> he=H(p,T); fixedT=0 -> T=TH(he,p). he is in/out.
void wsgpu_patch(int n, const double* p, double* T, double* he,
                 int fixedT, double* psi, double* mu, double* alpha);

#ifdef __cplusplus
}
#endif

#endif
