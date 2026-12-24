// wetSteam GPU prototype: IAPWS-IF97 metastable props + TH inversion + HEM closure
// Validated against fields written by the CPU solver.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>
#include <algorithm>

// ---------------- IF97 reg2meta (device copy, coefficients identical to CPU) -------------
__device__ __constant__ double d_R      = 461.526;
__device__ __constant__ double d_pStar  = 1e6;
__device__ __constant__ double d_TStar  = 540.0;

__device__ __constant__ double d_n0[9] = {
    -0.96937268393049E+01,  0.10087275970006E+02, -0.56087911283020E-02,
    +0.71452738081455E-01, -0.40710498223928E+00,  0.14240819171444E+01,
    -0.43839511319450E+01, -0.28408632460772E+00,  0.21268463753307E-01 };
__device__ __constant__ int d_J0[9] = {0,1,-5,-4,-3,-2,-1,2,3};
__device__ __constant__ double d_nr[13] = {
    -0.73362260186506E-02, -0.88223831943146E-01, -0.72334555213245E-01,
    -0.40813178534455E-02,  0.20097803380207E-02, -0.53045921898642E-01,
    -0.76190409086970E-02, -0.63498037657313E-02, -0.86043093028588E-01,
    +0.75321581522770E-02, -0.79238375446139E-02, -0.22888160778447E-03,
    -0.26456501482810E-02 };
__device__ __constant__ int d_Ir[13] = {1,1,1,1,2,2,2,3,3,4,4,5,5};
__device__ __constant__ int d_Jr[13] = {0,2,5,11,1,7,16,4,16,7,10,9,10};

__device__ inline double gamma0_tau(double p, double T, int order)
{
    double tau = d_TStar/T;
    double g = 0.0;
    for (int i=0;i<9;i++)
    {
        double c = d_n0[i];
        int J = d_J0[i];
        if (order==1) g += c*J*pow(tau, J-1);
        else if (order==2) g += c*J*(J-1)*pow(tau, J-2);
        else g += c*J*(J-1)*(J-2)*pow(tau, J-3);
    }
    return g;
}

__device__ inline double gammar_pi(double p, double T, int order)
{
    double pi = p/d_pStar;
    double tau5 = d_TStar/T - 0.5;
    double g = 0.0;
    for (int i=0;i<13;i++)
    {
        double c = d_nr[i]; int I = d_Ir[i]; int J = d_Jr[i];
        if (order==0) g += c*pow(pi,I)*pow(tau5,J);
        else if (order==1) g += c*I*pow(pi,I-1)*pow(tau5,J);
        else g += c*I*(I-1)*pow(pi,I-2)*pow(tau5,J);
    }
    return g;
}

__device__ inline double gammar_tau(double p, double T, int order)
{
    double pi = p/d_pStar;
    double tau5 = d_TStar/T - 0.5;
    double g = 0.0;
    for (int i=0;i<13;i++)
    {
        double c = d_nr[i]; int I = d_Ir[i]; int J = d_Jr[i];
        if (order==1) g += c*pow(pi,I)*J*pow(tau5,J-1);
        else if (order==2) g += c*pow(pi,I)*J*(J-1)*pow(tau5,J-2);
        else g += c*pow(pi,I)*J*(J-1)*(J-2)*pow(tau5,J-3);
    }
    return g;
}

__device__ inline double gammar_pitau(double p, double T)
{
    double pi = p/d_pStar;
    double tau5 = d_TStar/T - 0.5;
    double g = 0.0;
    for (int i=0;i<13;i++)
    {
        double c = d_nr[i]; int I = d_Ir[i]; int J = d_Jr[i];
        g += c*I*pow(pi,I-1)*J*pow(tau5,J-1);
    }
    return g;
}

__device__ inline double reg_v(double p, double T)
{
    return d_R*T/p + d_R*T/d_pStar*gammar_pi(p,T,1);
}
__device__ inline double reg_psi(double p, double T)
{
    return 1.0/(p*reg_v(p,T));
}
__device__ inline double reg_h(double p, double T)
{
    return d_R*d_TStar*gamma0_tau(p,T,1) + d_R*d_TStar*gammar_tau(p,T,1);
}
__device__ inline double reg_s(double p, double T)
{
    double tau = d_TStar/T;
    // gamma0 = ln(pi) + sum n0 tau^J
    double pi = p/d_pStar;
    double g0 = log(pi);
    for (int i=0;i<9;i++) g0 += d_n0[i]*pow(tau, d_J0[i]);
    double gr = gammar_pi(p,T,0); // placeholder, replaced below
    gr = 0.0;
    double tau5 = d_TStar/T - 0.5;
    for (int i=0;i<13;i++) gr += d_nr[i]*pow(p/d_pStar,d_Ir[i])*pow(tau5,d_Jr[i]);
    return d_R*(tau*gamma0_tau(p,T,1) - g0) + d_R*(tau*gammar_tau(p,T,1) - gr);
}
__device__ inline double reg_cp(double p, double T)
{
    double tau2 = d_TStar*d_TStar/(T*T);
    return -d_R*tau2*gamma0_tau(p,T,2) - d_R*tau2*gammar_tau(p,T,2);
}

// ----------------- IF97 saturation Ts(p) (closed form, same as saturationIF97.C) ----------
__device__ inline double TsatIF97(double p)
{
    const double n1= 0.11670521452767E+04, n2=-0.72421316703206E+06,
                 n3=-0.17073846940092E+02, n4= 0.12020824702470E+05,
                 n5=-0.32325550322333E+07, n6= 0.14915108613530E+02,
                 n7=-0.48232657361591E+04, n8= 0.40511340542057E+06,
                 n9=-0.23855557567849E+00, n10=0.65017534844798E+03;
    p = fmin(fmax(p, 611.213), 22.064e6);
    double beta = pow(p*1e-6, 0.25);
    double E = beta*beta + n3*beta + n6;
    double F = n1*beta*beta + n4*beta + n7;
    double G = n2*beta*beta + n5*beta + n8;
    double D = 2.0*G/(-F - sqrt(F*F - 4.0*E*G));
    return 0.5*(n10 + D - sqrt((n10+D)*(n10+D) - 4.0*(n9 + n10*D)));
}

__device__ inline double limitT(double T)
{
    return fmin(fmax(T, 273.15), 623.15);
}

// ----------------- TH inversion (same Newton as OpenFOAM thermo<T>::T) --------------------
__device__ inline double TH(double he, double p, double T0, int* iters)
{
    double Test = T0, Tnew = T0;
    double Ttol = T0*1e-8;
    int iter = 0;
    do
    {
        Test = Tnew;
        double F  = reg_h(p, Test);
        double dF = reg_cp(p, Test);
        Tnew = limitT(Test - (F - he)/dF);
        if (iter++ > 100) break;
    } while (fabs(Tnew - Test) > Ttol);
    *iters = iter;
    return Tnew;
}

// ----------------- IF97 saturation ps(T) and dpsdT (same as saturationIF97.C) -------------
__device__ inline double psatIF97(double T)
{
    const double n1= 0.11670521452767E+04, n2=-0.72421316703206E+06,
                 n3=-0.17073846940092E+02, n4= 0.12020824702470E+05,
                 n5=-0.32325550322333E+07, n6= 0.14915108613530E+02,
                 n7=-0.48232657361591E+04, n8= 0.40511340542057E+06,
                 n9=-0.23855557567849E+00, n10=0.65017534844798E+03;
    T = fmin(fmax(T, 273.15), 647.096);
    double theta = T + n9/(T - n10);
    double A = theta*theta + n1*theta + n2;
    double B = n3*theta*theta + n4*theta + n5;
    double C = n6*theta*theta + n7*theta + n8;
    double q = pow(2.0*C/(-B + sqrt(B*B - 4.0*A*C)), 4.0);
    return q*1e6;
}

__device__ inline double dpsdTIF97(double T)
{
    const double n1= 0.11670521452767E+04, n2=-0.72421316703206E+06,
                 n3=-0.17073846940092E+02, n4= 0.12020824702470E+05,
                 n5=-0.32325550322333E+07, n6= 0.14915108613530E+02,
                 n7=-0.48232657361591E+04, n8= 0.40511340542057E+06,
                 n9=-0.23855557567849E+00, n10=0.65017534844798E+03;
    double ps = psatIF97(T);
    double beta  = pow(ps*1e-6, 0.25);
    double theta = T + n9/(T - n10);

    double dfdbeta  = (2*beta + n3)*theta*theta + (2*beta*n1 + n4)*theta + 2*n2*beta + n5;
    double dfdtheta = (2*theta + n1)*beta*beta + (2*n3*theta + n4)*beta + 2*n6*theta + n7;
    double dthetadT = 1.0 - n9/((T - n10)*(T - n10));
    double dbetadtheta = -dfdtheta/dfdbeta;
    double dpdbeta = 4.0*beta*beta*beta*1e6;
    return dpdbeta*dbetadtheta*dthetadT;
}

// ----------------- IAPWS95 saturation (same as saturationIAPWS95.C, used by the case) ------
__device__ inline double psIAPWS95(double T)
{
    const double Tc = 647.096, pc = 22.064e6;
    const double a1=-7.85951783, a2=1.84408259, a3=-11.7866497,
                 a4=22.6807411, a5=-15.9618719, a6=1.80122502;
    double theta = 1.0 - T/Tc;
    double th05 = sqrt(theta), th15 = theta*th05, th30 = theta*theta*theta,
           th35 = th30*th05, th40 = th30*theta, th75 = th40*th35;
    return pc*exp(Tc/T*(a1*theta + a2*th15 + a3*th30 + a4*th35 + a5*th40 + a6*th75));
}

__device__ inline double dpsdTIAPWS95(double T)
{
    const double Tc = 647.096, pc = 22.064e6;
    const double a1=-7.85951783, a2=1.84408259, a3=-11.7866497,
                 a4=22.6807411, a5=-15.9618719, a6=1.80122502;
    double theta = 1.0 - T/Tc;
    double th05 = sqrt(theta), th15 = theta*th05, th20 = theta*theta,
           th25 = th20*th05, th30 = th20*theta, th35 = th30*th05,
           th40 = th20*th20, th65 = th40*th25, th75 = th40*th35;
    double lnP = Tc/T*(a1*theta + a2*th15 + a3*th30 + a4*th35 + a5*th40 + a6*th75);
    double p = pc*exp(lnP);
    return -p/T*(lnP + a1 + 1.5*a2*th05 + 3.0*a3*th20 + 3.5*a4*th25
                 + 4.0*a5*th30 + 7.5*a6*th65);
}

__device__ inline double TsIAPWS95(double p)
{
    double T = 647.096;
    int iter = 0;
    while (iter < 10)
    {
        double f = psIAPWS95(T) - p;
        if (fabs(f) < 1e-4*p) break;
        T -= f/dpsdTIAPWS95(T);
        iter++;
    }
    return T;
}

// --------- transport: dynamic viscosity and thermal conductivity (IF97 viscosity.H / conductivity.H)
__device__ inline double muIF97(double rho, double T)
{
    const double Tc = 647.096, rhoc = 322.0, muStar = 1e-6;
    double delta = rho/rhoc;
    double tau = Tc/T;
    const double H0[4] = {1.67752, 2.20462, 0.6366564, -0.241605};
    double s = 0.0;
    for (int i=0;i<4;i++) s += H0[i]*pow(tau, i);
    double mu0 = 100.0/sqrt(tau)/s;

    const double H1[6][7] = {
        { 5.20094E-1, 2.22531E-1, -2.81378E-1, 1.61913E-1, -3.25372E-2, 0.0,         0.0},
        { 8.50895E-2, 9.99115E-1, -9.06851E-1, 2.57399E-1,  0.0,        0.0,         0.0},
        {-1.08374,    1.88797,    -7.72479E-1, 0.0,         0.0,        0.0,         0.0},
        {-2.89555E-1, 1.26613,    -4.89837E-1, 0.0,         6.98452E-2, 0.0,        -4.35673E-3},
        { 0.0,        0.0,        -2.57040E-1, 0.0,         0.0,        8.72102E-3,  0.0},
        { 0.0,        1.20573E-1,  0.0,        0.0,         0.0,        0.0,        -5.93264E-4}
    };
    double s1 = 0.0;
    for (int i=0;i<6;i++)
    {
        double tau1 = pow(tau - 1.0, i);
        for (int j=0;j<7;j++)
            if (H1[i][j] != 0.0) s1 += H1[i][j]*tau1*pow(delta - 1.0, j);
    }
    return muStar*mu0*exp(delta*s1);
}

__device__ inline double lambdaIF97(double rho, double T)
{
    const double tau = T/647.3, delta = rho/317.7;
    const double a[4] = {0.0102811, 0.0299621, 0.0156146, -0.00422464};
    double lambda0 = 0.0;
    for (int i=0;i<4;i++) lambda0 += a[i]*pow(tau, i);
    lambda0 *= sqrt(tau);
    const double b0=-0.397070, b1=0.400302, b2=1.060000, B1=-0.171587, B2=2.392190;
    double lambda1 = b0 + b1*delta + b2*exp(B1*(delta + B2)*(delta + B2));
    return lambda0 + lambda1;
}

// --------- full per-cell thermo update: T from he, psi, mu, alphah ---------------------------
__global__ void k_calc(const double* p, const double* he, double* T,
                       double* psi, double* mu, double* alpha, int n)
{
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n)
    {
        int it;
        double Ti = TH(he[i], p[i], T[i], &it);
        double vi = reg_v(p[i], Ti);
        double rho = 1.0/vi;
        double cp  = reg_cp(p[i], Ti);
        T[i]     = Ti;
        psi[i]   = 1.0/(p[i]*vi);
        mu[i]    = muIF97(rho, Ti);
        alpha[i] = lambdaIF97(rho, Ti)/cp;
    }
}

// --------- boundary-patch variant: fixedT ? he=H(p,T) : T=TH(he,p) ---------------------------
__global__ void k_patch(const double* p, double* T, double* he,
                        double* psi, double* mu, double* alpha, int n, int fixedT)
{
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n)
    {
        if (fixedT)
        {
            he[i] = reg_h(p[i], T[i]);
        }
        else
        {
            int it;
            T[i] = TH(he[i], p[i], T[i], &it);
        }
        double v = reg_v(p[i], T[i]);
        double rho = 1.0/v;
        double cp = reg_cp(p[i], T[i]);
        psi[i]   = 1.0/(p[i]*v);
        mu[i]    = muIF97(rho, T[i]);
        alpha[i] = lambdaIF97(rho, T[i])/cp;
    }
}

// --------- equilibrium psi and mixture rho (wetSteamSystem::correct, FD along wet path) --
__device__ inline double latentL(double p, double T, double Ts, double cpT);

__device__ inline double rhoEq(double pp, double heMix)
{
    double Ts   = TsIAPWS95(pp);
    double rhog = 1.0/reg_v(pp, Ts);
    double Hs   = reg_h(pp, Ts);
    double Ls   = dpsdTIAPWS95(Ts)*Ts/rhog;
    double wq   = (Hs - heMix)/Ls;
    wq = fmin(fmax(wq, 0.0), 0.95);
    return rhog/(1.0 - wq);
}

__global__ void k_eqpsi(const double* p, const double* T, const double* w,
                        double* psiOut, double* rhoOut, double* heOut,
                        int n)
{
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n)
    {
        double pi = p[i], Ti = T[i], wi = w[i];
        double tsi = TsIAPWS95(pi);
        double Li  = latentL(pi, Ti, tsi, reg_cp(pi, Ti));
        double heMix = reg_h(pi, Ti) - wi*Li;          // gas he = he_ + w*L
        double psiG  = reg_psi(pi, Ti);
        double p1 = fmax(pi, 1e4);
        double dp = 1e-3*p1;
        double psi = psiG/(1.0 - wi);
        if (wi > 1e-3)
        {
            double num = (rhoEq(p1 + dp, heMix) - rhoEq(p1, heMix))/dp;
            if (num > 1e-300) psi = num;
        }
        psiOut[i] = psi;
        rhoOut[i] = psi*pi;
        heOut[i]  = heMix;
    }
}

// L = Cp_g*(T - Ts) + dpsdT(Ts)*Ts/rho_g(p,Ts)   [wetSteamSystem::L, L_FROM_SATCURVE]
__device__ inline double latentL(double p, double T, double Ts, double cpT)
{
    double rhos = 1.0/reg_v(p, Ts);
    return cpT*(T - Ts) + dpsdTIAPWS95(Ts)*Ts/rhos;
}

// --------- wet mixture corrections (wetSteamSystem::rho / S) ----------------------------
__global__ void k_mix(const double* p, const double* T, const double* w,
                      double* rho, double* psi, double* S, double* L, double* Ts,
                      int n)
{
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n)
    {
        double pi = p[i], Ti = T[i], wi = w[i];
        double vi = reg_v(pi, Ti);
        double cpi = reg_cp(pi, Ti);
        double si  = reg_s(pi, Ti);
        double tsi = TsIAPWS95(pi);
        double Li  = latentL(pi, Ti, tsi, cpi);
        rho[i] = (1.0/vi)/(1.0 - wi);
        psi[i] = (1.0/(pi*vi))/(1.0 - wi);
        S[i]   = si - wi*Li/tsi;
        L[i]   = Li;
        Ts[i]  = tsi;
    }
}

// ----------------- kernels --------------------------------------------------------------
__global__ void k_props(const double* p, const double* T,
                        double* v, double* psi, double* h, double* cp, double* s, double* Ts,
                        int n)
{
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n)
    {
        double pi = p[i], Ti = T[i];
        v[i]   = reg_v(pi,Ti);
        psi[i] = reg_psi(pi,Ti);
        h[i]   = reg_h(pi,Ti);
        cp[i]  = reg_cp(pi,Ti);
        s[i]   = reg_s(pi,Ti);
        Ts[i]  = TsIAPWS95(pi);
    }
}

__global__ void k_invert(const double* he, const double* p, const double* T0,
                         double* Tout, int* iters, int n)
{
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) { int it; Tout[i] = TH(he[i], p[i], T0[i], &it); iters[i] = it; }
}

__global__ void k_hem(const double* p, const double* he, const double* Ts,
                      const double* L, const double* w,
                      double* wn, int n, double dt, double wTau, double wMax, double wRateMax)
{
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n)
    {
        double a = (wTau > 1e-12 ? dt/wTau : 1e6);
        double Li = L[i];
        double wi = w[i];
        if (Li > 1e-12)
        {
            double hs = reg_h(p[i], Ts[i]);           // Hs(p,Tsat)
            double weq = fmin(fmax((hs - he[i])/Li, 0.0), wMax);
            double wnew = (wi + a*weq)/(1.0 + a);
            double dw = fmin(fmax(wnew - wi, -wRateMax), wRateMax);
            wi += dw;
        }
        wn[i] = wi;
    }
}

// ----------------- CPU reference (single thread, identical math) -------------------------
// (reuses the same formulas written as plain host functions)
static const double c_R = 461.526, c_pStar = 1e6, c_TStar = 540.0;
static const double c_n0[9] = {
    -0.96937268393049E+01,  0.10087275970006E+02, -0.56087911283020E-02,
    +0.71452738081455E-01, -0.40710498223928E+00,  0.14240819171444E+01,
    -0.43839511319450E+01, -0.28408632460772E+00,  0.21268463753307E-01 };
static const int c_J0[9] = {0,1,-5,-4,-3,-2,-1,2,3};
static const double c_nr[13] = {
    -0.73362260186506E-02, -0.88223831943146E-01, -0.72334555213245E-01,
    -0.40813178534455E-02,  0.20097803380207E-02, -0.53045921898642E-01,
    -0.76190409086970E-02, -0.63498037657313E-02, -0.86043093028588E-01,
    +0.75321581522770E-02, -0.79238375446139E-02, -0.22888160778447E-03,
    -0.26456501482810E-02 };
static const int c_Ir[13] = {1,1,1,1,2,2,2,3,3,4,4,5,5};
static const int c_Jr[13] = {0,2,5,11,1,7,16,4,16,7,10,9,10};

static double h_g0tau(double p, double T, int o){double tau=c_TStar/T,g=0;for(int i=0;i<9;i++){double c=c_n0[i];int J=c_J0[i];if(o==1)g+=c*J*pow(tau,J-1);else g+=c*J*(J-1)*pow(tau,J-2);}return g;}
static double h_grpi(double p, double T, int o){double pi=p/c_pStar,t5=c_TStar/T-0.5,g=0;for(int i=0;i<13;i++){double c=c_nr[i];int I=c_Ir[i],J=c_Jr[i];if(o==1)g+=c*I*pow(pi,I-1)*pow(t5,J);else g+=c*I*(I-1)*pow(pi,I-2)*pow(t5,J);}return g;}
static double h_grta(double p, double T, int o){double pi=p/c_pStar,t5=c_TStar/T-0.5,g=0;for(int i=0;i<13;i++){double c=c_nr[i];int I=c_Ir[i],J=c_Jr[i];if(o==1)g+=c*pow(pi,I)*J*pow(t5,J-1);else g+=c*pow(pi,I)*J*(J-1)*pow(t5,J-2);}return g;}
static double h_v(double p,double T){return c_R*T/p + c_R*T/c_pStar*h_grpi(p,T,1);}
static double h_h(double p,double T){return c_R*c_TStar*h_g0tau(p,T,1) + c_R*c_TStar*h_grta(p,T,1);}
static double h_cp(double p,double T){double t2=c_TStar*c_TStar/(T*T);return -c_R*t2*h_g0tau(p,T,2) - c_R*t2*h_grta(p,T,2);}
static double h_s(double p,double T){double tau=c_TStar/T;double g0=log(p/c_pStar);for(int i=0;i<9;i++)g0+=c_n0[i]*pow(tau,c_J0[i]);double gr=0,t5=c_TStar/T-0.5;for(int i=0;i<13;i++)gr+=c_nr[i]*pow(p/c_pStar,c_Ir[i])*pow(t5,c_Jr[i]);return c_R*(tau*h_g0tau(p,T,1)-g0)+c_R*(tau*h_grta(p,T,1)-gr);}
static double h_Tsat(double p){const double n1=0.11670521452767E+04,n2=-0.72421316703206E+06,n3=-0.17073846940092E+02,n4=0.12020824702470E+05,n5=-0.32325550322333E+07,n6=0.14915108613530E+02,n7=-0.48232657361591E+04,n8=0.40511340542057E+06,n9=-0.23855557567849E+00,n10=0.65017534844798E+03;p=fmin(fmax(p,611.213),22.064e6);double b=pow(p*1e-6,0.25);double E=b*b+n3*b+n6,F=n1*b*b+n4*b+n7,G=n2*b*b+n5*b+n8;double D=2*G/(-F-sqrt(F*F-4*E*G));return 0.5*(n10+D-sqrt((n10+D)*(n10+D)-4*(n9+n10*D)));}

// ======================= reusable C backend ==============================================
#ifdef WSGPU_LIB
#include <cstdio>
static double* g_buf[10] = {0};
static int g_cap = 0;

static double* buf(int k, int n)
{
    if (n > g_cap)
    {
        for (int i=0;i<10;i++) if (g_buf[i]) { cudaFree(g_buf[i]); g_buf[i]=0; }
        for (int i=0;i<10;i++) cudaMalloc(&g_buf[i], (size_t)n*sizeof(double));
        g_cap = n;
    }
    return g_buf[k];
}

extern "C" void wsgpu_props(int n, const double* p, const double* T,
                            double* h, double* cp, double* s, double* Ts,
                            double* v, double* psi)
{
    double *dp=buf(0,n), *dT=buf(1,n), *dh=buf(2,n), *dcp=buf(3,n),
           *ds=buf(4,n), *dTs=buf(5,n), *dv=buf(6,n), *dpsi=buf(7,n);
    cudaMemcpy(dp, p, n*8, cudaMemcpyHostToDevice);
    cudaMemcpy(dT, T, n*8, cudaMemcpyHostToDevice);
    int th=256, bl=(n+th-1)/th;
    k_props<<<bl,th>>>(dp, dT, dv, dpsi, dh, dcp, ds, dTs, n);
    cudaMemcpy(h,  dh,  n*8, cudaMemcpyDeviceToHost);
    cudaMemcpy(cp, dcp, n*8, cudaMemcpyDeviceToHost);
    cudaMemcpy(s,  ds,  n*8, cudaMemcpyDeviceToHost);
    cudaMemcpy(Ts, dTs, n*8, cudaMemcpyDeviceToHost);
    if (v)   cudaMemcpy(v,   dv,   n*8, cudaMemcpyDeviceToHost);
    if (psi) cudaMemcpy(psi, dpsi, n*8, cudaMemcpyDeviceToHost);
}

extern "C" void wsgpu_invertT(int n, const double* p, const double* he, double* T)
{
    double *dp=buf(0,n), *dhe=buf(2,n), *dT=buf(1,n), *dTout=buf(8,n);
    static int* dIt = 0; static int itCap = 0;
    if (n > itCap) { if (dIt) cudaFree(dIt); cudaMalloc(&dIt, n*4); itCap = n; }
    cudaMemcpy(dp, p, n*8, cudaMemcpyHostToDevice);
    cudaMemcpy(dhe, he, n*8, cudaMemcpyHostToDevice);
    cudaMemcpy(dT, T, n*8, cudaMemcpyHostToDevice);
    int th=256, bl=(n+th-1)/th;
    k_invert<<<bl,th>>>(dhe, dp, dT, dTout, dIt, n);
    cudaMemcpy(T, dTout, n*8, cudaMemcpyDeviceToHost);
}

extern "C" void wsgpu_hem(int n, const double* p, const double* he, const double* Ts,
                          const double* L, double* w,
                          double dt, double wTau, double wMax, double wRateMax)
{
    double *dp=buf(0,n), *dhe=buf(2,n), *dTs=buf(5,n), *dL=buf(9,n), *dw=buf(6,n), *dwn=buf(7,n);
    cudaMemcpy(dp, p, n*8, cudaMemcpyHostToDevice);
    cudaMemcpy(dhe, he, n*8, cudaMemcpyHostToDevice);
    cudaMemcpy(dTs, Ts, n*8, cudaMemcpyHostToDevice);
    cudaMemcpy(dL, L, n*8, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, w, n*8, cudaMemcpyHostToDevice);
    int th=256, bl=(n+th-1)/th;
    k_hem<<<bl,th>>>(dp, dhe, dTs, dL, dw, dwn, n, dt, wTau, wMax, wRateMax);
    cudaMemcpy(w, dwn, n*8, cudaMemcpyDeviceToHost);
}

extern "C" void wsgpu_mix(int n, const double* p, const double* T, const double* w,
                          double* rho, double* S, double* L, double* Ts)
{
    double *dp=buf(0,n), *dT=buf(1,n), *dw=buf(6,n), *drho=buf(2,n),
           *dS=buf(3,n), *dL=buf(4,n), *dTs=buf(5,n), *dps=buf(8,n);
    cudaMemcpy(dp, p, n*8, cudaMemcpyHostToDevice);
    cudaMemcpy(dT, T, n*8, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, w, n*8, cudaMemcpyHostToDevice);
    int th=256, bl=(n+th-1)/th;
    k_mix<<<bl,th>>>(dp, dT, dw, drho, dps, dS, dL, dTs, n);
    cudaMemcpy(rho, drho, n*8, cudaMemcpyDeviceToHost);
    if (S)  cudaMemcpy(S,  dS, n*8, cudaMemcpyDeviceToHost);
    if (L)  cudaMemcpy(L,  dL, n*8, cudaMemcpyDeviceToHost);
    if (Ts) cudaMemcpy(Ts, dTs, n*8, cudaMemcpyDeviceToHost);
}

extern "C" void wsgpu_calc(int n, const double* p, const double* he, double* T,
                           double* psi, double* mu, double* alpha)
{
    double *dp=buf(0,n), *dhe=buf(2,n), *dT=buf(1,n), *dpsi=buf(7,n),
           *dmu=buf(8,n), *dal=buf(9,n);
    cudaMemcpy(dp, p, n*8, cudaMemcpyHostToDevice);
    cudaMemcpy(dhe, he, n*8, cudaMemcpyHostToDevice);
    cudaMemcpy(dT, T, n*8, cudaMemcpyHostToDevice);
    int th=256, bl=(n+th-1)/th;
    k_calc<<<bl,th>>>(dp, dhe, dT, dpsi, dmu, dal, n);
    cudaMemcpy(T, dT, n*8, cudaMemcpyDeviceToHost);
    cudaMemcpy(psi, dpsi, n*8, cudaMemcpyDeviceToHost);
    cudaMemcpy(mu, dmu, n*8, cudaMemcpyDeviceToHost);
    cudaMemcpy(alpha, dal, n*8, cudaMemcpyDeviceToHost);
}

extern "C" void wsgpu_patch(int n, const double* p, double* T, double* he,
                            int fixedT, double* psi, double* mu, double* alpha)
{
    double *dp=buf(0,n), *dT=buf(1,n), *dhe=buf(2,n), *dpsi=buf(7,n),
           *dmu=buf(8,n), *dal=buf(9,n);
    cudaMemcpy(dp, p, n*8, cudaMemcpyHostToDevice);
    cudaMemcpy(dT, T, n*8, cudaMemcpyHostToDevice);
    cudaMemcpy(dhe, he, n*8, cudaMemcpyHostToDevice);
    int th=256, bl=(n+th-1)/th;
    k_patch<<<bl,th>>>(dp, dT, dhe, dpsi, dmu, dal, n, fixedT);
    cudaMemcpy(T, dT, n*8, cudaMemcpyDeviceToHost);
    cudaMemcpy(he, dhe, n*8, cudaMemcpyDeviceToHost);
    cudaMemcpy(psi, dpsi, n*8, cudaMemcpyDeviceToHost);
    cudaMemcpy(mu, dmu, n*8, cudaMemcpyDeviceToHost);
    cudaMemcpy(alpha, dal, n*8, cudaMemcpyDeviceToHost);
}

extern "C" void wsgpu_psi(int n, const double* p, const double* T, const double* w,
                          double* psi, double* rho, double* he)
{
    double *dp=buf(0,n), *dT=buf(1,n), *dw=buf(6,n), *dpsi=buf(7,n),
           *drho=buf(2,n), *dhe=buf(3,n);
    cudaMemcpy(dp, p, n*8, cudaMemcpyHostToDevice);
    cudaMemcpy(dT, T, n*8, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, w, n*8, cudaMemcpyHostToDevice);
    int th=256, bl=(n+th-1)/th;
    k_eqpsi<<<bl,th>>>(dp, dT, dw, dpsi, drho, dhe, n);
    cudaMemcpy(psi, dpsi, n*8, cudaMemcpyDeviceToHost);
    if (rho) cudaMemcpy(rho, drho, n*8, cudaMemcpyDeviceToHost);
    if (he)  cudaMemcpy(he,  dhe,  n*8, cudaMemcpyDeviceToHost);
}
#else
// ----------------- OpenFOAM ASCII field reader ------------------------------------------
static bool readField(const std::string& path, std::vector<double>& out, int& n)
{
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    std::vector<unsigned char> buf;
    {
        size_t sz = 0, cap = 1<<20;
        buf.resize(cap);
        while (true)
        {
            if (sz + 4096 > cap) { cap *= 2; buf.resize(cap); }
            size_t got = fread(buf.data()+sz, 1, 4096, f);
            sz += got;
            if (got == 0) break;
        }
        buf.resize(sz);
    }
    fclose(f);

    const std::string key = "internalField";
    const unsigned char* base = buf.data();
    const unsigned char* end  = base + buf.size();
    const unsigned char* pos  = end;
    for (const unsigned char* it = base; it + key.size() <= end; ++it)
    {
        if (memcmp(it, key.c_str(), key.size()) == 0) { pos = it + key.size(); break; }
    }
    if (pos == end) return false;

    size_t rem = (size_t)(end - pos);
    std::string rest((const char*)pos, (rem < 200 ? rem : 200));
    bool isNonuniform = (rest.find("nonuniform") != std::string::npos);
    if (!isNonuniform && rest.find("uniform") != std::string::npos)
    {
        const unsigned char* q = pos + rest.find("uniform");
        while (*q && !isdigit((int)*q) && *q != '-') q++;
        double u; sscanf((const char*)q, "%lf", &u);
        out.assign(1, u); n = 1; return true;
    }

    // find the cell count: first integer after "List<...>"
    const unsigned char* q = pos;
    while (q < base+buf.size() && !isdigit((int)*q)) q++;
    long count = atol((const char*)q);
    if (count <= 0) return false;

    // find '(' following the count
    while (q < base+buf.size() && *q != '(') q++;
    if (q >= base+buf.size()) return false;
    q++;

    out.resize(count);
    const unsigned char* data = q;
    bool binary = (std::string((const char*)buf.data(), std::min<size_t>(2000, buf.size())).find("binary") != std::string::npos);
    if (binary)
    {
        memcpy(out.data(), data, count*sizeof(double));
    }
    else
    {
        const char* cp = (const char*)data;
        for (long i=0;i<count;i++) out[i] = strtod(cp, (char**)&cp);
    }
    n = (int)count;
    return true;
}

static double relerr(const std::vector<double>& a, const std::vector<double>& b)
{
    double mx = 0.0, mxabs = 0.0;
    for (size_t i=0;i<a.size();i++)
    {
        double d = fabs(a[i]-b[i]);
        double den = fmax(fabs(b[i]), 1e-30);
        mx = fmax(mx, d/den);
        mxabs = fmax(mxabs, d);
    }
    return mx;
}

int main(int argc, char** argv)
{
    if (argc < 3) { printf("usage: %s <casedir> <timedir>\n", argv[0]); return 1; }
    std::string dir = std::string(argv[1]) + "/" + argv[2] + "/";

    std::vector<double> p, T, rho, Cp, S, TSat, Lf, w;
    int n=0, m=0;
    if (!readField(dir+"p", p, n)) { printf("cannot read p\n"); return 1; }
    readField(dir+"T", T, m);       readField(dir+"rho", rho, m);
    readField(dir+"Cp", Cp, m);     readField(dir+"S", S, m);
    readField(dir+"TSat", TSat, m); readField(dir+"L", Lf, m);
    readField(dir+"w", w, m);
    printf("cells = %d (T=%zu rho=%zu Cp=%zu S=%zu TSat=%zu L=%zu w=%zu)\n",
           n, T.size(), rho.size(), Cp.size(), S.size(), TSat.size(), Lf.size(), w.size());

    double *dp,*dT,*dv,*dpsi,*dh,*dcp,*ds,*dTs,*dhe,*dT0,*dTout,*dwn;
    int *diters;
    cudaMalloc(&dp, n*sizeof(double)); cudaMalloc(&dT, n*sizeof(double));
    cudaMalloc(&dv, n*sizeof(double)); cudaMalloc(&dpsi, n*sizeof(double));
    cudaMalloc(&dh, n*sizeof(double)); cudaMalloc(&dcp, n*sizeof(double));
    cudaMalloc(&ds, n*sizeof(double)); cudaMalloc(&dTs, n*sizeof(double));
    cudaMalloc(&dhe, n*sizeof(double)); cudaMalloc(&dT0, n*sizeof(double));
    cudaMalloc(&dTout, n*sizeof(double)); cudaMalloc(&dwn, n*sizeof(double));
    int* diters_h = (int*)malloc(n*sizeof(int));
    cudaMalloc(&diters, n*sizeof(int));

    cudaMemcpy(dp, p.data(), n*sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(dT, T.data(), n*sizeof(double), cudaMemcpyHostToDevice);

    int threads = 256, blocks = (n + threads - 1)/threads;

    // ---- props kernel
    k_props<<<blocks, threads>>>(dp, dT, dv, dpsi, dh, dcp, ds, dTs, n);
    cudaError_t e1 = cudaDeviceSynchronize();

    std::vector<double> v(n), psi(n), h(n), cp(n), s(n), Ts(n);
    cudaMemcpy(v.data(), dv, n*sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(psi.data(), dpsi, n*sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(h.data(), dh, n*sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(cp.data(), dcp, n*sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(s.data(), ds, n*sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(Ts.data(), dTs, n*sizeof(double), cudaMemcpyDeviceToHost);

    printf("cuda props err: %s\n", cudaGetErrorString(e1));
    printf("[check] Cp  max rel err vs CPU field = %.3e\n", relerr(cp, Cp));
    printf("[check] S   max rel err vs CPU field = %.3e\n", relerr(s, S));
    printf("[check] TSat max rel err vs CPU field = %.3e\n", relerr(Ts, TSat));
    {
        double mx=0; for (int i=0;i<n;i++){ double rr=1.0/v[i]; mx=fmax(mx, fabs(rr-rho[i])/fabs(rho[i])); }
        printf("[check] rho from v: max rel err = %.3e\n", mx);
    }
    // are rho and S mixture (wet) quantities rather than gas-phase ones?
    {
        double sR=0, sW=0, sRg=0, sSdev=0, sSabs=0;
        for (int i=0;i<n;i++)
        {
            double rG = 1.0/v[i];
            sR  += rho[i]/rG;
            sW  += (w.empty()?0.0:1.0-w[i]);
            sRg += rG;
            sSdev += S[i];
            sSabs += s[i];
        }
        printf("[diag] mean(rho_cpu/rho_gas) = %.4f   mean(1-w) = %.4f   mean(rho_gas)=%.4f\n",
               sR/n, sW/n, sRg/n);
        printf("[diag] mean(S_cpu) = %.2f   mean(s_gas) = %.2f   diff = %.2f\n",
               sSdev/n, sSabs/n, (sSdev-sSabs)/n);
    }

    // ---- wet mixture closure: rho = rho_g/(1-w), S = s_g - w*L/Ts, L from sat curve
    {
        double *drho,*dpsm,*dSm,*dLm,*dTsm,*dwv;
        cudaMalloc(&drho, n*sizeof(double)); cudaMalloc(&dpsm, n*sizeof(double));
        cudaMalloc(&dSm,  n*sizeof(double)); cudaMalloc(&dLm,  n*sizeof(double));
        cudaMalloc(&dTsm, n*sizeof(double)); cudaMalloc(&dwv,  n*sizeof(double));
        std::vector<double> wvec = w.empty()? std::vector<double>(n,0.0) : w;
        cudaMemcpy(dwv, wvec.data(), n*sizeof(double), cudaMemcpyHostToDevice);
        k_mix<<<blocks, threads>>>(dp, dT, dwv, drho, dpsm, dSm, dLm, dTsm, n);
        cudaDeviceSynchronize();
        std::vector<double> rhoM(n), SM(n), LM(n), TsM(n);
        cudaMemcpy(rhoM.data(), drho, n*sizeof(double), cudaMemcpyDeviceToHost);
        cudaMemcpy(SM.data(),   dSm,  n*sizeof(double), cudaMemcpyDeviceToHost);
        cudaMemcpy(LM.data(),   dLm,  n*sizeof(double), cudaMemcpyDeviceToHost);
        cudaMemcpy(TsM.data(),  dTsm, n*sizeof(double), cudaMemcpyDeviceToHost);
        printf("[check] rho  (wet, 1-w)      max rel err = %.3e\n", relerr(rhoM, rho));
        printf("[check] S    (wet, -wL/Ts)    max rel err = %.3e\n", relerr(SM, S));
        printf("[check] L    (Cp*(T-Ts)+...)  max rel err = %.3e\n", relerr(LM, Lf));
        // worst-cell diagnostics
        int iw=0, iwL=0; double ew=0, ewL=0;
        for (int i=0;i<n;i++)
        {
            double e1 = fabs(rhoM[i]-rho[i])/fabs(rho[i]);
            double e2 = fabs(LM[i]-Lf[i])/fabs(Lf[i]);
            if (e1>ew) { ew=e1; iw=i; }
            if (e2>ewL) { ewL=e2; iwL=i; }
        }
        printf("[diag] worst rho cell %d: p=%.6g T=%.6g w=%.6g rho_cpu=%.6g rho_gpu=%.6g\n",
               iw, p[iw], T[iw], w.empty()?0.0:w[iw], rho[iw], rhoM[iw]);
        printf("[diag] worst L   cell %d: p=%.6g T=%.6g Tsat_cpu=%.6g Tsat_gpu=%.6g L_cpu=%.6g L_gpu=%.6g\n",
               iwL, p[iwL], T[iwL], TSat[iwL], TsM[iwL], Lf[iwL], LM[iwL]);
        {
            double med=0; std::vector<double> ev(n);
            for (int i=0;i<n;i++) ev[i] = fabs(rhoM[i]-rho[i])/fabs(rho[i]);
            std::sort(ev.begin(), ev.end());
            med = ev[n/2];
            printf("[diag] rho rel err median=%.3e  p95=%.3e  p99=%.3e\n", med, ev[(int)(0.95*n)], ev[(int)(0.99*n)]);
        }

        // equilibrium psi / rho = psi*p
        double *dpsiE,*drhoE,*dheE;
        cudaMalloc(&dpsiE, n*sizeof(double)); cudaMalloc(&drhoE, n*sizeof(double));
        cudaMalloc(&dheE,  n*sizeof(double));
        k_eqpsi<<<blocks, threads>>>(dp, dT, dwv, dpsiE, drhoE, dheE, n);
        cudaDeviceSynchronize();
        std::vector<double> psiE(n), rhoE(n), heE(n);
        cudaMemcpy(psiE.data(), dpsiE, n*sizeof(double), cudaMemcpyDeviceToHost);
        cudaMemcpy(rhoE.data(), drhoE, n*sizeof(double), cudaMemcpyDeviceToHost);
        cudaMemcpy(heE.data(),  dheE,  n*sizeof(double), cudaMemcpyDeviceToHost);
        printf("[check] rho  (equilibrium psi*p) max rel err = %.3e\n", relerr(rhoE, rho));
        {
            double mn=1e300, mx=-1e300; for (int i=0;i<n;i++){ mn=fmin(mn,psiE[i]); mx=fmax(mx,psiE[i]); }
            printf("[diag] psi_eq range %.4g .. %.4g   he_mix range %.4g .. %.4g\n",
                   mn, mx, *std::min_element(heE.begin(),heE.end()), *std::max_element(heE.begin(),heE.end()));
        }
        cudaFree(dpsiE); cudaFree(drhoE); cudaFree(dheE);
        cudaFree(drho); cudaFree(dpsm); cudaFree(dSm); cudaFree(dLm); cudaFree(dTsm); cudaFree(dwv);
    }

    // ---- mu / alphah (needs muRef + alphaRef reference fields from the CPU build) ----------
    {
        std::vector<double> muR, alR; int nmu=0, nal=0;
        bool okm = readField(dir+"muGasRef", muR, nmu) && nmu==n;
        bool oka = readField(dir+"alphaGasRef", alR, nal) && nal==n;
        if (!okm) okm = readField(dir+"muRef", muR, nmu) && nmu==n;
        if (!oka) oka = readField(dir+"alphaRef", alR, nal) && nal==n;
        if (okm && oka)
        {
            double *dpc,*dhec,*dTc,*dpsic,*dmuc,*dalc;
            cudaMalloc(&dpc, n*sizeof(double)); cudaMalloc(&dhec, n*sizeof(double));
            cudaMalloc(&dTc, n*sizeof(double)); cudaMalloc(&dpsic, n*sizeof(double));
            cudaMalloc(&dmuc, n*sizeof(double)); cudaMalloc(&dalc, n*sizeof(double));
            cudaMemcpy(dpc, p.data(), n*sizeof(double), cudaMemcpyHostToDevice);
            cudaMemcpy(dhec, h.data(), n*sizeof(double), cudaMemcpyHostToDevice);
            cudaMemcpy(dTc, T.data(), n*sizeof(double), cudaMemcpyHostToDevice);
            k_calc<<<blocks, threads>>>(dpc, dhec, dTc, dpsic, dmuc, dalc, n);
            cudaDeviceSynchronize();
            std::vector<double> Tcc(n), muc(n), alc(n);
            cudaMemcpy(Tcc.data(), dTc, n*sizeof(double), cudaMemcpyDeviceToHost);
            cudaMemcpy(muc.data(), dmuc, n*sizeof(double), cudaMemcpyDeviceToHost);
            cudaMemcpy(alc.data(), dalc, n*sizeof(double), cudaMemcpyDeviceToHost);
            printf("[check] mu     max rel err vs muRef    = %.3e\n", relerr(muc, muR));
            printf("[check] alphah max rel err vs alphaRef = %.3e\n", relerr(alc, alR));
            {
                std::vector<double> ev(n); double sm=0, sr=0;
                for (int i=0;i<n;i++)
                {
                    ev[i] = fabs(muc[i]-muR[i])/fabs(muR[i]);
                    sm += muc[i]; sr += muR[i];
                }
                std::sort(ev.begin(), ev.end());
                printf("[diag] mu rel err median=%.3e p95=%.3e  mean(mu_gpu)=%.4g mean(mu_cpu)=%.4g\n",
                       ev[n/2], ev[(int)(0.95*n)], sm/n, sr/n);
            }
            printf("[check] T(calc) max rel err vs T field = %.3e\n", relerr(Tcc, T));
            cudaFree(dpc); cudaFree(dhec); cudaFree(dTc); cudaFree(dpsic); cudaFree(dmuc); cudaFree(dalc);
        }
        else
        {
            printf("[skip] muRef/alphaRef not present, mu/alphah unchecked\n");
        }
    }

    // ---- inversion kernel: T = TH(h(p,T), p)
    cudaMemcpy(dhe, h.data(), n*sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(dT0, T.data(), n*sizeof(double), cudaMemcpyHostToDevice);
    k_invert<<<blocks, threads>>>(dhe, dp, dT0, dTout, diters, n);
    cudaError_t e2 = cudaDeviceSynchronize();
    std::vector<double> Tinv(n);
    cudaMemcpy(Tinv.data(), dTout, n*sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(diters_h, diters, n*sizeof(int), cudaMemcpyDeviceToHost);
    printf("cuda invert err: %s\n", cudaGetErrorString(e2));
    printf("[check] T(TH) max rel err vs CPU T = %.3e\n", relerr(Tinv, T));
    { int mn=99,mx=0; long sum=0; for(int i=0;i<n;i++){mn=std::min(mn,diters_h[i]);mx=std::max(mx,diters_h[i]);sum+=diters_h[i];}
      printf("[check] TH iters: min %d max %d mean %.2f\n", mn, mx, double(sum)/n); }

    // ---- HEM closure kernel
    cudaMalloc(&dwn, n*sizeof(double));
    std::vector<double> he(n), Lv(Lf.empty()? std::vector<double>(n, 2.0e6) : Lf);
    for (int i=0;i<n;i++) he[i] = h[i] - w.empty()?0.0:0.0; // he supplied below
    for (int i=0;i<n;i++) he[i] = h[i]; // approximation for timing/validation of closure form
    double *dL; cudaMalloc(&dL, n*sizeof(double));
    double *dw; cudaMalloc(&dw, n*sizeof(double));
    double *dTs2; cudaMalloc(&dTs2, n*sizeof(double));
    cudaMemcpy(dhe, he.data(), n*sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(dL, Lv.data(), n*sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(dTs2, Ts.data(), n*sizeof(double), cudaMemcpyHostToDevice);
    std::vector<double> wv = w.empty()? std::vector<double>(n,0.1) : w;
    cudaMemcpy(dw, wv.data(), n*sizeof(double), cudaMemcpyHostToDevice);
    k_hem<<<blocks, threads>>>(dp, dhe, dTs2, dL, dw, dwn, n, 1e-6, 1e-5, 0.4, 1e9);
    cudaError_t e3 = cudaDeviceSynchronize();
    std::vector<double> wn(n);
    cudaMemcpy(wn.data(), dwn, n*sizeof(double), cudaMemcpyDeviceToHost);
    printf("cuda hem err: %s\n", cudaGetErrorString(e3));

    // ---- benchmark at production size (replicate loaded data) --------------------------
    const int NB = 154857;
    std::vector<double> pb(NB), Tb(NB), hb(NB), Tsb(NB), Lb(NB), wb(NB), hb_in(NB);
    for (int i=0;i<NB;i++)
    {
        int j = i % n;
        pb[i] = p[j]; Tb[i] = T[j];
        Lb[i] = Lv[j]; wb[i] = wv[j]; Tsb[i] = Ts[j];
        hb[i] = h[j]; hb_in[i] = h[j];
    }

    double *dpb,*dTb,*dvb,*dpsib,*dhb,*dcpb,*dsb,*dTsb,*dheb,*dT0b,*dToutb;
    cudaMalloc(&dpb, NB*sizeof(double)); cudaMalloc(&dTb, NB*sizeof(double));
    cudaMalloc(&dvb, NB*sizeof(double)); cudaMalloc(&dpsib, NB*sizeof(double));
    cudaMalloc(&dhb, NB*sizeof(double)); cudaMalloc(&dcpb, NB*sizeof(double));
    cudaMalloc(&dsb, NB*sizeof(double)); cudaMalloc(&dTsb, NB*sizeof(double));
    cudaMalloc(&dheb, NB*sizeof(double)); cudaMalloc(&dT0b, NB*sizeof(double));
    cudaMalloc(&dToutb, NB*sizeof(double));
    double *dLb, *dwb, *dwnb; int* ditb;
    cudaMalloc(&dLb, NB*sizeof(double)); cudaMalloc(&dwb, NB*sizeof(double));
    cudaMalloc(&dwnb, NB*sizeof(double)); cudaMalloc(&ditb, NB*sizeof(int));

    cudaMemcpy(dpb, pb.data(), NB*sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(dTb, Tb.data(), NB*sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(dheb, hb.data(), NB*sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(dT0b, Tb.data(), NB*sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(dLb, Lb.data(), NB*sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(dwb, wb.data(), NB*sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(dTsb, Tsb.data(), NB*sizeof(double), cudaMemcpyHostToDevice);

    int threadsB = 256, blocksB = (NB + threadsB - 1)/threadsB;

    // warmup
    k_props<<<blocksB, threadsB>>>(dpb, dTb, dvb, dpsib, dhb, dcpb, dsb, dTsb, NB);
    cudaDeviceSynchronize();

    // ---- timing: GPU at NB
    auto t0 = std::chrono::high_resolution_clock::now();
    int reps = 100;
    for (int r=0;r<reps;r++) k_props<<<blocksB, threadsB>>>(dpb, dTb, dvb, dpsib, dhb, dcpb, dsb, dTsb, NB);
    cudaDeviceSynchronize();
    auto t1 = std::chrono::high_resolution_clock::now();
    double gpuProps = std::chrono::duration<double,std::micro>(t1-t0).count()/reps;

    auto t2 = std::chrono::high_resolution_clock::now();
    for (int r=0;r<reps;r++) k_invert<<<blocksB, threadsB>>>(dheb, dpb, dT0b, dToutb, ditb, NB);
    cudaDeviceSynchronize();
    auto t3 = std::chrono::high_resolution_clock::now();
    double gpuInv = std::chrono::duration<double,std::micro>(t3-t2).count()/reps;

    auto t4 = std::chrono::high_resolution_clock::now();
    for (int r=0;r<reps;r++) k_hem<<<blocksB, threadsB>>>(dpb, dheb, dTsb, dLb, dwb, dwnb, NB, 1e-6, 1e-5, 0.4, 1e9);
    cudaDeviceSynchronize();
    auto t5 = std::chrono::high_resolution_clock::now();
    double gpuHem = std::chrono::duration<double,std::micro>(t5-t4).count()/reps;

    // ---- timing: CPU single thread (production size, one pass)
    auto c0 = std::chrono::high_resolution_clock::now();
    volatile double sink = 0;
    for (int i=0;i<NB;i++) { sink += h_cp(pb[i],Tb[i]) + h_s(pb[i],Tb[i]) + h_Tsat(pb[i]) + h_v(pb[i],Tb[i]); }
    auto c1 = std::chrono::high_resolution_clock::now();
    double cpuProps = std::chrono::duration<double,std::micro>(c1-c0).count();

    std::vector<double> tinv2(NB);
    auto c2 = std::chrono::high_resolution_clock::now();
    for (int i=0;i<NB;i++)
    {
        double Tt = Tb[i], Test=Tt, Tnew=Tt; int it=0;
        do { Test=Tnew; double F=h_h(pb[i],Test), dF=h_cp(pb[i],Test);
             Tnew=fmin(fmax(Test-(F-hb[i])/dF,273.15),623.15); if(it++>100)break; }
        while (fabs(Tnew-Test)>Tt*1e-8);
        tinv2[i]=Tnew;
        sink += Tnew;
    }
    auto c3 = std::chrono::high_resolution_clock::now();
    double cpuInv = std::chrono::duration<double,std::micro>(c3-c2).count();

    // CPU HEM closure (single thread)
    std::vector<double> wn2(NB);
    auto c4 = std::chrono::high_resolution_clock::now();
    for (int i=0;i<NB;i++)
    {
        double a = 1e-6/1e-5;
        double Li = Lb[i], wi = wb[i];
        if (Li > 1e-12)
        {
            double hs = h_h(pb[i], Tsb[i]);
            double weq = fmin(fmax((hs - hb_in[i])/Li, 0.0), 0.4);
            wi += fmin(fmax((wi + a*weq)/(1.0+a) - wi, -1e9), 1e9);
        }
        wn2[i] = wi; sink += wi;
    }
    auto c5 = std::chrono::high_resolution_clock::now();
    double cpuHem = std::chrono::duration<double,std::micro>(c5-c4).count();

    // ---- PCIe transfer timing (one realistic pass: 6 fields in, 7 fields out)
    std::vector<double> htmp(NB);
    auto pc0 = std::chrono::high_resolution_clock::now();
    for (int r=0;r<reps;r++)
    {
        cudaMemcpy(dpb, pb.data(), NB*sizeof(double), cudaMemcpyHostToDevice);
        cudaMemcpy(dheb, hb.data(), NB*sizeof(double), cudaMemcpyHostToDevice);
        cudaMemcpy(dT0b, Tb.data(), NB*sizeof(double), cudaMemcpyHostToDevice);
        cudaMemcpy(dLb, Lb.data(), NB*sizeof(double), cudaMemcpyHostToDevice);
        cudaMemcpy(dwb, wb.data(), NB*sizeof(double), cudaMemcpyHostToDevice);
        cudaMemcpy(dTsb, Tsb.data(), NB*sizeof(double), cudaMemcpyHostToDevice);
        cudaMemcpy(htmp.data(), dvb, NB*sizeof(double), cudaMemcpyDeviceToHost);
        cudaMemcpy(htmp.data(), dpsib, NB*sizeof(double), cudaMemcpyDeviceToHost);
        cudaMemcpy(htmp.data(), dhb, NB*sizeof(double), cudaMemcpyDeviceToHost);
        cudaMemcpy(htmp.data(), dcpb, NB*sizeof(double), cudaMemcpyDeviceToHost);
        cudaMemcpy(htmp.data(), dsb, NB*sizeof(double), cudaMemcpyDeviceToHost);
        cudaMemcpy(htmp.data(), dTsb, NB*sizeof(double), cudaMemcpyDeviceToHost);
        cudaMemcpy(htmp.data(), dwnb, NB*sizeof(double), cudaMemcpyDeviceToHost);
    }
    auto pc1 = std::chrono::high_resolution_clock::now();
    double pcie = std::chrono::duration<double,std::micro>(pc1-pc0).count()/reps;

    printf("\n=== timing (per pass over %d cells) ===\n", NB);
    printf("%-30s %10s %10s %8s\n", "stage", "GPU[us]", "CPU1thr[us]", "speedup");
    printf("%-30s %10.1f %10.1f %7.1fx\n", "props v,psi,h,cp,s,Tsat", gpuProps, cpuProps, cpuProps/gpuProps);
    printf("%-30s %10.1f %10.1f %7.1fx\n", "T = TH(h,p) Newton", gpuInv, cpuInv, cpuInv/gpuInv);
    printf("%-30s %10.1f %10.1f %7.1fx\n", "HEM closure w update", gpuHem, cpuHem, cpuHem/gpuHem);
    printf("\nGPU full pass (props+inv+hem): %.1f us = %.3f ms\n",
           gpuProps+gpuInv+gpuHem, (gpuProps+gpuInv+gpuHem)/1000.0);
    printf("PCIe pass (6 in + 7 out)     : %.1f us = %.3f ms\n", pcie, pcie/1000.0);
    printf("realistic end-to-end pass    : %.3f ms\n", (gpuProps+gpuInv+gpuHem+pcie)/1000.0);
    printf("CPU full pass (1 thread)     : %.3f ms\n", (cpuProps+cpuInv+cpuHem)/1000.0);
    printf("per-cell GPU: %.2f ns fail-safe, %.1f M cells/s\n",
           (gpuProps+gpuInv+gpuHem)*1000.0/NB, NB/(gpuProps+gpuInv+gpuHem));
    printf("sink = %.3e\n", sink);
    return 0;
}
#endif  // WSGPU_LIB
