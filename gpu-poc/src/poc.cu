// ===========================================================================
// wsGpu/src/poc.cu -- M1 PoC driver: one full PIMPLE time step of wetSteamFoam
//   on GPU (4 outer correctors x 2 PISO pressure corrections, transonic).
//   case: ~/ws/wsGpu/ref/case  (35200 hex cells, kOmegaSST, condensationWilson)
//   reference: ~/ws/wsGpu/ref/dump_step1 (S1 probe dump, OF7 CPU)
// ===========================================================================
#include "wsfv.h"
#include "wsthermo.h"
#include "wsturb.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>
#include <map>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <filesystem>
#include <chrono>
#include <iomanip>

using namespace ws;

// ------------------------------------------------------------------ timing
// Persistent CUDA event pool: events are acquired from a pre-warmed free list
// and destroyed once at exit -- no per-stage cudaEventCreate/Destroy.
// Ledger breakdown per stage:
//   wall : host steady-clock time inside the stage (launch + host work + wait)
//   gpu  : GPU-timeline elapsed between start/end events (kernel execution + gaps)
//   wait : host time blocked in explicit device synchronize calls inside this file
static std::map<std::string, std::pair<double,int>> g_tm;      // wall ms
static std::map<std::string, double> g_tmGpu;                   // gpu-timeline ms
static std::map<std::string, double> g_tmWait;                  // host wait ms
static double g_waitMs = 0.0;                                  // cumulative host wait
static std::vector<cudaEvent_t> g_evAll, g_evFree;
static const int EV_WARM = 128;
struct EvRec { std::string nm; cudaEvent_t e0, e1; };
static std::vector<EvRec> g_evRecs;

static void evPoolInit(){
    if (!g_evAll.empty()) return;
    for (int i = 0; i < EV_WARM; ++i) {
        cudaEvent_t a, b;
        cudaEventCreate(&a); cudaEventCreate(&b);
        g_evAll.push_back(a); g_evAll.push_back(b);
        g_evFree.push_back(a); g_evFree.push_back(b);
    }
}
static std::pair<cudaEvent_t,cudaEvent_t> evAcquire(){
    evPoolInit();
    if (g_evFree.size() >= 2) {
        cudaEvent_t b = g_evFree.back(); g_evFree.pop_back();
        cudaEvent_t a = g_evFree.back(); g_evFree.pop_back();
        return {a, b};
    }
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    g_evAll.push_back(a); g_evAll.push_back(b);
    return {a, b};
}
static void evPoolFinalize(){
    cudaDeviceSynchronize();
    for (const auto& r : g_evRecs) {
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, r.e0, r.e1) == cudaSuccess) g_tmGpu[r.nm] += ms;
    }
}
static void evPoolFree(){
    for (cudaEvent_t e : g_evAll) cudaEventDestroy(e);
    g_evAll.clear(); g_evFree.clear(); g_evRecs.clear();
}

struct StageTimer {
    std::string nm; cudaEvent_t e0, e1;
    std::chrono::steady_clock::time_point h0;
    double wait0;
    StageTimer(const std::string& s) : nm(s) {
        auto pr = evAcquire(); e0 = pr.first; e1 = pr.second;
        cudaEventRecord(e0);
        h0 = std::chrono::steady_clock::now();
        wait0 = g_waitMs;
    }
    ~StageTimer(){
        cudaEventRecord(e1);
        auto h1 = std::chrono::steady_clock::now();
        double wall = std::chrono::duration<double,std::milli>(h1 - h0).count();
        g_tm[nm].first += wall; g_tm[nm].second += 1;
        g_tmWait[nm] += g_waitMs - wait0;
        g_evRecs.push_back({nm, e0, e1});
    }
};
#define ST StageTimer

// ------------------------------------------------------------------ kernels
static const int BS = 256;
static inline int nblk(int n){ return (n + BS - 1) / BS; }

__global__ void kSet(int n, double v, double* y){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) y[i]=v; }
__global__ void kCopyK(int n, const double* x, double* y){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) y[i]=x[i]; }
// zeroGradient boundary
__global__ void kZeroGradS(int n, const int* fc, const double* c, double* b){ int k=blockIdx.x*blockDim.x+threadIdx.x; if(k<n) b[k]=c[fc[k]]; }
__global__ void kZeroGradV(int n, const int* fc, const double* c, double* b){
    int k=blockIdx.x*blockDim.x+threadIdx.x; if(k>=n) return;
    int i=fc[k]; b[3*k]=c[3*i]; b[3*k+1]=c[3*i+1]; b[3*k+2]=c[3*i+2];
}
// cyclic (lagged neighbour value)
__global__ void kCycS(int n, const int* cell, const double* c, double* b){ int k=blockIdx.x*blockDim.x+threadIdx.x; if(k<n) b[k]=c[cell[k]]; }
__global__ void kCycV(int n, const int* cell, const double* c, double* b, double cs, double sn){
    int k=blockIdx.x*blockDim.x+threadIdx.x; if(k>=n) return;
    int i=cell[k]; double x=c[3*i], y=c[3*i+1], z=c[3*i+2];
    b[3*k]=x; b[3*k+1]=cs*y - sn*z; b[3*k+2]=sn*y + cs*z;
}
// OF coupled cyclic boundary: evaluated face value = w*psi_own + (1-w)*T*psi_nbr
// (cyclicFvPatchField::patchNeighbourField uses forwardT = full 2a rotation)
__global__ void kCycVFace(int n, const int* ownCell, const int* nbrCell, const double* wgt,
                          const double* c, double* b, double cs, double sn){
    int k=blockIdx.x*blockDim.x+threadIdx.x; if(k>=n) return;
    int o=ownCell[k], i=nbrCell[k];
    double nx=c[3*i], ny=c[3*i+1], nz=c[3*i+2];
    double ry=cs*ny - sn*nz, rz=sn*ny + cs*nz;
    double w=wgt[k];
    b[3*k]   = w*c[3*o]        + (1.0-w)*nx;
    b[3*k+1] = w*c[3*o+1]      + (1.0-w)*ry;
    b[3*k+2] = w*c[3*o+2]      + (1.0-w)*rz;
}
// patchNeighbourField = T*psi_nbr for coupled matrix boundary source
__global__ void kCycVNeighbour(int n, const int* nbrCell, const double* c, double* bn, double cs, double sn){
    int k=blockIdx.x*blockDim.x+threadIdx.x; if(k>=n) return;
    int i=nbrCell[k]; double x=c[3*i], y=c[3*i+1], z=c[3*i+2];
    bn[3*k]=x; bn[3*k+1]=cs*y - sn*z; bn[3*k+2]=sn*y + cs*z;
}
// symmetryPlane value (OF7 symmetryPlaneFvPatchField::evaluate): tangential projection
// v = (iF + (I-2nn)&iF)/2 = c − (c·n) n
__global__ void kSymV(int n, const int* fc, const double* sf, const double* magSf, const double* c, double* b){
    int k=blockIdx.x*blockDim.x+threadIdx.x; if(k>=n) return;
    int i=fc[k]; double nx=sf[3*k]/magSf[k], ny=sf[3*k+1]/magSf[k], nz=sf[3*k+2]/magSf[k];
    double ux=c[3*i], uy=c[3*i+1], uz=c[3*i+2];
    double d = ux*nx+uy*ny+uz*nz;
    b[3*k]=ux-d*nx; b[3*k+1]=uy-d*ny; b[3*k+2]=uz-d*nz;
}
// totalPressure (compressible, psiName==none => gamma=1)
__global__ void kTotalP(int n, const double* rhoB, const double* ub, const double* phiB, double p0, double* pb){
    int k=blockIdx.x*blockDim.x+threadIdx.x; if(k>=n) return;
    double f = (phiB[k] >= 0.0) ? 0.0 : 1.0;
    double u2 = ub[3*k]*ub[3*k] + ub[3*k+1]*ub[3*k+1] + ub[3*k+2]*ub[3*k+2];
    pb[k] = p0 - 0.5*rhoB[k]*f*u2;
}
// pressureInletVelocity: U_b = n * phi_b/(rho_b*magSf)
__global__ void kPiv(int n, const double* sf, const double* magSf, const double* rhoB, const double* phiB, double* ub){
    int k=blockIdx.x*blockDim.x+threadIdx.x; if(k>=n) return;
    double m = phiB[k]/(rhoB[k]*magSf[k]);
    double inv = 1.0/magSf[k];
    ub[3*k]   = sf[3*k]  *inv*m;
    ub[3*k+1] = sf[3*k+1]*inv*m;
    ub[3*k+2] = sf[3*k+2]*inv*m;
}
__global__ void kKenergy(int n, const double* U, double* K){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
    double x=U[3*i], y=U[3*i+1], z=U[3*i+2]; K[i]=0.5*(x*x+y*y+z*z);
}
__global__ void kKenergyB(int n, const double* Ub, double* Kb){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
    double x=Ub[3*i], y=Ub[3*i+1], z=Ub[3*i+2]; Kb[i]=0.5*(x*x+y*y+z*z);
}
__global__ void kRhoMix(int n, const double* rhoG, const double* w, double* rho){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return; rho[i]=rhoG[i]/(1.0-w[i]);
}
__global__ void kClamp(int n, double lo, double hi, double* x){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return; x[i]=fmin(fmax(x[i],lo),hi);
}
// out = a*x + b*y
__global__ void kLin2(int n, double a, const double* x, double b, const double* y, double* o){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return; o[i]=a*x[i]+b*y[i];
}
// out = a*x  (host scalar a)
__global__ void kScale(int n, double a, const double* x, double* o){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return; o[i]=a*x[i];
}
__global__ void kAxpy(int n, double a, const double* x, double* y){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return; y[i]+=a*x[i];
}
// K = 0.5 |U|^2 -> cells;  and 3-comp variants
// ddt source for fvc::ddt(rho,K): out = (rho*K - rhoOld*KO)/dt
__global__ void kDdtRK(int n, double dt, const double* rho, const double* rhoO, const double* K, const double* KO, double* o){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return; o[i]=(rho[i]*K[i]-rhoO[i]*KO[i])/dt;
}
// ddt source for fvc::ddt(rho): out = (rho - rhoOld)/dt
__global__ void kDdtR(int n, double dt, const double* rho, const double* rhoO, double* o){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return; o[i]=(rho[i]-rhoO[i])/dt;
}
// L = Cp*(T - tsat) + dpsdT*tsat/rhos
__global__ void kLbuild(int n, const double* Cp, const double* T, const double* tsat, const double* dpsdT, const double* rhos, double* L){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
    L[i] = Cp[i]*(T[i]-tsat[i]) + dpsdT[i]*tsat[i]/rhos[i];
}
// Q = w*L
__global__ void kMul(int n, const double* a, const double* b, double* o){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return; o[i]=a[i]*b[i];
}
// mu = (1-w)muG + w muL ; alpha similarly
__global__ void kMixProp(int n, const double* w, const double* g, const double* l, double* o){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return; o[i]=(1.0-w[i])*g[i] + w[i]*l[i];
}
// source[i] -= V[i]*div[i]  (scalar matrix source)
__global__ void kSrcSubVDiv(int n, const double* V, const double* div, double* src){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return; src[i] -= V[i]*div[i];
}
// source[i] += V[i]*field[i]
__global__ void kSrcAddVF(int n, const double* V, const double* fld, double* src){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return; src[i] += V[i]*fld[i];
}
// vector: src[3i+c] += V[i]*fld[3i+c]*sign
__global__ void kSrcAddVFV(int n, const double* V, const double* fld, double sign, double* src){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
    double v=V[i]*sign; src[3*i]+=v*fld[3*i]; src[3*i+1]+=v*fld[3*i+1]; src[3*i+2]+=v*fld[3*i+2];
}
// diagonal solver: x = src/diag
__global__ void kDiagSolve(int n, const double* diag, const double* src, double* x){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return; x[i]=src[i]/diag[i];
}
// relax field: x = prev + a*(x - prev)
__global__ void kRelaxField(int n, double a, const double* prev, double* x){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return; x[i] = prev[i] + a*(x[i]-prev[i]);
}
__global__ void kPhiComb(int n, const double* a, double ca, const double* b, double cb, const double* c, double cc, double* o){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return; o[i] = ca*a[i] + cb*b[i] + cc*c[i];
}
// vector: U = HbyA - rAU*gradP
__global__ void kUFromHbyA(int n, const double* HbyA, const double* rAU, const double* gradP, double* U){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
    double r=rAU[i];
    U[3*i]  =HbyA[3*i]  -r*gradP[3*i];
    U[3*i+1]=HbyA[3*i+1]-r*gradP[3*i+1];
    U[3*i+2]=HbyA[3*i+2]-r*gradP[3*i+2];
}
// A = diag/V ; rAU = 1/A = V/diag
__global__ void kRauFromDiag(int n, const double* diag, const double* V, double* rAU){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return; rAU[i]=V[i]/diag[i];
}
// HbyA = rAU*H = (source - spmv + (diag-bndDiag)*psi)/V * rAU = (source - spmv + (diag-bndDiag)*psi)/diag   [vector]
__global__ void kHbyAV(int n, const double* src3, const double* spmv3, const double* diag, const double* bndDiag,
                       const double* bndCoupled, const double* psi3, double* out3){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
    double d=diag[i], bd=bndDiag[i] + (bndCoupled ? bndCoupled[i] : 0.0);
    for(int c=0;c<3;++c){ int id=3*i+c; out3[id] = (src3[id] - spmv3[id] + (d-bd)*psi3[id])/d; }
}
// HbyA = U + rAU*grad(p)  (OF: rAU*UEqn.H(), with U solving A U = S_m - V gradP)
__global__ void kHbyAFromUGradP(int n, const double* U3, const double* rAU, const double* gradP3, double* out3){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
    const double r = rAU[i];
    for(int c=0;c<3;++c){ const int id=3*i+c; out3[id] = U3[id] + r*gradP3[id]; }
}
// fvm source sub: A.source -= B.source  (scalar) ; with sign
__global__ void kLduSubDiag(int n, double* diag, const double* bdiag, double sign){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) diag[i] += sign*bdiag[i];
}
__global__ void kLduSubFace(int n, double* up, double* lo, const double* bup, const double* blo, double sign){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){ up[i]+=sign*bup[i]; lo[i]+=sign*blo[i]; }
}
__global__ void kLduSubSrc(int n, double* src, const double* bsrc, double sign){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) src[i]+=sign*bsrc[i];
}
__global__ void kLduSubSrcV(int n, double* src, const double* bsrc, double sign){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) src[i]+=sign*bsrc[i];
}
__global__ void kLduSubBnd(int n, double* bd, double* bda, const double* bbd, const double* bbda, double sign){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){ bd[i]+=sign*bbd[i]; bda[i]+=bbda[i]; }
}
__global__ void kLduSubOff(int n, double* off, double* cp, const double* boff, const double* bcp, double sign){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n){ off[i]+=sign*boff[i]; cp[i]+=sign*bcp[i]; }
}
// porosity (outDuct DarcyForchheimer f=36 isotropic, d=0):
//   diag += V*108*rho*|U| ; source += 72*V*rho*|U|*U
__global__ void kPorosity(int nCellZone, const int* cells, const double* V, const double* rho, const double* U,
                          double* diag, double* src3){
    int k=blockIdx.x*blockDim.x+threadIdx.x; if(k>=nCellZone) return;
    int i=cells[k];
    double ux=U[3*i], uy=U[3*i+1], uz=U[3*i+2];
    double um=sqrt(ux*ux+uy*uy+uz*uz);
    double c = V[i]*rho[i]*um;
    diag[i] += 108.0*c;
    src3[3*i]   += 72.0*c*ux;
    src3[3*i+1] += 72.0*c*uy;
    src3[3*i+2] += 72.0*c*uz;
}
// T stress tensor: T = -rhoNuEff*dev2(T(gradU))   (gradU: [9*i + 3*r + c] = dU_r/dx_c)
__global__ void kStressTensor(int n, const double* g, const double* rhoNuEff, double* T){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
    const double* gi = g + 9*i;
    double* ti = T + 9*i;
    // A_ij = T(gradU)_ij = gi[3*j + i] ; tr = gi[0]+gi[4]+gi[8]
    double tr = gi[0]+gi[4]+gi[8];
    double r = rhoNuEff[i];
    for(int a=0;a<3;++a) for(int b=0;b<3;++b){
        // OpenFOAM: -rhoNuEff * dev2(T(grad U)); our grad array is row=U comp, col=coord
        // (= T(fvc::grad U)), so S_ab = -(rhoNuEff)*(dU_a/dx_b - 2/3 delta_ab divU)
        double A = gi[3*a + b];
        double d2 = A - (a==b ? (2.0/3.0)*tr : 0.0);
        ti[3*a+b] = -r*d2;
    }
}
// W = T & U  (vector): W_i = T_ij U_j
__global__ void kTensorDotU(int n, const double* T, const double* U, double* W){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
    const double* t=T+9*i; double ux=U[3*i], uy=U[3*i+1], uz=U[3*i+2];
    W[3*i]  = t[0]*ux + t[1]*uy + t[2]*uz;
    W[3*i+1]= t[3]*ux + t[4]*uy + t[5]*uz;
    W[3*i+2]= t[6]*ux + t[7]*uy + t[8]*uz;
}
// div of tensor field: out_j = d(T_ij)/dx_i   (out[3*i+j]); scatter with atomicAdd
__global__ void kDivTensorFaces(const Mesh m, const double* T, double* out3){
    int f = blockIdx.x*blockDim.x + threadIdx.x;
    if(f >= m.nFaces) return;
    int own = m.owner[f];
    double Tf[9];
    if(f < m.nInternalFaces){
        int nb = m.neighbour[f]; double w = m.weight[f];
        const double* t0 = T + 9*own; const double* t1 = T + 9*nb;
        for(int k=0;k<9;++k) Tf[k] = w*t0[k] + (1.0-w)*t1[k];
    } else {
        const double* t0 = T + 9*own;
        for(int k=0;k<9;++k) Tf[k] = t0[k];
    }
    double sx=m.sf[3*f], sy=m.sf[3*f+1], sz=m.sf[3*f+2];
    for(int j=0;j<3;++j){
        double fl = sx*Tf[j] + sy*Tf[3+j] + sz*Tf[6+j];
        atomicAdd(&out3[3*own + j], fl);
        if(f < m.nInternalFaces) atomicAdd(&out3[3*m.neighbour[f] + j], -fl);
    }
}
// div of vector field: out = d(W_i)/dx_i (by Gauss faces)
__global__ void kDivVecFaces(const Mesh m, const double* W, double* out){
    int f = blockIdx.x*blockDim.x + threadIdx.x;
    if(f >= m.nFaces) return;
    int own = m.owner[f];
    double wx,wy,wz;
    if(f < m.nInternalFaces){
        int nb = m.neighbour[f]; double w = m.weight[f];
        wx = w*W[3*own]   + (1-w)*W[3*nb];
        wy = w*W[3*own+1] + (1-w)*W[3*nb+1];
        wz = w*W[3*own+2] + (1-w)*W[3*nb+2];
    } else { wx=W[3*own]; wy=W[3*own+1]; wz=W[3*own+2]; }
    double fl = m.sf[3*f]*wx + m.sf[3*f+1]*wy + m.sf[3*f+2]*wz;
    atomicAdd(&out[own], fl);
    if(f < m.nInternalFaces) atomicAdd(&out[m.neighbour[f]], -fl);
}
__global__ void kDivV(int n, const double* x, double* o){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) o[i]=x[i]; }
// multiply cell field by V: out = V*f  (for div of volField -> addCellFieldToSource)
__global__ void kMulV(int n, const double* V, const double* f, double* o){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) o[i]=V[i]*f[i];
}
__global__ void kDivByV(int n, const double* V, double* x){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) x[i]/=V[i];
}
// --- device helpers --------------------------------------------------------
static void dzero(double* d, size_t n){ cudaMemset(d, 0, n*sizeof(double)); }
static void dcopy(double* dst, const double* src, size_t n){ cudaMemcpy(dst, src, n*sizeof(double), cudaMemcpyDeviceToDevice); }
static void launch(void (*k)(int,double*), ... ) = delete;
static int g_trace = 0;
static inline void trChk(const char* nm, int n){
    if (!g_trace) return;
    cudaError_t e = cudaGetLastError();
    auto t0 = std::chrono::steady_clock::now();
    cudaError_t e2 = cudaDeviceSynchronize();
    double ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
    g_waitMs += ms;
    fprintf(stderr, "[TR] %-24s n=%d err=%s sync=%s hostms=%.3f\n", nm, n, cudaGetErrorString(e), cudaGetErrorString(e2), ms);
    fflush(stderr);
    if (e2 != cudaSuccess) exit(2);
}
#define LK(k, n, ...)  do { k<<<nblk(n), BS>>>(n, __VA_ARGS__); trChk(#k, (int)(n)); } while(0)   // kernels taking 'int n' first
#define LKM(k, n, ...) do { k<<<nblk(n), BS>>>(__VA_ARGS__); trChk(#k, (int)(n)); } while(0)       // kernels taking Mesh first



__global__ void kDeint(int n, const double* U3, int comp, double* out){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) out[i]=U3[3*i+comp]; }
__global__ void kDeintB(int n, const double* U3, int comp, double* out){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) out[i]=U3[3*i+comp]; }
__global__ void kInt3(int n, const double* a, const double* b, const double* c, double* o){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) return;
    o[3*i]=a[i]; o[3*i+1]=b[i]; o[3*i+2]=c[i];
}
__global__ void kLduSubSrcStride(int n, double* src3, int comp, const double* bsrc, double sign){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) src3[3*i+comp]+= sign*bsrc[i];
}
__global__ void kMuEff(int n, const double* mu, const double* rho, const double* nut, double* o){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) o[i]=mu[i]+rho[i]*nut[i];
}
__global__ void kCDkInit(int n, double aO2, const double* gK, const double* gO, const double* om, double* out){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
    double dot = gK[3*i]*gO[3*i] + gK[3*i+1]*gO[3*i+1] + gK[3*i+2]*gO[3*i+2];
    out[i] = 2.0*aO2*dot/om[i];
}
__global__ void kAlphatCInit(int n, const double* rho, const double* nut, double prt, double* out){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) out[i] = rho[i]*nut[i]/prt;
}

__global__ void kCopyBFromC(int n, const int* faceCells, const double* fc, double* fb){
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) fb[i] = fc[faceCells[i]];
}
__global__ void kDivByV3(int n, const double* V, double* x3){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) return;
    double v=V[i]; x3[3*i]/=v; x3[3*i+1]/=v; x3[3*i+2]/=v;
}
__global__ void kFluxDot(int nF, const double* V3, const double* sf, double* o){
    int f=blockIdx.x*blockDim.x+threadIdx.x; if(f<nF) o[f]=V3[3*f]*sf[3*f]+V3[3*f+1]*sf[3*f+1]+V3[3*f+2]*sf[3*f+2];
}
__global__ void kMulElem(int n, const double* a, const double* b, double* o){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) o[i]=a[i]*b[i];
}
__global__ void kTripleDiv(int n, const double* a, const double* b, const double* c, double* o){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) o[i]=a[i]/b[i]*c[i];
}
__global__ void kSubTriple(int n, const double* a, const double* b, double* c){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) c[i]-=a[i]*c[i]/b[i];
}
__global__ void kBndRhoRAU(int nB, const int* own, const double* rhoB, const double* rAU, double* o){
    int k=blockIdx.x*blockDim.x+threadIdx.x; if(k<nB) o[k]=rhoB[k]*rAU[own[k]];
}
__global__ void kBndFromCellV(int nB, const int* own, const double* c3, double* b3){
    int k=blockIdx.x*blockDim.x+threadIdx.x; if(k>=nB) return;
    int i=own[k]; b3[3*k]=c3[3*i]; b3[3*k+1]=c3[3*i+1]; b3[3*k+2]=c3[3*i+2];
}

// ddt(rho, f) with distinct rhoNew / rhoOld (OF EulerDdtScheme): diag += V*rhoN/dt ; src += V*rhoO*fOld/dt
__global__ void kDdtDiagS(int n, const double* V, const double* rhoN, double invDt, double* diag){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
    diag[i] += V[i]*(rhoN ? rhoN[i] : 1.0)*invDt;
}
__global__ void kDdtSrcS(int n, const double* V, const double* rhoO, const double* fO, double invDt, double* src){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
    src[i] += V[i]*(rhoO ? rhoO[i] : 1.0)*(fO ? fO[i] : 1.0)*invDt;
}
__global__ void kDdtSrcV(int n, const double* V, const double* rhoO, const double* fO3, double invDt, double* src3){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
    double c = V[i]*(rhoO ? rhoO[i] : 1.0)*invDt;
    src3[3*i]   += c*fO3[3*i];
    src3[3*i+1] += c*fO3[3*i+1];
    src3[3*i+2] += c*fO3[3*i+2];
}

// ============================ driver =======================================
struct SF { ScalarField f; std::vector<int> md; };
struct VF { VectorField f; std::vector<int> md; };
static std::vector<double> hget(const double* d, size_t n){ std::vector<double> v(n); if(n) devD2H(v.data(), d, n*sizeof(double)); return v; }

// --------------------------------------------------------------------------
// OF7 ascii snapshot writer (PoC diagnostics only; the loader never re-reads
// these files). Writes internalField + boundaryField per patch.
// --------------------------------------------------------------------------
static void ofHeader(std::ofstream& os, const std::string& cls, const std::string& name,
                     const std::string& dims)
{
    os << "/*--------------------------------*- C++ -*----------------------------------*\\\n"
       << "| PoC snapshot (wsGpu) -- diagnostic only, not a production OpenFOAM file       |\n"
       << "\\*---------------------------------------------------------------------------*/\n"
       << "FoamFile\n{\n    version     2.0;\n    format      ascii;\n"
       << "    class       " << cls << ";\n    object      " << name << ";\n}\n"
       << "dimensions      " << dims << ";\n\n";
}

static std::string ofBndType(const Mesh& m, const SF& f, int pi)
{
    const std::string& tn = f.f.bc[pi].typeName;
    if (!tn.empty() && tn != "calculated") return tn;
    return m.patches[pi].type;
}

static void writeOFScalar(const std::string& dir, const Mesh& m, const std::string& name,
                          const SF& f, const std::string& dims)
{
    std::filesystem::create_directories(dir);
    std::ofstream os(dir + "/" + name);
    if (!os) return;
    ofHeader(os, "volScalarField", name, dims);
    std::vector<double> c = hget(f.f.c, (size_t)m.nCells);
    os << std::scientific << std::setprecision(10);
    os << "internalField   nonuniform List<scalar>\n" << m.nCells << "\n(\n";
    for (double v : c) os << v << "\n";
    os << ");\n\nboundaryField\n{\n";
    std::vector<double> b = hget(f.f.b, (size_t)m.nBndFaces);
    for (int pi = 0; pi < m.nPatches(); ++pi) {
        const Patch& pa = m.patches[pi];
        if (pa.nFaces == 0) continue;
        int off = pa.startFace - m.nInternalFaces;
        os << "    " << pa.name << "\n    {\n        type            " << ofBndType(m, f, pi) << ";\n"
           << "        value           nonuniform List<scalar>\n" << pa.nFaces << "\n(\n";
        for (int k = 0; k < pa.nFaces; ++k) os << b[off + k] << "\n";
        os << "        );\n    }\n";
    }
    os << "}\n";
}

static void writeOFVector(const std::string& dir, const Mesh& m, const std::string& name,
                          const VF& f, const std::string& dims)
{
    std::filesystem::create_directories(dir);
    std::ofstream os(dir + "/" + name);
    if (!os) return;
    ofHeader(os, "volVectorField", name, dims);
    std::vector<double> c = hget(f.f.c, (size_t)3 * m.nCells);
    os << std::scientific << std::setprecision(10);
    os << "internalField   nonuniform List<vector>\n" << m.nCells << "\n(\n";
    for (int i = 0; i < m.nCells; ++i)
        os << "(" << c[3*i] << " " << c[3*i+1] << " " << c[3*i+2] << ")\n";
    os << ");\n\nboundaryField\n{\n";
    std::vector<double> b = hget(f.f.b, (size_t)3 * m.nBndFaces);
    for (int pi = 0; pi < m.nPatches(); ++pi) {
        const Patch& pa = m.patches[pi];
        if (pa.nFaces == 0) continue;
        int off = pa.startFace - m.nInternalFaces;
        os << "    " << pa.name << "\n    {\n        type            " << m.patches[pi].type << ";\n"
           << "        value           nonuniform List<vector>\n" << pa.nFaces << "\n(\n";
        for (int k = 0; k < pa.nFaces; ++k)
            os << "(" << b[3*(off+k)] << " " << b[3*(off+k)+1] << " " << b[3*(off+k)+2] << ")\n";
        os << "        );\n    }\n";
    }
    os << "}\n";
}

static std::string ofTimeName(double t){
    std::ostringstream os; os << std::setprecision(10) << t; return os.str();
}

static void writeOFPhi(const std::string& dir, const Mesh& m, const SurfaceField& phi)
{
    std::filesystem::create_directories(dir);
    std::ofstream os(dir + "/phi");
    if (!os) return;
    ofHeader(os, "surfaceScalarField", "phi", "[1 0 -1 0 0 0 0]");
    std::vector<double> f = hget(phi.f, (size_t)m.nFaces);
    os << std::scientific << std::setprecision(10);
    os << "internalField   nonuniform List<scalar>\n" << m.nInternalFaces << "\n(\n";
    for (int i = 0; i < m.nInternalFaces; ++i) os << f[i] << "\n";
    os << ");\n\nboundaryField\n{\n";
    for (int pi = 0; pi < m.nPatches(); ++pi) {
        const Patch& pa = m.patches[pi];
        if (pa.nFaces == 0) continue;
        os << "    " << pa.name << "\n    {\n        type            " << m.patches[pi].type << ";\n"
           << "        value           nonuniform List<scalar>\n" << pa.nFaces << "\n(\n";
        for (int k = 0; k < pa.nFaces; ++k) os << f[pa.startFace + k] << "\n";
        os << "        );\n    }\n";
    }
    os << "}\n";
}

static SF mkS(const Mesh& m){ SF s; allocScalar(m, s.f); s.md.assign(m.nPatches(), 1); return s; }
static VF mkV(const Mesh& m){ VF s; allocVector(m, s.f); s.md.assign(m.nPatches(), 1); return s; }
enum { MDIR=0, MZERO=1, MCYC=2, MTOTP=3, MPIV=4, MSYM=5, MWALL=6, MLOAD=7 };

int main(int argc, char** argv)
{
    std::string caseDir = (argc > 1) ? argv[1] : "/home/hpcuser/ws/wsGpu/ref/case";
    std::string tdir    = (argc > 2) ? argv[2] : "0.0019616331";
    std::string outDir  = (argc > 3) ? argv[3] : "/home/hpcuser/ws/wsGpu/results/poc";
    g_trace = getenv("POC_TRACE") ? 1 : 0;
    const double dt = 1e-7;
    const int nSteps = getenv("POC_NSTEPS") ? std::max(1, atoi(getenv("POC_NSTEPS"))) : 5; // default 5 steps x 4 outer = 20 outers
    const int nOuter = 4, nCorr = 2, nNonOrth = 1;
    // frozen-case start time (parsed from the input time dir name); step s writes
    // to <outDir>/<tStart + s*dt>. Local ref/case/system/controlDict is absent,
    // so the OF7 default snapshot field list below is used.
    double tStart = 0.0;
    try { tStart = std::stod(tdir); } catch (...) { tStart = 0.0; }
    const double alphaU = 0.5, alphaH = 0.5, alphaW = 0.5, alphaP = 0.3;
    const double pMin = 1e4, pMax = 2e6;
    const double wCrit = 0.03;     // 1 - WilsonLine(0.97)
    const double p0Mot = 901325.0; // totalPressure p0 at motive_inlet
    std::filesystem::create_directories(outDir);

    Mesh m;
    { ST t("00_loadMesh"); loadMesh(caseDir, m); }
    const int nC = m.nCells, nI = m.nInternalFaces, nF = m.nFaces, nB = m.nBndFaces;
    const int nP = m.nPatches();
    printf("[poc] nCells=%d nInt=%d nFaces=%d nBnd=%d nPatches=%d\n", nC, nI, nF, nB, nP);

    const int pMot = m.patchId("motive_inlet"), pSuc = m.patchId("suction_inlet"), pOut = m.patchId("outlet");
    const int pAx  = m.patchId("axis_rod"), pCm = m.patchId("cyclicMinus"), pCp = m.patchId("cyclicPlus");
    printf("[poc] patch ids: mot=%d suc=%d out=%d ax=%d cm=%d cp=%d\n", pMot, pSuc, pOut, pAx, pCm, pCp);
    if (pMot < 0 || pSuc < 0 || pOut < 0 || pAx < 0 || pCm < 0 || pCp < 0) { fprintf(stderr, "bad patch ids\n"); return 1; }

    // ---------------- load frozen fields
    SF p, T, rho, wf, kk, om, nut, alphat;
    VF U;
    SurfaceField phi;
    {
        ST t("00_loadFields");
        loadScalarField(caseDir, tdir, "p", m, p.f);
        loadScalarField(caseDir, tdir, "T", m, T.f);
        loadScalarField(caseDir, tdir, "rho", m, rho.f);
        loadScalarField(caseDir, tdir, "w", m, wf.f);
        loadScalarField(caseDir, tdir, "k", m, kk.f);
        loadScalarField(caseDir, tdir, "omega", m, om.f);
        loadScalarField(caseDir, tdir, "nut", m, nut.f);
        loadScalarField(caseDir, tdir, "alphat", m, alphat.f);
        loadVectorField(caseDir, tdir, "U", m, U.f);
        loadSurfaceField(caseDir, tdir, "phi", m, phi);
    }

    // ---------------- cyclic pairing / rotation (wedge ~2.5 deg about x)
    int *dCM = nullptr, *dCP = nullptr;
    double csM = 1, snM = 0, csP = 1, snP = 0;
    {
        ST t("00_cyclicSetup");
        const Patch& cm = m.patches[pCm]; const Patch& cp = m.patches[pCp];
        std::vector<double> cfH = hget(m.cf, (size_t)3 * nF);
        std::vector<int> ownH((size_t)nF); devD2H(ownH.data(), m.owner, (size_t)nF * sizeof(int));
        if (cm.nFaces != cp.nFaces) { fprintf(stderr, "cyclic face count mismatch\n"); return 1; }
        int n = cm.nFaces;
        double angSum = 0;
        for (int k = 0; k < n; ++k) {
            int fm = cm.startFace + k, fp = cp.startFace + k;
            double pm = atan2(cfH[3*fm+2], cfH[3*fm+1]), pp = atan2(cfH[3*fp+2], cfH[3*fp+1]);
            double d = pp - pm; while (d > M_PI) d -= 2*M_PI; while (d < -M_PI) d += 2*M_PI;
            angSum += d;
        }
        double ang = angSum / n, ca = cos(ang), sa = sin(ang);
        double emax = 0, dcmax = 0, dcmin = 1e300;
        std::vector<double> dc(n, 0.0), wt(n, 0.5), zc(3*(size_t)n, 0.0);
        for (int k = 0; k < n; ++k) {
            int fm = cm.startFace + k, fp = cp.startFace + k;
            double y = cfH[3*fm+1], z = cfH[3*fm+2];
            double yr = ca*y - sa*z, zr = sa*y + ca*z;
            double ex = cfH[3*fp] - cfH[3*fm], ey = cfH[3*fp+1] - yr, ez = cfH[3*fp+2] - zr;
            emax = std::max(emax, sqrt(ex*ex + ey*ey + ez*ez));
            double dx = cfH[3*fp]-cfH[3*fm], dy = cfH[3*fp+1]-cfH[3*fm+1], dz = cfH[3*fp+2]-cfH[3*fm+2];
            double dd = sqrt(dx*dx + dy*dy + dz*dz);
            dcmax = std::max(dcmax, dd); dcmin = std::min(dcmin, dd);
            dc[k] = 1.0 / std::max(dd, 1e-30);
        }
        printf("[poc] cyclic: angle=%.9f rad (%.4f deg)  index-match maxerr=%.3e  |dCf| in [%.3e, %.3e]\n",
               ang, ang*180/M_PI, emax, dcmin, dcmax);
        if (emax > 1e-7) { fprintf(stderr, "cyclic not index-aligned -> abort\n"); return 1; }  // write precision ~1e-8*nn
        double csF = cos(ang), snF = sin(ang);   // OF cyclic forwardT: full wedge rotation (not half)
        csM = csF; snM = -snF; csP = csF; snP = snF;
        std::vector<int> mCM(n), mCP(n);
        for (int k = 0; k < n; ++k) { mCM[k] = ownH[cp.startFace + k]; mCP[k] = ownH[cm.startFace + k]; }
        dCM = devAllocN<int>(n); devH2D(dCM, mCM.data(), (size_t)n * sizeof(int));
        dCP = devAllocN<int>(n); devH2D(dCP, mCP.data(), (size_t)n * sizeof(int));
        devH2D(m.patches[pCm].deltaCoeff, dc.data(), (size_t)n * sizeof(double));
        devH2D(m.patches[pCp].deltaCoeff, dc.data(), (size_t)n * sizeof(double));
        devH2D(m.patches[pCm].weight, wt.data(), (size_t)n * sizeof(double));
        devH2D(m.patches[pCp].weight, wt.data(), (size_t)n * sizeof(double));
        devH2D(m.patches[pCm].corr, zc.data(), 3*(size_t)n * sizeof(double));
        devH2D(m.patches[pCp].corr, zc.data(), 3*(size_t)n * sizeof(double));
    }

    // ---------------- BC modes
    auto mz = [&](){ return std::vector<int>(nP, MZERO); };
    p.md = mz();  p.md[pMot] = MTOTP; p.md[pSuc] = MDIR; p.md[pOut] = MDIR; p.md[pCm] = MCYC; p.md[pCp] = MCYC;
    T.md = mz();  T.md[pMot] = MDIR; T.md[pSuc] = MDIR; T.md[pCm] = MCYC; T.md[pCp] = MCYC;
    rho.md.assign(nP, MZERO);   // calculated BC: b stays as loaded (init) / thermo-updated by rhoUpdate; do NOT refresh to cell
    wf.md = mz(); wf.md[pMot] = MDIR; wf.md[pSuc] = MDIR; wf.md[pCm] = MCYC; wf.md[pCp] = MCYC;
    kk.md = mz(); kk.md[pMot] = MDIR; kk.md[pSuc] = MDIR; kk.md[pCm] = MCYC; kk.md[pCp] = MCYC;
    om.md = mz(); om.md[pMot] = MDIR; om.md[pSuc] = MDIR; om.md[pCm] = MCYC; om.md[pCp] = MCYC;
    om.md[pAx] = MZERO;
    nut.md.assign(nP, MLOAD); alphat.md.assign(nP, MLOAD);  // calculated patches: keep file b at init
    // wall: nutkWallFunction / alphatWallFunction -> loaded at init, updated by turbCorrect;
    // symmetryPlane: scalar zeroGradient (b=c); cyclic: neighbour match.
    for (int i = 0; i < nP; ++i) {
        if (m.patches[i].type == "wall") { nut.md[i] = MWALL; alphat.md[i] = MWALL; }
        else if (m.patches[i].type == "symmetryPlane") { nut.md[i] = MZERO; alphat.md[i] = MZERO; }
        else if (m.patches[i].type == "cyclic") { nut.md[i] = MCYC; alphat.md[i] = MCYC; }
    }
    nut.md[pCm] = MCYC; nut.md[pCp] = MCYC; alphat.md[pCm] = MCYC; alphat.md[pCp] = MCYC;
    U.md = mz(); U.md[pMot] = MPIV; U.md[pSuc] = MPIV; U.md[pOut] = MZERO; U.md[pAx] = MSYM;
    U.md[pCm] = MCYC; U.md[pCp] = MCYC;
    for (int i = 0; i < nP; ++i) if (m.patches[i].type == "wall") { U.md[i] = MDIR; om.md[i] = MDIR; }

    U.f.bn = devAllocN<double>(3 * (size_t)nB);
    // ---------------- aux allocations
    SF he = mkS(m), heGas = mkS(m), psi = mkS(m), psiG = mkS(m), rhoG = mkS(m), mu = mkS(m), alpha = mkS(m),
       alphaEff = mkS(m), Cp = mkS(m), tsat = mkS(m), dpsdT = mkS(m), Lf = mkS(m), rhos = mkS(m),
       muG = mkS(m), alphaG = mkS(m), muL = mkS(m), alphaL = mkS(m), rhoL = mkS(m),
       K = mkS(m), dpdt = mkS(m), rhoOld = mkS(m), heOld = mkS(m), wOld = mkS(m), pOld = mkS(m),
       KOld = mkS(m), pPrev = mkS(m), heTmp = mkS(m), QTmp = mkS(m), Told = mkS(m);
    VF UOld = mkV(m);
    he.md = T.md;  // he: Dirichlet at fixed-T inlets (motive/suction), lagged cyclic, zeroGrad elsewhere
    const size_t N3 = 3*(size_t)nC;
    double* gradP   = devAllocN<double>(N3);
    double* gradU   = devAllocN<double>(9*(size_t)nC);
    double* gradHe  = devAllocN<double>(N3);
    double* gradW   = devAllocN<double>(N3);
    double* Tstress = devAllocN<double>(9*(size_t)nC);
    double* Wvec    = devAllocN<double>(N3);
    double* spmv3   = devAllocN<double>(N3);
    double* rAU     = devAllocN<double>(nC);
    double* divN    = devAllocN<double>(nC);
    double* tmpN    = devAllocN<double>(nC);
    double* tmpN2   = devAllocN<double>(nC);
    double* Ux      = devAllocN<double>(nC);
    double* Uy      = devAllocN<double>(nC);
    double* Uz      = devAllocN<double>(nC);
    double* divT3   = devAllocN<double>(N3);
    SurfaceField rhoF, psiF, rhoRAUF, psipF, phidS, phiHbyA, fluxLap, fluxDiv, alphaEffF, KF, rhoNuEffB;
    allocSurface(m, rhoF); allocSurface(m, psiF); allocSurface(m, rhoRAUF); allocSurface(m, psipF);
    allocSurface(m, phidS); allocSurface(m, phiHbyA); allocSurface(m, fluxLap); allocSurface(m, fluxDiv); allocSurface(m, alphaEffF); allocSurface(m, KF); allocSurface(m, rhoNuEffB);

    // outDuct cellZone (fvOptions explicitPorositySource, DarcyForchheimer f=(36,36,36), d=0)
    std::vector<int> zoneCells;
    {
        std::ifstream zf(caseDir + "/constant/polyMesh/sets/outDuct");
        std::string line; bool inList = false;
        while (std::getline(zf, line)) {
            if (!inList) { if (line.find('(') != std::string::npos) inList = true; continue; }
            if (line.find(')') != std::string::npos) break;
            std::istringstream is(line); int id; while (is >> id) zoneCells.push_back(id);
        }
    }
    int nZone = (int)zoneCells.size();
    int* dZone = devAllocN<int>(nZone ? nZone : 1);
    if (nZone) devH2D(dZone, zoneCells.data(), (size_t)nZone * sizeof(int));
    printf("[poc] outDuct cellZone: %d cells\n", nZone);

    // Solver controls (fvSolution)
    auto ctrlS = [](double tol, double relTol, int nSweeps){ SolveCtrl c; c.tol = tol; c.relTol = relTol; c.maxIter = getenv("POC_MAXITER") ? atoi(getenv("POC_MAXITER")) : 1000; c.nSweeps = nSweeps; return c; };
    SolveCtrl cU = ctrlS(1e-9, 0.05, 2), cUf = ctrlS(1e-10, 0.0, 1);
    SolveCtrl cH = ctrlS(1e-9, 0.05, 2), cHf = ctrlS(1e-10, 0.0, 1);
    SolveCtrl cW = ctrlS(1e-9, 0.05, 2), cWf = ctrlS(1e-10, 0.0, 1);
    SolveCtrl cP = ctrlS(1e-9, 0.02, 1), cPf = ctrlS(1e-10, 0.0, 1);
    SolveCtrl cTurb = ctrlS(1e-9, 0.05, 2);   // k / omega (smoothSolver symGS)
    SolveCtrl cTurbF = ctrlS(1e-8, 0.05, 2);  // "(k|omega)Final" in fvSolution: tol 1e-8
    TurbContext* tctx = turbCreateContext(m);
    double* dYCell = devAllocN<double>(m.nCells);
    wallDistY(m, dYCell, nullptr);   // wallDist::y() once (meshWave)
    SolveInfo info;

    // ---------------- boundary refresh helpers ---------------------------------
    auto kindOf = [](int md){ return (md==MCYC) ? BC_CYCLIC : ((md==MDIR||md==MTOTP||md==MPIV) ? BC_FIXED_VALUE : BC_ZERO_GRADIENT); };
    // MWALL: boundary kind for wall-function fields is zeroGradient (values live in b; no refresh)
    auto applyKinds = [&](SF& F){ for (int i = 0; i < nP; ++i) F.f.bc[i].kind = kindOf(F.md[i]); };
    auto applyKindsV = [&](VF& F){ for (int i = 0; i < nP; ++i) F.f.bc[i].kind = kindOf(F.md[i]); };

    bool initPass = false;
    auto refreshS = [&](SF& F){
        applyKinds(F);
        for (int pi = 0; pi < nP; ++pi) {
            const Patch& pa = m.patches[pi];
            if (pa.nFaces == 0) continue;
            int off = pa.startFace - nI;
            int md = F.md[pi];
            if (md == MWALL) {
                // keep wall-function boundary values (loaded at init / set by turbCorrect)
                continue;
            } else if (md == MLOAD && initPass) {
                // init: preserve case-file boundary values (matches OF7 loaded o0_*.b)
                continue;
            } else if (md == MZERO || md == MLOAD) {
                LK(kZeroGradS, pa.nFaces, pa.faceCells, F.f.c, F.f.b + off);
            } else if (md == MCYC) {
                LK(kCycS, pa.nFaces, (pi == pCm) ? dCM : dCP, F.f.c, F.f.b + off);
            }
        }
    };
    auto refreshV = [&](VF& F){
        applyKindsV(F);
        for (int pi = 0; pi < nP; ++pi) {
            const Patch& pa = m.patches[pi];
            if (pa.nFaces == 0) continue;
            int off = pa.startFace - nI;
            int md = F.md[pi];
            if (md == MZERO) LK(kZeroGradV, pa.nFaces, pa.faceCells, F.f.c, F.f.b + 3*off);
            else if (md == MSYM) LK(kSymV, pa.nFaces, pa.faceCells, m.sf + 3*pa.startFace, m.magSf + pa.startFace, F.f.c, F.f.b + 3*off);
            else if (md == MCYC) {
                const int* nbCell = (pi == pCm) ? dCM : dCP;
                double cs = (pi == pCm) ? csM : csP, sn = (pi == pCm) ? snM : snP;
                LK(kCycVFace, pa.nFaces, pa.faceCells, nbCell, pa.weight, F.f.c, F.f.b + 3*off, cs, sn);
                if (F.f.bn) LK(kCycVNeighbour, pa.nFaces, nbCell, F.f.c, F.f.bn + 3*off, cs, sn);
            }
        }
    };

    // ---------------- thermo ------------------------------------------------
    // wetSteamSystem: gasProps (p,T) -> Cp/rhoG/psiG/muG/alphaG/tsat/dpsdT;
    // rhos=rho_g(p,tsat); L=Cp*(T-tsat)+dpsdT*tsat/rhos; liquid mu/alpha; mu/alpha mixture.
    auto thermoProps = [&](){
        gasPropsPts(nC, p.f.c, T.f.c, nullptr, Cp.f.c, nullptr, rhoG.f.c, psiG.f.c, muG.f.c, alphaG.f.c, tsat.f.c, dpsdT.f.c);
        gasPropsPts(nB, p.f.b, T.f.b, nullptr, Cp.f.b, nullptr, rhoG.f.b, psiG.f.b, muG.f.b, alphaG.f.b, tsat.f.b, dpsdT.f.b);
        gasPropsPts(nC, p.f.c, tsat.f.c, nullptr, nullptr, nullptr, rhos.f.c, nullptr, nullptr, nullptr, nullptr, nullptr);
        gasPropsPts(nB, p.f.b, tsat.f.b, nullptr, nullptr, nullptr, rhos.f.b, nullptr, nullptr, nullptr, nullptr, nullptr);
        LK(kLbuild, nC, Cp.f.c, T.f.c, tsat.f.c, dpsdT.f.c, rhos.f.c, Lf.f.c);
        LK(kLbuild, nB, Cp.f.b, T.f.b, tsat.f.b, dpsdT.f.b, rhos.f.b, Lf.f.b);
        liquidPropsPts(nC, p.f.c, T.f.c, muL.f.c, alphaL.f.c, rhoL.f.c);
        liquidPropsPts(nB, p.f.b, T.f.b, muL.f.b, alphaL.f.b, rhoL.f.b);
        LK(kMixProp, nC, wf.f.c, muG.f.c, muL.f.c, mu.f.c);
        LK(kMixProp, nB, wf.f.b, muG.f.b, muL.f.b, mu.f.b);
        LK(kMixProp, nC, wf.f.c, alphaG.f.c, alphaL.f.c, alpha.f.c);
        LK(kMixProp, nB, wf.f.b, alphaG.f.b, alphaL.f.b, alpha.f.b);
        // alphaEff = alpha + alphat
        LK(kLin2, nC, 1.0, alpha.f.c, 1.0, alphat.f.c, alphaEff.f.c);
        LK(kLin2, nB, 1.0, alpha.f.b, 1.0, alphat.f.b, alphaEff.f.b);
    };
    // psi FD (cells & boundary) -- wetSteamSystem::correct
    auto psiUpdate = [&](){
        eqPsiPts(nC, p.f.c, wf.f.c, he.f.c, psiG.f.c, psi.f.c);
        eqPsiPts(nB, p.f.b, wf.f.b, he.f.b, psiG.f.b, psi.f.b);
    };
    // rho = rhoG/(1-w)
    auto rhoUpdate = [&](){
        LK(kRhoMix, nC, rhoG.f.c, wf.f.c, rho.f.c);
        LK(kRhoMix, nB, rhoG.f.b, wf.f.b, rho.f.b);
    };
    // fixed-T boundary values (motive/suction fixedValue) -- stored host-side
    std::vector<double> TfixB(nB);
    { devD2H(TfixB.data(), T.f.b, (size_t)nB*sizeof(double)); }

    // steam.correct(): Q=w*L; gas.he=he+Q; gas.correct() -> T=THE(heGas,p); he=gas.he-Q; psi FD
    auto steamCorrect = [&](){
        thermoProps();
        LK(kMul, nC, wf.f.c, Lf.f.c, QTmp.f.c);
        LK(kMul, nB, wf.f.b, Lf.f.b, QTmp.f.b);
        LK(kLin2, nC, 1.0, he.f.c, 1.0, QTmp.f.c, heGas.f.c);
        LK(kLin2, nB, 1.0, he.f.b, 1.0, QTmp.f.b, heGas.f.b);
        invertTPts(nC, p.f.c, heGas.f.c, T.f.c);
        invertTPts(nB, p.f.b, heGas.f.b, T.f.b);
        for (int pi = 0; pi < nP; ++pi) {
            if (T.md[pi] != MDIR) continue;
            const Patch& pa = m.patches[pi]; int off = pa.startFace - nI;
            devH2D(T.f.b + off, TfixB.data() + off, (size_t)pa.nFaces*sizeof(double));
        }
        refreshS(T); refreshS(wf);
        gasPropsPts(nB, p.f.b, T.f.b, heGas.f.b, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        LK(kLin2, nC, 1.0, heGas.f.c, -1.0, QTmp.f.c, he.f.c);
        LK(kLin2, nB, 1.0, heGas.f.b, -1.0, QTmp.f.b, he.f.b);
        thermoProps();
        psiUpdate();
    };

    // -----------------------------------------------------------------------
    SF rhoNuEff = mkS(m), rhoRAU = mkS(m), psipFld = mkS(m), Sx = mkS(m), Sy = mkS(m), Sz = mkS(m);
    Sx.f.bn = devAllocN<double>(nB); Sy.f.bn = devAllocN<double>(nB); Sz.f.bn = devAllocN<double>(nB);
    VF HbyA = mkV(m);
    double* gradUPlain = devAllocN<double>(9*(size_t)nC);
    double* HbyAF    = devAllocN<double>(3*(size_t)nF);
    double* plch     = devAllocN<double>(nC);
    {
        ST t("01_init");
        // zeroGradient/symmetry/cyclic patches have no stored value in the OF field files
        // (or a stale one): refresh boundary values from the md table BEFORE any thermo call,
        // otherwise T.b/w.b = 0 on walls -> gasProps(T=0) = NaN -> rho.b/mu.b/alpha.b NaN.
        refreshS(T); refreshS(wf); refreshS(p); refreshV(U);
        initPass = true; refreshS(nut); refreshS(alphat); initPass = false;  // preserve loaded calculated/wall b at init
        LK(kLin2, nC, 1.0, alpha.f.c, 1.0, alphat.f.c, alphaEff.f.c);
        LK(kLin2, nB, 1.0, alpha.f.b, 1.0, alphat.f.b, alphaEff.f.b);
        gasPropsPts(nC, p.f.c, T.f.c, heGas.f.c, Cp.f.c, nullptr, rhoG.f.c, psiG.f.c, muG.f.c, alphaG.f.c, tsat.f.c, dpsdT.f.c);
        gasPropsPts(nB, p.f.b, T.f.b, heGas.f.b, Cp.f.b, nullptr, rhoG.f.b, psiG.f.b, muG.f.b, alphaG.f.b, tsat.f.b, dpsdT.f.b);
        thermoProps();
        // rho BC calculated: cyclic/patches without explicit file value get thermo boundary rhoG/(1-w)
        LK(kRhoMix, nB, rhoG.f.b, wf.f.b, rho.f.b);
        // OF7 kOmegaSST constructor -> correctNut(): nut = a1*k/max(a1*omega, b1*F23*sqrt(S2)),
        // S2=2*magSqr(symm(gradU)); then EddyDiffusivity: alphat=rho*nut/Prt. b stays as loaded.
        {
            double *S2I = devAllocN<double>(nC), *GbI = devAllocN<double>(nC);
            double *gKI = devAllocN<double>(3*(size_t)nC), *gOI = devAllocN<double>(3*(size_t)nC);
            double *CDkI = devAllocN<double>(nC), *F1I = devAllocN<double>(nC), *F23I = devAllocN<double>(nC);
            refreshS(kk); refreshS(om);
            turbS2GbyNu(m, U.f, S2I, GbI);
            gradS(m, kk.f, gKI, false);
            gradS(m, om.f, gOI, false);
            LK(kCDkInit, nC, 0.856, gKI, gOI, om.f.c, CDkI);
            turbBlendFunctions(m, dYCell, kk.f, om.f, S2I, mu.f, rho.f, CDkI, F1I, F23I);
            turbCorrectNut(m, kk.f, om.f, S2I, F23I, rho.f, mu.f, nut.f);
            LK(kAlphatCInit, nC, rho.f.c, nut.f.c, 0.85, alphat.f.c);
        // OF correctBoundaryConditions for alphat: symmetry/cyclic boundary values copy cell value
        for (int pi = 0; pi < m.nPatches(); ++pi) {
            const Patch& pa = m.patches[pi];
            if (pa.type == "symmetryPlane" || pa.type == "symmetry" || pa.type == "cyclic") {
                int off = pa.startFace - nI;
                kCopyBFromC<<<(pa.nFaces+255)/256,256>>>(
                    pa.nFaces, pa.faceCells, alphat.f.c, alphat.f.b + off);
            }
        }
            if (const char* pd = getenv("POC_PROBE")) {
                dumpRaw(std::string(pd)+"/init_S2_c.bin", S2I, nC);
                dumpRaw(std::string(pd)+"/init_F1_c.bin", F1I, nC);
                dumpRaw(std::string(pd)+"/init_F23_c.bin", F23I, nC);
                dumpRaw(std::string(pd)+"/init_CDk_c.bin", CDkI, nC);
                dumpRaw(std::string(pd)+"/init_GbyNu_c.bin", GbI, nC);
            }
            devFree(S2I); devFree(GbI); devFree(gKI); devFree(gOI); devFree(CDkI); devFree(F1I); devFree(F23I);
        }
        LK(kLin2, nC, 1.0, alpha.f.c, 1.0, alphat.f.c, alphaEff.f.c);
        LK(kLin2, nB, 1.0, alpha.f.b, 1.0, alphat.f.b, alphaEff.f.b);
        LK(kMul, nC, wf.f.c, Lf.f.c, QTmp.f.c);
        LK(kMul, nB, wf.f.b, Lf.f.b, QTmp.f.b);
        LK(kLin2, nC, 1.0, heGas.f.c, -1.0, QTmp.f.c, he.f.c);
        LK(kLin2, nB, 1.0, heGas.f.b, -1.0, QTmp.f.b, he.f.b);
        refreshS(he);   // sets he.bc kinds; zeroGrad patches b=c; cyclic from neighbour
        // OF7 wetSteamSystem ctor: psi = gas.psi/(1-w) (no FD here; FD happens in steam.correct)
        LK(kRhoMix, nC, psiG.f.c, wf.f.c, psi.f.c);
        LK(kRhoMix, nB, psiG.f.b, wf.f.b, psi.f.b);
        // OF7 createFields: rho is READ_IF_PRESENT from the frozen time dir (file exists),
        // so keep the loaded rho rather than recomputing rhoG/(1-w).
        LK(kKenergy, nC, U.f.c, K.f.c);
        LK(kKenergyB, nB, U.f.b, K.f.b);
        dcopy(rhoOld.f.c, rho.f.c, nC); dcopy(rhoOld.f.b, rho.f.b, nB);
        dcopy(UOld.f.c, U.f.c, 3*(size_t)nC); dcopy(UOld.f.b, U.f.b, 3*(size_t)nB);
        dcopy(heOld.f.c, he.f.c, nC); dcopy(heOld.f.b, he.f.b, nB);
        dcopy(wOld.f.c, wf.f.c, nC); dcopy(wOld.f.b, wf.f.b, nB);
        dcopy(pOld.f.c, p.f.c, nC); dcopy(pOld.f.b, p.f.b, nB);
        dcopy(KOld.f.c, K.f.c, nC); dcopy(KOld.f.b, K.f.b, nB);
        dzero(dpdt.f.c, nC);
    }

    auto refreshU = [&](){
        refreshV(U);
        for (int pi : {pMot, pSuc}) {
            const Patch& pa = m.patches[pi]; int off = pa.startFace - nI;
            LK(kPiv, pa.nFaces, m.sf + 3*pa.startFace, m.magSf + pa.startFace,
               rho.f.b + off, phi.f + pa.startFace, U.f.b + 3*off);
        }
    };
    auto refreshP = [&](){
        refreshS(p);
        {
            const Patch& pa = m.patches[pMot]; int off = pa.startFace - nI;
            LK(kTotalP, pa.nFaces, rho.f.b + off, U.f.b + 3*off, phi.f + pa.startFace, p0Mot, p.f.b + off);
        }
    };

    // ======================= POC_PROBE (env-gated; not for timing runs) =====
    const char* probeDir = getenv("POC_PROBE");
    auto PD = [&](const std::string& nm, const double* d, size_t n){
        if (!probeDir || !d || n == 0) return;
        dumpRaw(std::string(probeDir) + "/" + nm + ".bin", d, n);
    };
    // 未折叠口径（对齐 golden fvMatrix::diag()/source()，边界对角/源项已扣除）：
    //   diag_raw = diag_folded - bndDiag ;  source_raw = source_folded - bndSrc
    // 未折叠写到 <pre>diag/<pre>source；折叠副本写到 <pre>diag_fold/<pre>source_fold。
    auto dumpUnf = [&](const std::string& pre, const LduMatrix& A){
        if (!probeDir) return;
        auto hd  = hget(A.diag, nC);  auto hs = hget(A.source, nC);
        auto hbd = hget(A.bndDiag, nC); auto hbs = hget(A.bndSrc, nC);
        auto hbc = hget(A.bndCoupled, nC);
        std::vector<double> hdu(nC), hsu(nC);
        for (int i = 0; i < nC; ++i) {
            hdu[i] = hd[i] - hbd[i] - hbc[i];
            hsu[i] = hs[i] - hbs[i];
        }
        auto dumpH = [&](const std::string& nm, const std::vector<double>& h){
            FILE* fp = fopen((std::string(probeDir) + "/" + nm + ".bin").c_str(), "wb");
            if (fp) { fwrite(h.data(), sizeof(double), h.size(), fp); fclose(fp); }
        };
        dumpH(pre + "diag", hdu);  dumpH(pre + "source", hsu);
        dumpH(pre + "diag_fold", hd); dumpH(pre + "source_fold", hs);
    };
    if (probeDir) {
        PD("init_p_c", p.f.c, nC); PD("init_p_b", p.f.b, nB);
        PD("init_T_c", T.f.c, nC); PD("init_T_b", T.f.b, nB);
        PD("init_U_c", U.f.c, N3); PD("init_U_b", U.f.b, 3*(size_t)nB);
        PD("init_rho_c", rho.f.c, nC); PD("init_rho_b", rho.f.b, nB);
        PD("init_psi_c", psi.f.c, nC); PD("init_psi_b", psi.f.b, nB);
        PD("init_he_c", he.f.c, nC); PD("init_he_b", he.f.b, nB);
        PD("init_w_c", wf.f.c, nC); PD("init_w_b", wf.f.b, nB);
        PD("init_k_c", kk.f.c, nC); PD("init_k_b", kk.f.b, nB);
        PD("init_om_c", om.f.c, nC); PD("init_om_b", om.f.b, nB);
        PD("init_y_c", dYCell, nC);
        PD("init_mu_c", mu.f.c, nC); PD("init_mu_b", mu.f.b, nB);
        PD("init_alpha_c", alpha.f.c, nC); PD("init_alpha_b", alpha.f.b, nB);
        PD("init_alphaEff_c", alphaEff.f.c, nC); PD("init_alphaEff_b", alphaEff.f.b, nB);
        PD("init_he_b", he.f.b, nB);
        PD("init_nut_c", nut.f.c, nC); PD("init_alphat_c", alphat.f.c, nC);
        PD("init_nut_b", nut.f.b, nB); PD("init_alphat_b", alphat.f.b, nB);
        PD("init_phi_f", phi.f, nF);
        PD("init_rhoG_c", rhoG.f.c, nC); PD("init_psiG_c", psiG.f.c, nC);
        PD("init_muG_c", muG.f.c, nC); PD("init_muL_c", muL.f.c, nC);
        PD("init_alphaL_c", alphaL.f.c, nC); PD("init_Cp_c", Cp.f.c, nC);
        PD("init_tsat_c", tsat.f.c, nC); PD("init_Lf_c", Lf.f.c, nC);
        PD("init_heGas_c", heGas.f.c, nC);
        PD("mesh_weight", m.weight, nI);
        PD("mesh_cellC", m.cellC, 3*(size_t)nC);
        PD("mesh_cf", m.cf, 3*(size_t)nF);
        PD("mesh_sf", m.sf, 3*(size_t)nF);
        printf("[probe] init fields dumped to %s\n", probeDir);
    }
    const int nTotalOuter = nSteps * nOuter;

    // Snapshot writer: OF7-style ascii fields for one completed time step.
    auto writeStepFields = [&](const std::string& dir) {
        writeOFScalar(dir, m, "p", p, "[1 -1 -2 0 0 0 0]");
        writeOFScalar(dir, m, "T", T, "[0 0 0 1 0 0 0]");
        writeOFScalar(dir, m, "rho", rho, "[1 -3 0 0 0 0 0]");
        writeOFScalar(dir, m, "w", wf, "[0 0 0 0 0 0 0]");
        writeOFScalar(dir, m, "k", kk, "[0 2 -2 0 0 0 0]");
        writeOFScalar(dir, m, "omega", om, "[0 0 -1 0 0 0 0]");
        writeOFScalar(dir, m, "nut", nut, "[0 2 -1 0 0 0 0]");
        writeOFScalar(dir, m, "alphat", alphat, "[1 -1 -1 0 0 0 0]");
        writeOFScalar(dir, m, "he", he, "[0 2 -2 0 0 0 0]");
        writeOFScalar(dir, m, "psi", psi, "[-1 2 -2 0 0 0 0]");
        writeOFScalar(dir, m, "mu", mu, "[1 -1 -1 0 0 0 0]");
        writeOFScalar(dir, m, "alpha", alpha, "[1 -1 -1 0 0 0 0]");
        writeOFVector(dir, m, "U", U, "[0 1 -1 0 0 0 0]");
        writeOFPhi(dir, m, phi);
    };

    std::chrono::steady_clock::time_point outerWall0;
    // ======================= time-step / outer corrector loop ===============
    LduVectorMatrix UEqn;
    outerWall0 = std::chrono::steady_clock::now();
    for (int ts = 0; ts < nSteps; ++ts) {
        printf("[poc] ===== time step %d/%d  (t=%s) =====\n", ts+1, nSteps, ofTimeName(tStart + (ts+1)*dt).c_str());
        for (int ko = 0; ko < nOuter; ++ko) {
            const bool first = (ko == 0), final = (ko == nOuter - 1);
            printf("[poc] ---- outer %d/%d ----\n", ko+1, nOuter);
        {
            ST t("00_outerTop");
            dcopy(pPrev.f.c, p.f.c, nC); dcopy(pPrev.f.b, p.f.b, nB);
            refreshU(); refreshP();
            if (probeDir && ko==0 && ts==0) { PD("o0_p_c_top", p.f.c, nC); PD("o0_p_b_top", p.f.b, nB); }
        }

        if (first) {
            ST t("02_rhoEqn_init");
            LduMatrix A; zeroLdu(m, A);
            LK(kDdtDiagS, nC, m.vol, (const double*)nullptr, 1.0/dt, A.diag);   // ddt(rho): diag += V/dt
            LK(kDdtSrcS, nC, m.vol, (const double*)nullptr, rhoOld.f.c, 1.0/dt, A.source);  // src += V*rhoOld/dt
            divPhi(m, phi.f, divN);
            LK(kSrcSubVDiv, nC, m.vol, divN, A.source);
            // NOTE: frozen RefDump rhoEqn.H has NO rhoEqn.relax() (verified); relax made outer0 match worse
            LK(kDiagSolve, nC, A.diag, A.source, rho.f.c);
            LK(kClamp, nC, 1e-3, 1e4, rho.f.c);
            if (probeDir) {
                PD("o0_rhoEqn_rho_c", rho.f.c, nC);
                PD("o0_rhoEqn_diag", A.diag, nC);
                PD("o0_rhoEqn_upper", A.upper, nI);
                PD("o0_rhoEqn_lower", A.lower, nI);
                PD("o0_rhoEqn_source", A.source, nC);
            }
            freeLdu(A);
        }

        zeroLduV(m, UEqn);
        {
            ST t("03_UEqn_asm");
            LK(kDdtDiagS, nC, m.vol, rho.f.c, 1.0/dt, UEqn.diag);           // fvm::ddt(rho,U): diag += V*rho/dt
            LK(kDdtSrcV, nC, m.vol, rhoOld.f.c, UOld.f.c, 1.0/dt, UEqn.source);
            if (probeDir && ko==0) PD("o0_Us_ddt", UEqn.source, N3);  // src += V*rhoOld*UOld/dt
            gradV(m, U.f, gradU, true);
            if (probeDir && ko==0 && ts==0) PD("o0_gradU_lim", gradU, 9*(size_t)nC);
            fvmDivLinearUpwindV(m, phi.f, U.f, gradU, UEqn);
            if (probeDir && ko==0) PD("o0_Us_div", UEqn.source, N3);
            LK(kMuEff, nC, mu.f.c, rho.f.c, nut.f.c, rhoNuEff.f.c);
            LK(kMuEff, nB, mu.f.b, rho.f.b, nut.f.b, rhoNuEff.f.b);
            interpolateS(m, rhoNuEff.f, rhoNuEffB.f);
            gradV(m, U.f, gradUPlain, false);
            if (probeDir && ko==0 && ts==0) PD("o0_gradU_plain", gradUPlain, 9*(size_t)nC);
            LK(kStressTensor, nC, gradUPlain, rhoNuEff.f.c, Tstress);
            dzero(divT3, N3);
            LKM(kDivTensorFaces, nF, m, Tstress, divT3);
            LK(kDivByV3, nC, m.vol, divT3);
            LK(kSrcAddVFV, nC, m.vol, divT3, -1.0, UEqn.source);
            if (probeDir && ko==0) PD("o0_Us_stress", UEqn.source, N3);
            LK(kDeint, nC, U.f.c, 0, Ux); LK(kDeint, nC, U.f.c, 1, Uy); LK(kDeint, nC, U.f.c, 2, Uz);
            LK(kDeintB, nB, U.f.b, 0, Sx.f.b); LK(kDeintB, nB, U.f.b, 1, Sy.f.b); LK(kDeintB, nB, U.f.b, 2, Sz.f.b);
            LK(kDeintB, nB, U.f.bn, 0, Sx.f.bn); LK(kDeintB, nB, U.f.bn, 1, Sy.f.bn); LK(kDeintB, nB, U.f.bn, 2, Sz.f.bn);
            dcopy(Sx.f.c, Ux, nC); dcopy(Sy.f.c, Uy, nC); dcopy(Sz.f.c, Uz, nC);
            Sx.md = U.md; Sy.md = U.md; Sz.md = U.md;
            SF* comps[3] = {&Sx, &Sy, &Sz};
            for (int c = 0; c < 3; ++c) {
                applyKinds(*comps[c]);
                LduMatrix Lc; zeroLdu(m, Lc);
                fvmLaplacianCorrected(m, rhoNuEffB.f, comps[c]->f, Lc);
                if (c == 0) {
                    LK(kLduSubDiag, nC, UEqn.diag, Lc.diag, -1.0);
                    LK(kLduSubFace, nI, UEqn.upper, UEqn.lower, Lc.upper, Lc.lower, -1.0);
                    LK(kLduSubBnd, nC, UEqn.bndDiag, UEqn.bndDiagAbs, Lc.bndDiag, Lc.bndDiagAbs, -1.0);
                    LK(kLduSubOff, nC, UEqn.bndOff, UEqn.bndCoupled, Lc.bndOff, Lc.bndCoupled, -1.0);
                }
                LK(kLduSubSrcStride, nC, UEqn.source, c, Lc.source, -1.0);
                freeLdu(Lc);
            }
            if (nZone) LK(kPorosity, nZone, dZone, m.vol, rho.f.c, U.f.c, UEqn.diag, UEqn.source);
            if (probeDir && ko==0) { PD("o0_UEqn_pre_diag", UEqn.diag, nC); PD("o0_UEqn_pre_source", UEqn.source, N3); PD("mesh_vol", m.vol, nC); }
            relaxMatrixV(UEqn, alphaU, U.f);
            if (probeDir) {
                std::string kk2 = "o" + std::to_string(ko) + "_UEqn_";
                PD(kk2 + "diag", UEqn.diag, nC);
                PD(kk2 + "upper", UEqn.upper, nI);
                PD(kk2 + "lower", UEqn.lower, nI);
                PD(kk2 + "source", UEqn.source, N3);
                PD(kk2 + "bndDiag", UEqn.bndDiag, nC);
            }
        }
        {
            ST t("04_UEqn_solve");
            if (probeDir && ko==0) PD("o0_p_b_atgrad", p.f.b, nB);
            gradS(m, p.f, gradP, false);
            if (probeDir && ko==0) PD("o0_gradP", gradP, N3);
            LK(kSrcAddVFV, nC, m.vol, gradP, -1.0, UEqn.source);
            if (probeDir && ko==0) PD("o0_UEqn_src_after", UEqn.source, N3);
            solveSmoothSymGSV(m, UEqn, U.f.c, U.f.b, final ? cUf : cU, info);
            refreshU();
            LK(kKenergy, nC, U.f.c, K.f.c);
            LK(kKenergyB, nB, U.f.b, K.f.b);
            printf("  UEqn: iters=%d res=%.3e->%.3e\n", info.iters, info.initRes, info.finalRes);
            if (probeDir) {
                std::string kk2 = "o" + std::to_string(ko) + "_";
                PD(kk2 + "UEqn_U_c", U.f.c, N3);
                PD(kk2 + "UEqn_U_b", U.f.b, 3*(size_t)nB);
            }
        }
        // ---------------- EEqn --------------------------------------------------
        {
            ST t("05_EEqn_asm");
            LduMatrix E; zeroLdu(m, E);
            LK(kDdtDiagS, nC, m.vol, rho.f.c, 1.0/dt, E.diag);
            LK(kDdtSrcS, nC, m.vol, rhoOld.f.c, heOld.f.c, 1.0/dt, E.source);
            if (probeDir && ko==0) PD("o0_Es_ddt", E.source, nC);
            gradS(m, he.f, gradHe, true);
            fvmDivLinearUpwind(m, phi.f, he.f, gradHe, E);
            if (probeDir && ko==0) PD("o0_Es_div", E.source, nC);
            LK(kDdtRK, nC, dt, rho.f.c, rhoOld.f.c, K.f.c, KOld.f.c, tmpN);
            interpolateS(m, K.f, KF.f);
            // OF fvc::div(phi,K): face flux = phi*interpolate(K); divPhi takes that flux array
            LK(kMulElem, nF, phi.f, KF.f, rhoF.f);
            if (probeDir && ko==0) { PD("o0_Es_K_c", K.f.c, nC); PD("o0_Es_KF", KF.f, nF); PD("o0_Es_phiF", phi.f, nF); }
            divPhi(m, rhoF.f, tmpN2);
            if (probeDir && ko==0) { PD("o0_Es_tmpN", tmpN, nC); PD("o0_Es_tmpN2", tmpN2, nC); }
            LK(kSrcSubVDiv, nC, m.vol, tmpN, E.source);
            if (probeDir && ko==0) PD("o0_Es_K1", E.source, nC);
            LK(kSrcSubVDiv, nC, m.vol, tmpN2, E.source);
            LK(kSrcAddVF, nC, m.vol, dpdt.f.c, E.source);
            if (probeDir && ko==0) PD("o0_Es_ddtdivK", E.source, nC);
            // NOTE: EEqn uses current alpha+alphat (updated by steamCorr/turb) -> refresh
            LK(kLin2, nC, 1.0, alpha.f.c, 1.0, alphat.f.c, alphaEff.f.c);
            LK(kLin2, nB, 1.0, alpha.f.b, 1.0, alphat.f.b, alphaEff.f.b);
            interpolateS(m, alphaEff.f, alphaEffF.f);
            {
                LduMatrix Lh; zeroLdu(m, Lh);
                fvmLaplacianCorrected(m, alphaEffF.f, he.f, Lh);
                LK(kLduSubDiag, nC, E.diag, Lh.diag, -1.0);
                LK(kLduSubFace, nI, E.upper, E.lower, Lh.upper, Lh.lower, -1.0);
                LK(kLduSubSrc, nC, E.source, Lh.source, -1.0);
                LK(kLduSubSrc, nC, E.bndSrc, Lh.bndSrc, -1.0);
                LK(kLduSubBnd, nC, E.bndDiag, E.bndDiagAbs, Lh.bndDiag, Lh.bndDiagAbs, -1.0);
                LK(kLduSubOff, nC, E.bndOff, E.bndCoupled, Lh.bndOff, Lh.bndCoupled, -1.0);
                freeLdu(Lh);
            }
            if (probeDir && ko==0) PD("o0_Es_lap", E.source, nC);
            // == -fvc::div(devRhoReff & U)  (re-evaluate stress with current U)
            gradV(m, U.f, gradUPlain, false);
            LK(kMuEff, nC, mu.f.c, rho.f.c, nut.f.c, rhoNuEff.f.c);
            LK(kStressTensor, nC, gradUPlain, rhoNuEff.f.c, Tstress);
            LK(kTensorDotU, nC, Tstress, U.f.c, Wvec);
            dzero(divN, nC);
            LKM(kDivVecFaces, nF, m, Wvec, divN);
            LK(kDivByV, nC, m.vol, divN);
            LK(kSrcSubVDiv, nC, m.vol, divN, E.source);
            if (probeDir) {
                std::string kk2 = "o" + std::to_string(ko) + "_EEqn_";
                PD(kk2 + "pre_diag", E.diag, nC);
                PD(kk2 + "pre_source", E.source, nC);
            }
            relaxMatrix(E, alphaH, he.f);
            if (probeDir) {
                std::string kk2 = "o" + std::to_string(ko) + "_EEqn_";
                dumpUnf(kk2, E);
                PD(kk2 + "upper", E.upper, nI);
                PD(kk2 + "lower", E.lower, nI);
            }
            {
                ST t2("06_EEqn_solve");
                solveSmoothSymGS(m, E, he.f.c, he.f.b, nC, nB, final ? cHf : cH, info);
                refreshS(he);
                freeLdu(E);
                printf("  EEqn: iters=%d res=%.3e->%.3e\n", info.iters, info.initRes, info.finalRes);
                if (probeDir) {
                    std::string kk2 = "o" + std::to_string(ko) + "_";
                    PD(kk2 + "EEqn_he_c", he.f.c, nC);
                    PD(kk2 + "EEqn_he_b", he.f.b, nB);
                }
            }
        }
        {
            ST t("07_steamCorrect1");
            steamCorrect();
            if (probeDir) {
                std::string kk2 = "o" + std::to_string(ko) + "_sc1_";
                PD(kk2 + "T_c", T.f.c, nC); PD(kk2 + "T_b", T.f.b, nB);
                PD(kk2 + "w_c", wf.f.c, nC); PD(kk2 + "rho_c", rho.f.c, nC);
                PD(kk2 + "psi_c", psi.f.c, nC); PD(kk2 + "mu_c", mu.f.c, nC);
                PD(kk2 + "alpha_c", alpha.f.c, nC); PD(kk2 + "he_c", he.f.c, nC);
                PD(kk2 + "heGas_c", heGas.f.c, nC); PD(kk2 + "psiG_c", psiG.f.c, nC);
                PD(kk2 + "rhoG_c", rhoG.f.c, nC); PD(kk2 + "tsat_c", tsat.f.c, nC);
                PD(kk2 + "Lf_c", Lf.f.c, nC); PD(kk2 + "Cp_c", Cp.f.c, nC);
                PD(kk2 + "muL_c", muL.f.c, nC); PD(kk2 + "alphaL_c", alphaL.f.c, nC);
                PD(kk2 + "alphaEff_c", alphaEff.f.c, nC);
            }
        }

        // ---------------- condensationWilson::correct() -------------------------
        {
            ST t("08_wEqn");
            LduMatrix Wm; zeroLdu(m, Wm);
            LK(kDdtDiagS, nC, m.vol, rho.f.c, 1.0/dt, Wm.diag);
            LK(kDdtSrcS, nC, m.vol, rhoOld.f.c, wOld.f.c, 1.0/dt, Wm.source);
            gradS(m, wf.f, gradW, true);
            fvmDivLinearUpwind(m, phi.f, wf.f, gradW, Wm);
            solveSmoothSymGS(m, Wm, wf.f.c, wf.f.b, nC, nB, final ? cWf : cW, info);
            freeLdu(Wm);
            refreshS(wf);
            if (probeDir) {
                std::string kk3 = "o" + std::to_string(ko) + "_prewil_";
                PD(kk3 + "w_c", wf.f.c, nC);
                PD(kk3 + "T_c", T.f.c, nC);
                PD(kk3 + "tsat_c", tsat.f.c, nC);
                PD(kk3 + "Cp_c", Cp.f.c, nC);
                PD(kk3 + "Lf_c", Lf.f.c, nC);
            }
            wilsonUpdatePts(nC, p.f.c, T.f.c, tsat.f.c, Cp.f.c, Lf.f.c, wf.f.c, wCrit);
            refreshS(wf);
            printf("  wEqn: iters=%d res=%.3e->%.3e\n", info.iters, info.initRes, info.finalRes);
            ST t2("09_steamCorrect2");
            steamCorrect();
            if (probeDir) {
                std::string kk2 = "o" + std::to_string(ko) + "_wEqn_";
                PD(kk2 + "w_c", wf.f.c, nC); PD(kk2 + "T_c", T.f.c, nC);
                PD(kk2 + "rho_c", rho.f.c, nC); PD(kk2 + "psi_c", psi.f.c, nC);
                PD(kk2 + "mu_c", mu.f.c, nC); PD(kk2 + "alpha_c", alpha.f.c, nC);
            }
        }

        // ---------------- pEqn (PISO correctors) --------------------------------
        for (int pc = 0; pc < nCorr; ++pc) {
            const bool pFinal = (pc == nCorr - 1);
            {
                ST t("10_pEqn_prep");
                rhoUpdate();
                LK(kRauFromDiag, nC, UEqn.diag, m.vol, rAU);
                LK(kMul, nC, rho.f.c, rAU, rhoRAU.f.c);
                LK(kBndRhoRAU, nB, m.owner + nI, rho.f.b, rAU, rhoRAU.f.b);
                interpolateS(m, rhoRAU.f, rhoRAUF.f);
                // HbyA = rAU*UEqn.H() = U + rAU*grad(p)  (momentum solved with old p)
                gradS(m, p.f, gradP, false);
                LK(kHbyAFromUGradP, nC, U.f.c, rAU, gradP, HbyA.f.c);
                LK(kBndFromCellV, nB, m.owner + nI, HbyA.f.c, HbyA.f.b);
                // OF7 constrainHbyA: HbyA.b = U.b on non-assignable U patches (fixedValue/noSlip walls).
                // (assignable patches: pressureInletVelocity, pressureInletOutletVelocity, symmetry,
                //  cyclic keep the extrapolatedCalculated HbyA.b from the cell value above)
                for (int pi = 0; pi < nP; ++pi) {
                    if (m.patches[pi].type == "wall" || pi == pAx || pi == pCm || pi == pCp) {
                        const Patch& pa = m.patches[pi]; int off = pa.startFace - nI;
                        dcopy(HbyA.f.b + 3*off, U.f.b + 3*off, 3*(size_t)pa.nFaces);
                    }
                }
                // phiHbyA = interpolate(rho) * flux(HbyA)
                interpolateS(m, rho.f, rhoF.f);
                interpolateV(m, HbyA.f, HbyAF);
                LK(kFluxDot, nF, HbyAF, m.sf, phiHbyA.f);
                LK(kMulElem, nF, phiHbyA.f, rhoF.f, phiHbyA.f);
                if (probeDir) {
                    int idx0 = ko * nCorr + pc + 1;
                    std::string pr = "pg_c" + std::to_string(idx0) + "_raw_";
                    PD(pr + "phiHbyA_f", phiHbyA.f, nF);
                    PD(pr + "HbyA_b", HbyA.f.b, 3*(size_t)nB);
                }
                // transonic: phid & phiHbyA correction
                interpolateS(m, psi.f, psiF.f);
                LK(kTripleDiv, nF, psiF.f, rhoF.f, phiHbyA.f, phidS.f);
                LK(kMul, nC, psi.f.c, p.f.c, psipFld.f.c);
                LK(kMul, nB, psi.f.b, p.f.b, psipFld.f.b);
                interpolateS(m, psipFld.f, psipF.f);
                LK(kSubTriple, nF, psipF.f, rhoF.f, phiHbyA.f);
                if (probeDir) {
                    int idx = ko * nCorr + pc + 1;
                    char pre[64]; snprintf(pre, sizeof(pre), "pg_c%d_", idx);
                    std::string p2(pre);
                    PD(p2 + "rAU_c", rAU, nC);
                    PD(p2 + "phiHbyA_f", phiHbyA.f, nF);
                    PD(p2 + "rhoRAU_f", rhoRAUF.f, nF);
                    PD(p2 + "rhoF_f", rhoF.f, nF);
                    PD(p2 + "HbyA_c", HbyA.f.c, N3);
                    PD(p2 + "psi_c", psi.f.c, nC);
                    PD(p2 + "rho_c", rho.f.c, nC);
                }
            }
            {
                ST t("11_pEqn_solve");
                LduMatrix Ap; zeroLdu(m, Ap);
                LK(kDdtR, nC, dt, rho.f.c, rhoOld.f.c, tmpN);
                LK(kSrcSubVDiv, nC, m.vol, tmpN, Ap.source);
                divPhi(m, phiHbyA.f, tmpN);
                LK(kSrcSubVDiv, nC, m.vol, tmpN, Ap.source);
                // transonic: + psi*correction(fvm::ddt(p)) -> diag += V*psi/dt ; src += V*psi*p/dt
                // (OF7 pEqn.H: pDDtEqn = fvc::ddt(rho) + psi*correction(fvm::ddt(p)) + div(phiHbyA) + fvm::div(phid,p))
                LK(kDdtDiagS, nC, m.vol, psi.f.c, 1.0/dt, Ap.diag);
                LK(kDdtSrcS, nC, m.vol, psi.f.c, p.f.c, 1.0/dt, Ap.source);
                fvmDivLinear(m, phidS.f, p.f, Ap);
                LduMatrix Lp; zeroLdu(m, Lp);
                fvmLaplacianCorrected(m, rhoRAUF.f, p.f, Lp);
                LK(kLduSubDiag, nC, Ap.diag, Lp.diag, -1.0);
                LK(kLduSubFace, nI, Ap.upper, Ap.lower, Lp.upper, Lp.lower, -1.0);
                LK(kLduSubSrc, nC, Ap.source, Lp.source, -1.0);
                LK(kLduSubSrc, nC, Ap.bndSrc, Lp.bndSrc, -1.0);
                LK(kLduSubBnd, nC, Ap.bndDiag, Ap.bndDiagAbs, Lp.bndDiag, Lp.bndDiagAbs, -1.0);
                LK(kLduSubOff, nC, Ap.bndOff, Ap.bndCoupled, Lp.bndOff, Lp.bndCoupled, -1.0);
                freeLdu(Lp);
                // OF7 fvMatrix::relax() is a NO-OP for p: fvSolution lists p under
                // relaxationFactors.fields (not equations), so pEqn.relax() does not
                // matrix-relax.  Field relaxation is applied later by p.relax() after
                // phi = phiHbyA + pEqn.flux() (see kRelaxField below).
                if (probeDir) {
                    int idx = ko * nCorr + pc + 1;
                    char pre[64]; snprintf(pre, sizeof(pre), "pg_c%d_", idx);
                    std::string p2(pre);
                    dumpUnf(p2, Ap);
                    PD(p2 + "upper", Ap.upper, nI);
                    PD(p2 + "lower", Ap.lower, nI);
                }
                solvePBiCGStabDILU(m, Ap, p.f.c, p.f.b, nC, nB, pFinal ? cPf : cP, info);
                if (probeDir) {
                    int idx = ko * nCorr + pc + 1;
                    char pre[64]; snprintf(pre, sizeof(pre), "pg_c%d_", idx);
                    PD(std::string(pre) + "p_sol_c", p.f.c, nC);
                }
                refreshP();
                gradS(m, p.f, gradP, false);
                fvmLaplacianFlux(m, rhoRAUF.f, p.f, gradP, fluxLap.f);
                fvmDivLinearFlux(m, phidS.f, p.f, fluxDiv.f);
                // OF: phi = phiHbyA_afterTransonic + pEqn.flux(), where pEqn contains
                // fvm::div(phid,p) - fvm::laplacian(rhorAUf,p).  Restore div(phid,p) flux too.
                kPhiComb<<<(nF+255)/256,256>>>(nF, phiHbyA.f, 1.0, fluxLap.f, -1.0, fluxDiv.f, 1.0, phi.f);
                freeLdu(Ap);
            }
            {
                ST t("12_pEqn_post");
                LK(kRelaxField, nC, alphaP, pPrev.f.c, p.f.c);
                LK(kRelaxField, nB, alphaP, pPrev.f.b, p.f.b);
                gradS(m, p.f, gradP, false);
                LK(kUFromHbyA, nC, HbyA.f.c, rAU, gradP, U.f.c);
                refreshU();
                LK(kKenergy, nC, U.f.c, K.f.c);
                LK(kKenergyB, nB, U.f.b, K.f.b);
                LK(kClamp, nC, pMin, pMax, p.f.c);
                refreshP();
                LK(kDdtR, nC, dt, p.f.c, pOld.f.c, dpdt.f.c);
                LduMatrix Ar; zeroLdu(m, Ar);
                LK(kDdtDiagS, nC, m.vol, (const double*)nullptr, 1.0/dt, Ar.diag);
                LK(kDdtSrcS, nC, m.vol, (const double*)nullptr, rhoOld.f.c, 1.0/dt, Ar.source);
                divPhi(m, phi.f, divN);
                LK(kSrcSubVDiv, nC, m.vol, divN, Ar.source);
                LK(kDiagSolve, nC, Ar.diag, Ar.source, rho.f.c);
                LK(kClamp, nC, 1e-3, 1e4, rho.f.c);
                freeLdu(Ar);
                if (probeDir) {
                    int idx = ko * nCorr + pc + 1;
                    char pre[64]; snprintf(pre, sizeof(pre), "pg_c%d_", idx);
                    std::string p2(pre);
                    PD(p2 + "p_c", p.f.c, nC);
                    PD(p2 + "p_b", p.f.b, nB);
                    PD(p2 + "U_c", U.f.c, N3);
                    PD(p2 + "U_b", U.f.b, 3*(size_t)nB);
                    PD(p2 + "rho_end_c", rho.f.c, nC);
                    PD(p2 + "phi_f", phi.f, nF);
                }
            }
            printf("  pEqn[%d%s]: iters=%d res=%.3e->%.3e\n", pc, pFinal ? "F" : "", info.iters, info.initRes, info.finalRes);
        }

        if (final)
        {
            // OF7 pimpleControl::turbCorr(): turbOnFinalIterOnly defaults true
            // (case fvSolution does not override it), so turbulence->correct()
            // runs only on the final PIMPLE outer corrector.
            ST t("13_turbCorrect");
            TurbInputs ti;
            ti.rho = &rho.f; ti.rhoOld = &rhoOld.f; ti.mu = &mu.f; ti.alpha = &alpha.f; ti.U = &U.f; ti.phi = &phi;
            ti.dt = dt; ti.yCell = dYCell; ti.ctrlOmega = final ? cTurbF : cTurb; ti.ctrlK = final ? cTurbF : cTurb;
            TurbIO to; to.k = &kk.f; to.omega = &om.f; to.nut = &nut.f; to.alphat = &alphat.f;
            turbCorrect(tctx, ti, to);
            refreshS(kk); refreshS(om); refreshS(nut); refreshS(alphat);
            if (probeDir) {
                std::vector<double> hk(nC), ho(nC);
                devD2H(hk.data(), kk.f.c, nC*sizeof(double));
                devD2H(ho.data(), om.f.c, nC*sizeof(double));
                double kmin=1e300,kmax=-1e300,omin=1e300,omax=-1e300; int ki=0,oi=0;
                for (int i=0;i<nC;++i){ if(hk[i]<kmin){kmin=hk[i];ki=i;} if(hk[i]>kmax){kmax=hk[i];ki=i;} if(ho[i]<omin){omin=ho[i];oi=i;} if(ho[i]>omax){omax=ho[i];oi=i;} }
                fprintf(stderr, "[turbRange] ko=%d k=[%.3e,%.3e] om=[%.3e,%.3e]\n", ko, kmin, kmax, omin, omax);
            }
            if (probeDir) {
                std::string kk2 = "o" + std::to_string(ko) + "_turb_";
                PD(kk2 + "k_c", kk.f.c, nC); PD(kk2 + "om_c", om.f.c, nC);
                PD(kk2 + "nut_c", nut.f.c, nC); PD(kk2 + "alphat_c", alphat.f.c, nC);
                PD(kk2 + "k_b", kk.f.b, nB); PD(kk2 + "om_b", om.f.b, nB);
            }
            // 逐 outer 末态轻量快照（env-gated，定位 p/rho@1519/4920 连续性漂移、
            // T/w@1696 拆分）：po{ko}_p/phi/psi/rho/he/T/w，另附 rhoG/psiG/tsat/Cp/Lf
            // 供离线分解 rho=rhoG/(1-w) 与 Wilson weq=w+(1-w)Cp(Tsat-T)/L。
            if (probeDir) {
                std::string pk = "po" + std::to_string(ko) + "_";
                PD(pk + "p_c", p.f.c, nC);   PD(pk + "p_b", p.f.b, nB);
                PD(pk + "phi_f", phi.f, nF);
                PD(pk + "psi_c", psi.f.c, nC);   PD(pk + "psiG_c", psiG.f.c, nC);
                PD(pk + "rho_c", rho.f.c, nC);   PD(pk + "rhoG_c", rhoG.f.c, nC);
                PD(pk + "he_c", he.f.c, nC);
                PD(pk + "T_c", T.f.c, nC);
                PD(pk + "w_c", wf.f.c, nC);
                PD(pk + "tsat_c", tsat.f.c, nC);
                PD(pk + "Cp_c", Cp.f.c, nC);
                PD(pk + "Lf_c", Lf.f.c, nC);
            }
            if (final) {
                const TurbTiming& tt = turbTiming(tctx);
                fprintf(stderr, "[turbTiming] gradU=%.2f wallOmega=%.2f blend=%.2f omAsm=%.2f omSolve=%.2f kAsm=%.2f kSolve=%.2f nut=%.2f alphat=%.2f\n",
                        tt.gradU, tt.wallOmega, tt.blend, tt.omegaAssemble, tt.omegaSolve, tt.kAssemble, tt.kSolve, tt.nut, tt.alphat);
            }
        }  // end 13_turbCorrect block
    }  // end outer corrector (ko)

        // End of time step: run AFTER all nOuter correctors of this step finish.
        // PISO keeps the time-n Old snapshot fixed across the outers of one step;
        // refreshing Old inside the ko loop would turn the ddt term into an
        // incremental update and break the corrector semantics. Snapshot once,
        // then write this step's OF7 snapshot to <outDir>/<tStart+(ts+1)*dt>.
        {
            ST t("98_stepSnapshot");
            dcopy(rhoOld.f.c, rho.f.c, nC); dcopy(rhoOld.f.b, rho.f.b, nB);
            dcopy(UOld.f.c, U.f.c, 3*(size_t)nC); dcopy(UOld.f.b, U.f.b, 3*(size_t)nB);
            dcopy(heOld.f.c, he.f.c, nC); dcopy(heOld.f.b, he.f.b, nB);
            dcopy(wOld.f.c, wf.f.c, nC); dcopy(wOld.f.b, wf.f.b, nB);
            dcopy(pOld.f.c, p.f.c, nC); dcopy(pOld.f.b, p.f.b, nB);
            dcopy(KOld.f.c, K.f.c, nC); dcopy(KOld.f.b, K.f.b, nB);
        }
        {
            ST t("97_writeStep");
            writeStepFields(outDir + "/" + ofTimeName(tStart + (ts+1)*dt));
        }
    }  // end time-step loop (ts)
    {
        double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - outerWall0).count();
        printf("[ledger] OUTER_LOOP_WALL total=%.3f ms  per-outer=%.3f ms (nTotalOuter=%d)\n", wms, wms / nTotalOuter, nTotalOuter);
    }

    // ---------------- dump final state + timing --------------------------------
    {
        ST t("99_dump");
        auto D = [&](const std::string& nm, const double* d, size_t n){ dumpRaw(outDir + "/" + nm + ".bin", d, n); };
        D("p_c", p.f.c, nC); D("T_c", T.f.c, nC); D("rho_c", rho.f.c, nC); D("w_c", wf.f.c, nC);
        D("U_c", U.f.c, N3); D("k_c", kk.f.c, nC); D("om_c", om.f.c, nC);
        D("he_c", he.f.c, nC); D("psi_c", psi.f.c, nC); D("mu_c", mu.f.c, nC); D("alpha_c", alpha.f.c, nC);
        D("phi_f", phi.f, nF);
        D("p_b", p.f.b, nB); D("T_b", T.f.b, nB);
    }

    evPoolFinalize();
    double tot = 0, totLoad = 0;
    printf("\n===== per-stage timing (ms)  wall=host steady-clock  gpu=GPU-timeline  wait=host blocked in sync =====\n");
    std::ofstream tf(outDir + "/timing.txt");
    for (auto& kv : g_tm) {
        double wall = kv.second.first;
        double gpu  = g_tmGpu[kv.first];
        double wait = g_tmWait[kv.first];
        int    n    = kv.second.second;
        printf("%-20s wall=%9.3f gpu=%9.3f wait=%8.3f n=%3d per-outer=%8.3f\n",
               kv.first.c_str(), wall, gpu, wait, n, wall / nTotalOuter);
        tf << kv.first << " " << wall << " " << gpu << " " << wait << " " << n << "\n";
        tot += wall;
    }
    printf("TOTAL(all incl load) = %.3f ms ; per-outer = %.3f ms\n", tot, tot / nTotalOuter);
    tf << "TOTAL " << tot << " " << nTotalOuter << "\n";
    evPoolFree();
    return 0;
}
