// turb.cu -- S6 湍流模块实现：OF7 compressible kOmegaSST（kOmegaSSTBase 口径）
//
// 口径核对（服务器 ~/OpenFOAM/OpenFOAM-7）：
//   turbulenceModels/Base/kOmegaSST/kOmegaSSTBase.{H,C}
//   turbulenceModels/RAS/kOmegaSST/kOmegaSST.{H,C}
//   turbulenceModels/linearViscousStress/linearViscousStress.C
//   compressible/EddyDiffusivity/EddyDiffusivity.{H,C}
//   wallFunctions: omegaWallFunction / kqRWallFunction(zeroGradient) /
//                  nutkWallFunction / compressible alphatWallFunction
//
// 依赖状态（2026-12-23，服务器 ~/ws/wsGpu）：S2/S3/S4/S5 尚未落地，本文件携带
// 自测所需的最小 FV 算子与 symGS 求解器（static 文件内可见）。S3/S4 落地后，
// 标注 [SWAP-S3] / [SWAP-S4] 的位置应切换到 wsfv.h 契约接口；物理公式与系数
// 口径以本文件为准。本文件不修改 wsfv.h / wsthermo.h / gpu_util.cu / build.sh。
#include "wsturb.h"
#include <chrono>
#include <cstdlib>
#include "ldu_internal.h"
#include <cuda_runtime.h>
#include <cmath>
#include <vector>
#include <string>

namespace ws {

// ===========================================================================
// 内部类型
// ===========================================================================
namespace turb_detail {

struct Mat {
    int nC = 0, nI = 0;
    double *diag = nullptr, *upper = nullptr, *lower = nullptr, *source = nullptr;
};

}  // namespace turb_detail

struct TurbContext {
    const Mesh* m = nullptr;
    int nC = 0, nI = 0, nF = 0, nB = 0, nPatches = 0;

    int*    bndPatch = nullptr;
    int*    bndFaceCell = nullptr;
    double* bndDeltaCoeff = nullptr;
    double* bndCorr = nullptr;   // 3*nB
    int*    wallPatch = nullptr;

    double *yCell = nullptr;
    double *yWallB = nullptr;  // 逐 wall face 的 nearWallDist ypatch（面级，仅壁面函数用）
    double *S2 = nullptr, *GbyNu = nullptr, *G = nullptr;
    double *CDkOmega = nullptr, *F1 = nullptr, *F23 = nullptr;
    double *nu = nullptr, *nuEff = nullptr, *divU = nullptr;
    double *gradK = nullptr, *gradOmega = nullptr, *gradU = nullptr;
    double *gradKlim = nullptr, *gradOlim = nullptr;  // cellLimited grad (linearUpwind only)
    double *gamma = nullptr, *beta = nullptr, *alphaK = nullptr, *alphaOmega = nullptr;
    double *faceGamma = nullptr;
    double *stressF = nullptr;   // 9*nF 面应力缓冲
    double *G0 = nullptr;
    double *omegaWall0 = nullptr;
    int *wallCnt = nullptr;
    // 壁面函数逐面诊断缓冲（env-gated dump 用）
    double *wallDbgOmW = nullptr, *wallDbgNutW = nullptr;
    double *susp = nullptr, *tmpC1 = nullptr, *tmpC2 = nullptr;

    // cellLimited Gauss linear 1 梯度限制器 scratch（k / omega 各一套）
    double *gmaxK = nullptr, *gminK = nullptr, *limK = nullptr;
    double *gmaxO = nullptr, *gminO = nullptr, *limO = nullptr;
    // 边界对角/源项账本（未折叠 dump 口径；记录实际加到折叠 diag/source 的边界贡献）
    double *bndDiagOm = nullptr, *bndSrcOm = nullptr;
    double *bndDiagKm = nullptr, *bndSrcKm = nullptr;

    turb_detail::Mat om, km;
    LduAddr addr;
    TurbCoeffs coeff;
    TurbTiming timing;
};

namespace {

// ---------------------------------------------------------------------------
// 设备小工具
// ---------------------------------------------------------------------------
__device__ inline double dmax(double a, double b) { return a > b ? a : b; }
__device__ inline double dmin(double a, double b) { return a < b ? a : b; }

__device__ inline double bndFaceValue(
    int kind, double v0, double own, double bnd, double phiF)
{
    switch (kind)
    {
        case BC_FIXED_VALUE:        return v0;
        case BC_INLET_OUTLET:       return (phiF < 0.0) ? v0 : own;
        case BC_NOSLIP:             return 0.0;
        // boundary values for U inlet (pressureInletVelocity), symmetry reflection and
        // cyclic neighbour are already stored in U.b / k.b -> use them for Gauss grad.
        case BC_PRESSURE_INLET_VELOCITY:
        case BC_PRESSURE_INLET_OUTLET_VELOCITY:
        case BC_SYMMETRY:           return bnd;
        case BC_ZERO_GRADIENT:
        case BC_CALCULATED:
        case BC_KQR_WALL_FUNCTION:
        case BC_OMEGA_WALL_FUNCTION:
        case BC_NUTK_WALL_FUNCTION:
        case BC_ALPHAT_WALL_FUNCTION:
        case BC_CYCLIC:
        default:                    return own;
    }
}

// ===========================================================================
// 梯度（Gauss linear）  [SWAP-S3: gradS / gradV]
// ===========================================================================
__global__ void kGradSAccum(
    const int nI, const int nF,
    const int* owner, const int* neighbour,
    const double* sf, const double* weight,
    const double* fC, const double* fB,
    const int* bndPatch, const int* bndFaceCell, const int* bndKind,
    const double* bndV0, const double* phiF, double* grad)
{
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= nF) return;
    double ff;
    int O, N = -1;
    if (f < nI)
    {
        O = owner[f]; N = neighbour[f];
        double w = weight[f];
        ff = w*fC[O] + (1.0-w)*fC[N];
    }
    else
    {
        int bi = f - nI;
        O = bndFaceCell[bi];
        // Gauss linear: use the field's boundary face value directly (refreshS/refreshV keep
        // fixed / zeroGradient / symmetry / cyclic b up to date, incl. cyclic neighbour values).
        ff = fB ? fB[bi] : fC[O];
    }
    double sx = sf[3*f+0], sy = sf[3*f+1], sz = sf[3*f+2];
    atomicAdd(&grad[3*O+0], sx*ff); atomicAdd(&grad[3*O+1], sy*ff); atomicAdd(&grad[3*O+2], sz*ff);
    if (N >= 0)
    {
        atomicAdd(&grad[3*N+0], -sx*ff); atomicAdd(&grad[3*N+1], -sy*ff); atomicAdd(&grad[3*N+2], -sz*ff);
    }
}

__global__ void kGradVAccum(
    const int nI, const int nF,
    const int* owner, const int* neighbour,
    const double* sf, const double* weight,
    const double* UC, const double* UB,
    const int* bndPatch, const int* bndFaceCell, const int* bndKind,
    const double* bndV0, double* gradU)
{
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= nF) return;
    double uf[3] = {0,0,0};
    int O, N = -1;
    if (f < nI)
    {
        O = owner[f]; N = neighbour[f];
        double w = weight[f];
        for (int r = 0; r < 3; ++r)
            uf[r] = w*UC[3*O+r] + (1.0-w)*UC[3*N+r];
    }
    else
    {
        int bi = f - nI;
        O = bndFaceCell[bi];
        for (int r = 0; r < 3; ++r)
        {
            double own = UC[3*O+r];
            // Gauss linear: boundary face value from U.b (PIV / symmetry / cyclic / wall all refreshed)
            uf[r] = UB ? UB[3*bi+r] : own;
        }
    }
    double sx = sf[3*f+0], sy = sf[3*f+1], sz = sf[3*f+2];
    for (int r = 0; r < 3; ++r)
    {
        atomicAdd(&gradU[9*O+3*r+0], sx*uf[r]);
        atomicAdd(&gradU[9*O+3*r+1], sy*uf[r]);
        atomicAdd(&gradU[9*O+3*r+2], sz*uf[r]);
        if (N >= 0)
        {
            atomicAdd(&gradU[9*N+3*r+0], -sx*uf[r]);
            atomicAdd(&gradU[9*N+3*r+1], -sy*uf[r]);
            atomicAdd(&gradU[9*N+3*r+2], -sz*uf[r]);
        }
    }
}

__global__ void kScaleGradUVol(const int nC, const double* vol, double* gradU)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    double v = vol[i];
    for (int k = 0; k < 9; ++k) gradU[9*i+k] /= v;
}

__global__ void kScaleGradSVol(const int nC, const double* vol, double* gradS)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    double v = vol[i];
    gradS[3*i+0] /= v; gradS[3*i+1] /= v; gradS[3*i+2] /= v;
}

__global__ void kScaleVol1(const int nC, const double* vol, double* f)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    f[i] /= vol[i];
}

// ---------------------------------------------------------------------------
// cellLimited Gauss linear 1 梯度限制器（OF7 cellLimitedGrad + minmod 限制器）
// 流程：先 Gauss linear 无限制梯度 -> 单元/邻居（含边界面 f.b）取 max/min ->
// 逐面外推 ext=(Cf-Cc)·grad_c，minmod 限制 -> 梯度乘限制器。
// ---------------------------------------------------------------------------
__device__ inline double atomicMaxD(double* addr, double val)
{
    unsigned long long old = __double_as_longlong(*addr);
    while (val > __longlong_as_double(old))
    {
        unsigned long long nxt = __double_as_longlong(val);
        unsigned long long prv = atomicCAS(reinterpret_cast<unsigned long long*>(addr), old, nxt);
        if (prv == old) break;
        old = prv;
    }
    return __longlong_as_double(old);
}

__device__ inline double atomicMinD(double* addr, double val)
{
    unsigned long long old = __double_as_longlong(*addr);
    while (val < __longlong_as_double(old))
    {
        unsigned long long nxt = __double_as_longlong(val);
        unsigned long long prv = atomicCAS(reinterpret_cast<unsigned long long*>(addr), old, nxt);
        if (prv == old) break;
        old = prv;
    }
    return __longlong_as_double(old);
}

__device__ inline void limFaceCmpt(double& lim, double maxDelta, double minDelta, double ext)
{
    if (ext > 1e-12)
    {
        const double r = maxDelta / ext;
        lim = dmin(lim, dmin(r, 1.0));
    }
    else if (ext < -1e-12)
    {
        const double r = minDelta / ext;
        lim = dmin(lim, dmin(r, 1.0));
    }
}

__global__ void kLimInit(const int nC, const double* fC, double* gmax, double* gmin, double* lim)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    gmax[i] = fC[i]; gmin[i] = fC[i]; lim[i] = 1.0;
}

__global__ void kLimMaxMinI(const int nI, const int* owner, const int* neighbour,
                            const double* fC, double* gmax, double* gmin)
{
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= nI) return;
    int O = owner[f], N = neighbour[f];
    atomicMaxD(gmax + O, fC[N]); atomicMinD(gmin + O, fC[N]);
    atomicMaxD(gmax + N, fC[O]); atomicMinD(gmin + N, fC[O]);
}

__global__ void kLimMaxMinB(const int nB, const int* bndFaceCell,
                            const double* fB, double* gmax, double* gmin)
{
    int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= nB) return;
    int c = bndFaceCell[bi];
    atomicMaxD(gmax + c, fB[bi]); atomicMinD(gmin + c, fB[bi]);
}

__global__ void kLimFaceI(const int nI, const int* owner, const int* neighbour,
                         const double* cf, const double* cellC,
                         const double* fC, const double* gmax, const double* gmin,
                         const double* g, double* lim)
{
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= nI) return;
    int O = owner[f], N = neighbour[f];
    double d[3];
    for (int k = 0; k < 3; ++k) d[k] = cf[3*f+k] - cellC[3*O+k];
    double ext = d[0]*g[3*O+0] + d[1]*g[3*O+1] + d[2]*g[3*O+2];
    limFaceCmpt(lim[O], gmax[O]-fC[O], gmin[O]-fC[O], ext);
    for (int k = 0; k < 3; ++k) d[k] = cf[3*f+k] - cellC[3*N+k];
    ext = d[0]*g[3*N+0] + d[1]*g[3*N+1] + d[2]*g[3*N+2];
    limFaceCmpt(lim[N], gmax[N]-fC[N], gmin[N]-fC[N], ext);
}

__global__ void kLimFaceB(const int nB, const int nI, const int* bndFaceCell,
                         const double* cf, const double* cellC,
                         const double* fC, const double* gmax, const double* gmin,
                         const double* g, double* lim)
{
    int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= nB) return;
    int c = bndFaceCell[bi];
    int f = nI + bi;
    double d[3];
    for (int k = 0; k < 3; ++k) d[k] = cf[3*f+k] - cellC[3*c+k];
    double ext = d[0]*g[3*c+0] + d[1]*g[3*c+1] + d[2]*g[3*c+2];
    limFaceCmpt(lim[c], gmax[c]-fC[c], gmin[c]-fC[c], ext);
}

__global__ void kLimScale(const int nC, const double* lim, double* g)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    for (int k = 0; k < 3; ++k) g[3*i+k] *= lim[i];
}

// ===========================================================================
// 矩阵基础  [SWAP-S3]
// ===========================================================================
__global__ void kZeroMat(const int nC, const int nI,
                         double* diag, double* upper, double* lower, double* source)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nC) { diag[i] = 0; source[i] = 0; }
    if (i < nI) { upper[i] = 0; lower[i] = 0; }
}

__global__ void kDdt(const int nC, const double* vol, const double* rho,
                     const double* rhoOld, double dt,
                     const double* fOld, double* diag, double* source)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    double vdt = vol[i]/dt;
    diag[i]   += vdt*rho[i];
    source[i] += vdt*rhoOld[i]*fOld[i];
}

__global__ void kDivUAccum(const int nI, const int nF,
                           const int* owner, const int* neighbour, const double* phiF,
                           const int* bndFaceCell, double* divU)
{
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= nF) return;
    if (f < nI)
    {
        atomicAdd(&divU[owner[f]], phiF[f]);
        atomicAdd(&divU[neighbour[f]], -phiF[f]);
    }
    else
    {
        int bi = f - nI;
        atomicAdd(&divU[bndFaceCell[bi]], phiF[f]);
    }
}

__global__ void kDivLU(
    const int nI, const int nF,
    const int* owner, const int* neighbour,
    const double* cf, const double* cellC, const double* weight,
    const double* phiF, const double* fC, const double* fB,
    const double* gradF,
    const int* bndPatch, const int* bndFaceCell, const int* bndKind,
    const double* bndV0, const int* wallPatch, const int isOmega,
    double* diag, double* upper, double* lower, double* source,
    double* bndDiag, double* bndSrc)
{
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= nF) return;
    double phi = phiF[f];
    if (f < nI)
    {
        int O = owner[f], N = neighbour[f];
        double up = dmax(phi, 0.0), dn = dmax(-phi, 0.0);
        atomicAdd(&diag[O], up); atomicAdd(&diag[N], dn);   // face-parallel race fix
        // LDU: upper = owner-row coeff at neighbour; lower = neighbour-row coeff at owner.
        // Upwind: row O: diag+phi, no N coeff when phi>0; row N: lower=-phi.
        upper[f] -= dn;
        lower[f] -= up;

        int upCell = (phi >= 0.0) ? O : N;
        double fUp = fC[upCell];
        double gx = gradF[3*upCell+0], gy = gradF[3*upCell+1], gz = gradF[3*upCell+2];
        double flx = cf[3*f+0]-cellC[3*upCell+0];
        double fly = cf[3*f+1]-cellC[3*upCell+1];
        double flz = cf[3*f+2]-cellC[3*upCell+2];
        double fLU = fUp + gx*flx + gy*fly + gz*flz;
        double d = phi*(fLU-fUp);
        atomicAdd(&source[O], -d);
        atomicAdd(&source[N],  d);
    }
    else
    {
        int bi = f - nI;
        int O = bndFaceCell[bi];
        int p = bndPatch[bi];
        int kind = bndKind[bi];          // per-boundary-face kind (NOT per-patch index p)
        if (isOmega && wallPatch[p]) kind = BC_OMEGA_WALL_FUNCTION;
        if (kind == BC_CYCLIC) return;   // wedge cyclic: paired face belongs to same cell; net flux 0

        if (kind == BC_OMEGA_WALL_FUNCTION)
        {
            // Dirichlet face value from wall function (updated omega.b)
            double fv = fB ? fB[bi] : fC[O];
            atomicAdd(&source[O], -phi*fv);
            if (bndSrc) atomicAdd(&bndSrc[O], -phi*fv);
        }
        else if (kind == BC_FIXED_VALUE)
        {
            double fv = bndV0[bi];
            atomicAdd(&source[O], -phi*fv);
            if (bndSrc) atomicAdd(&bndSrc[O], -phi*fv);
        }
        else if (kind == BC_INLET_OUTLET)
        {
            if (phi < 0.0) { atomicAdd(&source[O], -phi*bndV0[bi]); if (bndSrc) atomicAdd(&bndSrc[O], -phi*bndV0[bi]); }
            else           { atomicAdd(&diag[O], phi);       // zeroGradient outflow
                             if (bndDiag) atomicAdd(&bndDiag[O], phi); }
        }
        else
        {
            // zeroGradient / symmetry / kqRWallFunction / wall k: f_f = f_O
            atomicAdd(&diag[O], phi);
            if (bndDiag) atomicAdd(&bndDiag[O], phi);
        }
    }
}

__global__ void kLapCorr(
    const int nI, const int nF,
    const int* owner, const int* neighbour,
    const double* magSf, const double* deltaCoeff, const double* weight,
    const double* corr,
    const double* gammaF, const double* gradF,
    const int* bndPatch, const int* bndFaceCell, const int* bndKind,
    const double* bndV0, const double* fB, const double* phiF,
    const int* wallPatch, const double* bndDeltaCoeff,
    const double* bndCorr, const int isOmega,
    double* diag, double* upper, double* lower, double* source,
    double* bndDiag, double* bndSrc)
{
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= nF) return;
    double g = gammaF[f];
    double mag = magSf[f];
    if (f < nI)
    {
        int O = owner[f], N = neighbour[f];
        double off = -g*mag*deltaCoeff[f];
        upper[f] += off; lower[f] += off;   // accumulate with implicit convection coeffs
        atomicAdd(&diag[O], -off); atomicAdd(&diag[N], -off);
        double cx = corr[3*f+0], cy = corr[3*f+1], cz = corr[3*f+2];
        // correctedSnGrad uses face-interpolated cell gradient; flux correction has magSf
        double w = weight[f];
        double gx = w*gradF[3*O+0] + (1.0-w)*gradF[3*N+0];
        double gy = w*gradF[3*O+1] + (1.0-w)*gradF[3*N+1];
        double gz = w*gradF[3*O+2] + (1.0-w)*gradF[3*N+2];
        double cf = g*mag*(cx*gx + cy*gy + cz*gz);
        atomicAdd(&source[O],  cf);
        atomicAdd(&source[N], -cf);
    }
    else
    {
        int bi = f - nI;
        int O = bndFaceCell[bi];
        int p = bndPatch[bi];
        int kind = bndKind[bi];          // per-boundary-face kind (NOT per-patch index p)
        if (isOmega && wallPatch[p]) kind = BC_OMEGA_WALL_FUNCTION;

        if (kind == BC_CYCLIC) return;   // same-cell wedge cyclic: paired face value == cell value -> zero flux (incl. corr)

        // boundary correctedSnGrad flux correction (always present)
        double cx = bndCorr[3*bi+0], cy = bndCorr[3*bi+1], cz = bndCorr[3*bi+2];
        atomicAdd(&source[O], g*mag*(cx*gradF[3*O+0]+cy*gradF[3*O+1]+cz*gradF[3*O+2]));

        bool dir = false; double val = 0.0;
        if (kind == BC_FIXED_VALUE) { dir = true; val = bndV0[bi]; }
        else if (kind == BC_OMEGA_WALL_FUNCTION) { dir = true; val = fB ? fB[bi] : 0.0; }
        else if (kind == BC_INLET_OUTLET) { if (phiF[f] < 0.0) { dir = true; val = bndV0[bi]; } }
        // zeroGradient / symmetry / kqRWallFunction / wall k: no Dirichlet diag/source
        if (dir)
        {
            double Kb = g*mag*bndDeltaCoeff[bi];
            atomicAdd(&diag[O], Kb);
            atomicAdd(&source[O], Kb*val);
            if (bndDiag) atomicAdd(&bndDiag[O], Kb);
            if (bndSrc)  atomicAdd(&bndSrc[O], Kb*val);
        }
    }
}

__global__ void kGammaBnd(const int nB, const int* bndFaceCell,
                          const double* alphaC, const double* rhoB,
                          const double* muB, const double* nutB, double* gammaB)
{
    int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= nB) return;
    int c = bndFaceCell[bi];
    // rho_b*(alpha*nut_b + mu_b/rho_b) = alpha*rho_b*nut_b + mu_b
    gammaB[bi] = alphaC[c]*rhoB[bi]*nutB[bi] + muB[bi];
}

__global__ void kSp(const int nC, const double* vol, const double* c, double* diag)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    diag[i] += vol[i]*c[i];
}

__global__ void kSuSp(const int nC, const double* vol, const double* susp,
                      const double* f, double* diag, double* source)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    diag[i]   += vol[i]*dmax(susp[i], 0.0);
    source[i] -= vol[i]*dmin(susp[i], 0.0)*f[i];
}

__global__ void kBound(const int nC, const double lo, double* f)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    f[i] = dmax(f[i], lo);
}

// ===========================================================================
// 物理 kernel
// ===========================================================================
__global__ void kS2GbyNu(const int nC, const double* gradU, double* S2, double* GbyNu)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    const double* g = gradU + 9*i;
    double S[3][3];
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            S[r][c] = 0.5*(g[3*r+c] + g[3*c+r]);
    double s2 = 0;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) s2 += S[r][c]*S[r][c];
    S2[i] = 2.0*s2;

    double trT = g[0] + g[4] + g[8];
    double gb = 0;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
        {
            double Trc = g[3*r+c] + g[3*c+r];
            double dev = Trc - (r==c ? 2.0*trT/3.0 : 0.0);  // trace(twoSymm)=2*trT
            gb += dev*g[3*r+c];
        }
    GbyNu[i] = gb;
}

__global__ void kProdG(const int nC, const double* nut, const double* gb, double* G)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    G[i] = nut[i]*gb[i];
}

__global__ void kCDkOmega(const int nC, const double alphaOmega2,
                          const double* gK, const double* gO, const double* omega,
                          double* CDk)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    double dot = gK[3*i+0]*gO[3*i+0] + gK[3*i+1]*gO[3*i+1] + gK[3*i+2]*gO[3*i+2];
    CDk[i] = 2.0*alphaOmega2*dot/omega[i];
}

__global__ void kBlend(
    const int nC, const double betaStar,
    const double* y, const double* k, const double* omega, const double* S2,
    const double* nu, const double* CDkOmega,
    const double alphaOmega2, const bool F3,
    double* F1, double* F23)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    double yi = dmax(y[i], 1e-16);
    double ki = dmax(k[i], 1e-30);
    double oi = dmax(omega[i], 1e-30);
    double nui = dmax(nu[i], 1e-30);

    double arg1a = sqrt(ki)/(betaStar*oi*yi);
    double arg1b = 500.0*nui/(yi*yi*oi);
    double CDkOmegaPlus = dmax(CDkOmega[i], 1e-10);
    double arg1c = 4.0*alphaOmega2*ki/(CDkOmegaPlus*yi*yi);
    double arg1 = dmin(dmin(dmax(arg1a, arg1b), arg1c), 10.0);
    double f1v = tanh(arg1*arg1*arg1*arg1);

    double arg2a = 2.0*sqrt(ki)/(betaStar*oi*yi);
    double arg2b = 500.0*nui/(yi*yi*oi);
    double arg2 = dmin(dmax(arg2a, arg2b), 100.0);
    double f2v = tanh(arg2*arg2);
    double F3v = 1.0;
    if (F3)
    {
        double arg3 = dmin(150.0*nui/(oi*yi*yi), 10.0);
        F3v = 1.0 - tanh(arg3*arg3*arg3*arg3);
    }
    F1[i] = f1v;
    F23[i] = f2v*F3v;
}

__global__ void kMixCoeffs(
    const int nC, const double* F1,
    double aK1, double aK2, double aO1, double aO2,
    double g1, double g2, double b1, double b2,
    double* alphaK, double* alphaOmega, double* gamma, double* beta)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    double f = F1[i];
    alphaK[i]     = f*aK1 + (1-f)*aK2;
    alphaOmega[i] = f*aO1 + (1-f)*aO2;
    gamma[i]      = f*g1  + (1-f)*g2;
    beta[i]       = f*b1  + (1-f)*b2;
}

__global__ void kNuNuEff(const int nC, const double* rho, const double* mu,
                         const double* nut, double* nu, double* nuEff)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    double nui = mu[i]/rho[i];
    nu[i] = nui;
    if (nuEff) nuEff[i] = nui + nut[i];
}

__global__ void kOmegaProd(const int nC, const double* vol, const double* rho,
                          const double* gamma, const double* GbyNu,
                          const double c1, const double a1, const double betaStar,
                          const double* omega, const double b1, const double* F23,
                          const double* S2, double* source)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    double lim = (c1/a1)*betaStar*omega[i]*dmax(a1*omega[i], b1*F23[i]*sqrt(dmax(S2[i],0.0)));
    double minProd = dmin(GbyNu[i], lim);
    source[i] += vol[i]*rho[i]*gamma[i]*minProd;
}

__global__ void kKProd(const int nC, const double* vol, const double* rho,
                       const double* G, const double c1, const double betaStar,
                       const double* k, const double* omega, double* source)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    double Pk = dmin(G[i], c1*betaStar*k[i]*omega[i]);
    source[i] += vol[i]*rho[i]*Pk;
}

__global__ void kFaceInterpolate(const int nI, const int nF,
                                const int* owner, const int* neighbour,
                                const double* weight, const int* bndFaceCell,
                                const double* cell, double* face)
{
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= nF) return;
    if (f < nI)
    {
        int O = owner[f], N = neighbour[f];
        double w = weight[f];
        face[f] = w*cell[O] + (1-w)*cell[N];
    }
    else
    {
        int bi = f - nI;
        face[f] = cell[bndFaceCell[bi]];
    }
}

// ===========================================================================
// 壁面距离（meshWave 近似；顶点/面几何受限，见 docs 口径偏差）
// ===========================================================================
__global__ void kWallInitDist(const int nC, double* dist2)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    dist2[i] = 1e30;
}

__global__ void kWallInitFaces(
    const int nI, const int nB, const int* wallPatch,
    const int* bndPatch, const int* bndFaceCell,
    const double* cf, const double* cellC, double* dist2, double* origin)
{
    int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= nB) return;
    if (!wallPatch[bndPatch[bi]]) return;
    int f = nI + bi;
    int c = bndFaceCell[bi];
    double dx = cf[3*f+0]-cellC[3*c+0];
    double dy = cf[3*f+1]-cellC[3*c+1];
    double dz = cf[3*f+2]-cellC[3*c+2];
    double d2 = dx*dx+dy*dy+dz*dz;
    if (d2 < dist2[c])
    {
        dist2[c] = d2;
        origin[3*c+0] = cf[3*f+0]; origin[3*c+1] = cf[3*f+1]; origin[3*c+2] = cf[3*f+2];
    }
}

__global__ void kWallWave(const int nI, const int* owner, const int* neighbour,
                         const double* cellC, double* dist2, double* origin)
{
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= nI) return;
    int O = owner[f], N = neighbour[f];
    {
        double dx = cellC[3*N+0]-origin[3*O+0];
        double dy = cellC[3*N+1]-origin[3*O+1];
        double dz = cellC[3*N+2]-origin[3*O+2];
        double d2 = dx*dx+dy*dy+dz*dz;
        if (d2 < dist2[N])
        {
            dist2[N] = d2;
            origin[3*N+0] = origin[3*O+0]; origin[3*N+1] = origin[3*O+1]; origin[3*N+2] = origin[3*O+2];
        }
    }
    {
        double dx = cellC[3*O+0]-origin[3*N+0];
        double dy = cellC[3*O+1]-origin[3*N+1];
        double dz = cellC[3*O+2]-origin[3*N+2];
        double d2 = dx*dx+dy*dy+dz*dz;
        if (d2 < dist2[O])
        {
            dist2[O] = d2;
            origin[3*O+0] = origin[3*N+0]; origin[3*O+1] = origin[3*N+1]; origin[3*O+2] = origin[3*N+2];
        }
    }
}

__global__ void kWallPlaneCorrect(
    const int nI, const int nB, const int* wallPatch,
    const int* bndPatch, const int* bndFaceCell,
    const double* cf, const double* cellC, const double* sf, const double* magSf,
    double* dist2)
{
    int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= nB) return;
    if (!wallPatch[bndPatch[bi]]) return;
    int f = nI + bi;
    int c = bndFaceCell[bi];
    double nx = sf[3*f+0]/magSf[f], ny = sf[3*f+1]/magSf[f], nz = sf[3*f+2]/magSf[f];
    double dx = cellC[3*c+0]-cf[3*f+0];
    double dy = cellC[3*c+1]-cf[3*f+1];
    double dz = cellC[3*c+2]-cf[3*f+2];
    double dn = fabs(dx*nx+dy*ny+dz*nz);
    double d2 = dn*dn;
    if (d2 < dist2[c]) dist2[c] = d2;
}

__global__ void kWaveInit(const int nF, double* fo, double* fd2, const int nC,
                          double* co, double* cd2)
{
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f < nF) { fd2[f] = -1.0; fo[3*f]=0; fo[3*f+1]=0; fo[3*f+2]=0; }
    if (f < nC) { cd2[f] = -1.0; co[3*f]=0; co[3*f+1]=0; co[3*f+2]=0; }
}

__global__ void kWaveSetWall(const int nI, const int nB, const int* wallPatch,
                             const int* bndPatch, const double* cf,
                             double* fo, double* fd2)
{
    int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= nB) return;
    if (!wallPatch[bndPatch[bi]]) return;
    int f = nI + bi;
    fd2[f] = 0.0;
    fo[3*f+0] = cf[3*f+0]; fo[3*f+1] = cf[3*f+1]; fo[3*f+2] = cf[3*f+2];
}

__global__ void kWaveFaceUpd(const int nI, const int nB, const int nF,
                             const int* owner, const int* neighbour,
                             const int* wallPatch, const int* bndPatch,
                             const int* bndFaceCell,
                             const double* cf, const double* co, const double* cd2,
                             double* fo, double* fd2, int* changed)
{
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= nF) return;
    if (f >= nI)
    {
        int bi = f - nI;
        if (wallPatch[bndPatch[bi]]) return;   // wall face fixed at origin cf, d2=0
    }
    double cx = cf[3*f+0], cy = cf[3*f+1], cz = cf[3*f+2];
    double bd2 = fd2[f];
    double bx = fo[3*f+0], by = fo[3*f+1], bz = fo[3*f+2];
    int c0 = (f < nI) ? owner[f] : bndFaceCell[f-nI];
    int c1 = (f < nI) ? neighbour[f] : -1;
    for (int k = 0; k < 2; ++k)
    {
        int c = k == 0 ? c0 : c1;
        if (c < 0) continue;
        if (cd2[c] < 0) continue;
        double dx = cx - co[3*c+0], dy = cy - co[3*c+1], dz = cz - co[3*c+2];
        double d2 = dx*dx + dy*dy + dz*dz;
        if (bd2 < 0 || d2 < bd2 - 1e-12*dmax(bd2, 1e-30))
        {
            bd2 = d2; bx = co[3*c+0]; by = co[3*c+1]; bz = co[3*c+2];
        }
    }
    if (bd2 < fd2[f] - 1e-12*dmax(fd2[f], 1e-30) || (fd2[f] < 0 && bd2 >= 0))
    {
        fd2[f] = bd2; fo[3*f+0]=bx; fo[3*f+1]=by; fo[3*f+2]=bz;
        atomicExch(changed, 1);
    }
}

__global__ void kWaveCellUpd(const int nC, const int* cellOff, const int* cellFaces,
                             const double* cellC, const double* fo, const double* fd2,
                             double* co, double* cd2, int* changed)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    double cx = cellC[3*i+0], cy = cellC[3*i+1], cz = cellC[3*i+2];
    double bd2 = cd2[i];
    double bx = co[3*i+0], by = co[3*i+1], bz = co[3*i+2];
    for (int k = cellOff[i]; k < cellOff[i+1]; ++k)
    {
        int f = cellFaces[k];
        if (fd2[f] < 0) continue;
        double dx = cx - fo[3*f+0], dy = cy - fo[3*f+1], dz = cz - fo[3*f+2];
        double d2 = dx*dx + dy*dy + dz*dz;
        if (bd2 < 0 || d2 < bd2 - 1e-12*dmax(bd2, 1e-30))
        {
            bd2 = d2; bx = fo[3*f+0]; by = fo[3*f+1]; bz = fo[3*f+2];
        }
    }
    if (bd2 < cd2[i] - 1e-12*dmax(cd2[i], 1e-30) || (cd2[i] < 0 && bd2 >= 0))
    {
        cd2[i] = bd2; co[3*i+0]=bx; co[3*i+1]=by; co[3*i+2]=bz;
        atomicExch(changed, 1);
    }
}

__global__ void kWaveFinalize(const int nC, const double* cd2, double* yCell)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    yCell[i] = cd2[i] > 0 ? sqrt(cd2[i]) : 0.0;
}

__global__ void kWallCollect(const int nI, const int nB, const int* wallPatch,
                             const int* bndPatch, int* list, unsigned int* cnt)
{
    int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= nB) return;
    if (!wallPatch[bndPatch[bi]]) return;
    unsigned int k = atomicAdd(cnt, 1);
    list[k] = nI + bi;
}

__global__ void kWallExact(const int nC, const double* cf, const double* cellC,
                           const int* list, const int nW, double* yCell)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    double cx = cellC[3*i+0], cy = cellC[3*i+1], cz = cellC[3*i+2];
    double best = 1e30;
    for (int k = 0; k < nW; ++k)
    {
        int f = list[k];
        double dx = cf[3*f+0]-cx, dy = cf[3*f+1]-cy, dz = cf[3*f+2]-cz;
        double d2 = dx*dx + dy*dy + dz*dz;
        if (d2 < best) best = d2;
    }
    yCell[i] = sqrt(best);
}

__global__ void kFinalizeY(const int nC, const double* dist2, double* yCell)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    yCell[i] = sqrt(dmax(dist2[i], 0.0));
}

__global__ void kBndY(const int nB, const int* wallPatch, const int* bndPatch,
                     const int* bndFaceCell, const double* yCell, double* yBnd)
{
    int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= nB) return;
    if (wallPatch[bndPatch[bi]]) yBnd[bi] = 2.220446049250313e-16;
    else yBnd[bi] = yCell[bndFaceCell[bi]];
}

// ===========================================================================
// 壁面函数
// ===========================================================================
__device__ inline double yPlusLamDevice(double kappa, double E)
{
    double ypl = 11.0;
    for (int i = 0; i < 10; ++i) ypl = log(dmax(E*ypl, 1.0))/kappa;
    return ypl;
}

__global__ void kWallCount(const int nB, const int* wallPatch, const int* bndPatch,
                           const int* bndFaceCell, int* wallCnt)
{
    int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= nB) return;
    if (!wallPatch[bndPatch[bi]]) return;
    atomicAdd(&wallCnt[bndFaceCell[bi]], 1);
}

// OF7 omegaWallFunction::calculate (non-blended branch), corner weight w=1/nWallFaces:
//   y+ < yPlusLam: omega = 6 nu/(beta1 y^2), G0 += w*G_old
//   else:          omega = uStar/(Cmu^0.5 kappa y),
//                  G0 += w * sqr(uStar*magGradUw*y/uPlus)/(nu*kappa*yPlus)
__global__ void kOmegaWallAccum(
    const int nB, const int* wallPatch, const int* bndPatch, const int* bndFaceCell,
    const double* yWallB, const double* kC,
    const double* muB, const double* rhoB, const double* bndDc, const int faceY,
    const double* UC, const double* UB, const double* deltaC,
    double kappa, double E, double Cmu, double beta1,
    const double* G, const int* wallCnt,
    double* omegaWall0, double* G0, double* dbgOmW)
{
    int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= nB) return;
    if (!wallPatch[bndPatch[bi]]) return;
    int c = bndFaceCell[bi];
    double w = 1.0 / dmax((double)wallCnt[c], 1.0);
    // OF7: nuw = muB/rhoB（面级分子运动粘度）；y 取逐面 nearWallDist ypatch
    // （yWallB[bi]，同 patch 点邻面 smallestDist）。faceY=1 时退回 1/dc 投影对照。
    double nu = muB[bi]/rhoB[bi];
    double y = faceY ? dmax(1.0/bndDc[bi], 1e-16) : dmax(yWallB[bi], 1e-16);
    double k = dmax(kC[c], 1e-30);
    double ypl = pow(Cmu, 0.25)*y*sqrt(k)/nu;
    double yplLam = yPlusLamDevice(kappa, E);
    double omW, gsrc;
    if (ypl < yplLam)
    {
        omW = 6.0*nu/(beta1*y*y);
        gsrc = G[c];
    }
    else
    {
        double uStar = sqrt(sqrt(Cmu)*k);
        omW = uStar/(sqrt(Cmu)*kappa*y);
        double uPlus = log(dmax(E*ypl, 1.0))/kappa;
        double dux = UC[3*c+0] - UB[3*bi+0];
        double duy = UC[3*c+1] - UB[3*bi+1];
        double duz = UC[3*c+2] - UB[3*bi+2];
        double magGradUw = sqrt(dux*dux + duy*duy + duz*duz)*deltaC[bi];
        double g0 = (uStar*magGradUw*y/uPlus);
        gsrc = g0*g0/(nu*kappa*ypl);
    }
    atomicAdd(&omegaWall0[c], w*omW);
    atomicAdd(&G0[c], w*gsrc);
    if (dbgOmW) dbgOmW[bi] = omW;
}

__global__ void kOmegaWallApply(const int nC, const int* wallCnt,
                                const double* omegaWall0, const double* G0,
                                double* omega, double* G)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    if (wallCnt[i] > 0)
    {
        omega[i] = omegaWall0[i];
        G[i] = G0[i];
    }
}

__global__ void kOmegaWallFace(const int nB, const int* wallPatch, const int* bndPatch,
                               const int* bndFaceCell, const double* omega, double* omegaB)
{
    int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= nB) return;
    if (!wallPatch[bndPatch[bi]]) return;
    omegaB[bi] = omega[bndFaceCell[bi]];
}

__global__ void kNutWall(
    const int nB, const int* wallPatch, const int* bndPatch, const int* bndFaceCell,
    const double* yWallB, const double* kC,
    const double* muB, const double* rhoB, const double* bndDc, const int faceY,
    double kappa, double E, double Cmu, double* nutB, double* dbgNutW)
{
    int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= nB) return;
    if (!wallPatch[bndPatch[bi]]) return;
    int c = bndFaceCell[bi];
    double nu = muB[bi]/rhoB[bi];
    double y = faceY ? dmax(1.0/bndDc[bi], 1e-16) : dmax(yWallB[bi], 1e-16);
    double k = dmax(kC[c], 1e-30);
    double ypl = pow(Cmu, 0.25)*y*sqrt(k)/nu;
    double yplLam = yPlusLamDevice(kappa, E);
    double nutw = 0.0;
    if (ypl > yplLam) nutw = nu*(ypl*kappa/log(dmax(E*ypl,1.0)) - 1.0);
    nutB[bi] = nutw;
    if (dbgNutW) dbgNutW[bi] = nutw;
}

__global__ void kCorrectNut(const int nC, const double a1, const double b1,
                           const double* k, const double* omega, const double* S2,
                           const double* F23, double* nut)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    double denom = dmax(a1*omega[i], b1*F23[i]*sqrt(dmax(S2[i], 0.0)));
    nut[i] = a1*k[i]/denom;
}

// kOmegaWilcox06::correctNut(): nut = k / max(omega, Clim*sqrt(2*magSqr(dev(symm(gradU)))/betaStar))
__global__ void kWilcoxNut(const int nC, double Clim, double betaStar,
                           const double* gradU, const double* k, const double* omega, double* nut)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    const double* g = gradU + 9*i;
    double tr = g[0] + g[4] + g[8];
    double m2 = 0.0;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
        {
            double s = 0.5*(g[3*r+c] + g[3*c+r]) - (r==c ? tr/3.0 : 0.0);
            m2 += s*s;
        }
    double ob = Clim*sqrt(2.0*m2/betaStar);
    double w = omega[i] > ob ? omega[i] : ob;
    nut[i] = k[i]/w;
}

__global__ void kAlphat(const int nC, const int nB,
                       const int* wallPatch, const int* bndPatch, const int* bndFaceCell,
                       const double* rhoC, const double* rhoB,
                       const double* nutC, const double* nutB,
                       double Prt, double alphatPrt, double* alphatC, double* alphatB)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nC) alphatC[i] = rhoC[i]*nutC[i]/Prt;
    if (i >= nB) return;
    int c = bndFaceCell[i];
    if (wallPatch[bndPatch[i]]) alphatB[i] = rhoB[i]*nutB[i]/alphatPrt;
    else alphatB[i] = rhoC[c]*nutC[c]/Prt;
}

__global__ void kAlphaEff(const int nC, const int nB,
                         const double* alphaC, const double* alphatC, double* outC,
                         const double* alphaB, const double* alphatB, double* outB)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nC) outC[i] = alphaC[i] + alphatC[i];
    if (i < nB) outB[i] = alphaB[i] + alphatB[i];
}

// ===========================================================================
// SymGS 求解  [SWAP-S4]
// ===========================================================================
// PoC：面累加两阶段 Jacobi（O(nI)，替代串行 GS；最终由 S4 solveSmoothSymGS 替换）
__global__ void kZeroOff(const int nC, double* off)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nC) off[i] = 0.0;
}

__global__ void kAccumOff(const int nI, const int* owner, const int* neighbour,
                          const double* upper, const double* lower,
                          const double* psi, double* off)
{
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= nI) return;
    atomicAdd(&off[owner[f]],    upper[f]*psi[neighbour[f]]);
    atomicAdd(&off[neighbour[f]], lower[f]*psi[owner[f]]);
}

__global__ void kJacobiUpdate(const int nC, const double* diag,
                              const double* source, const double* off, double* psi)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    if (fabs(diag[i]) > 1e-30) psi[i] = (source[i]-off[i])/diag[i];
}

__global__ void kResidJac(const int nC, const double* diag,
                          const double* source, const double* off,
                          const double* psi, double* res)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    res[i] = source[i] - diag[i]*psi[i] - off[i];
}

// 壁面 omega 约束：OF7 omegaWallFunction::manipulateMatrix -> fvMatrix::setValues。
// 语义（fvMatrix.C setValues，asymmetric 分支）：
//   1) 固定行 source_i = diag_i * value；
//   2) 清零 off-diag 之前，先把被钉单元对邻行的耦合贡献折进邻行 source：
//        i=owner:    source_N -= lower[f] * value
//        i=neighbour: source_O -= upper[f] * value
//   3) 再清零 upper/lower。不放大 diag（不重置为 1）。
__global__ void kOmegaPinOff(const int nI, const int* owner, const int* neighbour,
                             const int* wallCnt, const double* omega,
                             double* upper, double* lower, double* source)
{
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= nI) return;
    int O = owner[f], N = neighbour[f];
    if (wallCnt[O] > 0) atomicAdd(&source[N], -lower[f]*omega[O]);
    if (wallCnt[N] > 0) atomicAdd(&source[O], -upper[f]*omega[N]);
    if (wallCnt[O] > 0) upper[f] = 0.0;
    if (wallCnt[N] > 0) lower[f] = 0.0;
}

__global__ void kOmegaPinRow(const int nC, const int* wallCnt, const double* omega,
                             const double* diag, double* source)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    if (wallCnt[i] > 0) source[i] = diag[i]*omega[i];
}

}  // namespace

// ===========================================================================
// host 工具
// ===========================================================================
static TurbCoeffs g_coeff;

template <class T>
static void allocD(T*& p, size_t n) { p = (T*)devAlloc(n*sizeof(T)); }

static std::vector<int> wallPatchFlags(const Mesh& m)
{
    std::vector<int> w(m.nPatches(), 0);
    for (int p = 0; p < m.nPatches(); ++p)
        if (m.patches[p].type == "wall") w[p] = 1;
    return w;
}

static TurbContext* makeContext(const Mesh& m)
{
    TurbContext* ctx = new TurbContext;
    ctx->m = &m;
    ctx->nC = m.nCells; ctx->nI = m.nInternalFaces; ctx->nF = m.nFaces;
    ctx->nB = m.nBndFaces; ctx->nPatches = (int)m.patches.size();
    ctx->coeff = g_coeff;

    std::vector<int> hBndPatch(ctx->nB);
    std::vector<int> hWall = wallPatchFlags(m);
    int bi = 0;
    for (int pi = 0; pi < ctx->nPatches; ++pi)
    {
        const Patch& p = m.patches[pi];
        for (int j = 0; j < p.nFaces; ++j, ++bi) hBndPatch[bi] = pi;
    }
    allocD(ctx->bndPatch, ctx->nB);
    allocD(ctx->wallPatch, ctx->nPatches);
    devH2D(ctx->bndPatch, hBndPatch.data(), ctx->nB*sizeof(int));
    devH2D(ctx->wallPatch, hWall.data(), ctx->nPatches*sizeof(int));
    allocD(ctx->bndFaceCell, ctx->nB);
    allocD(ctx->bndDeltaCoeff, ctx->nB);
    allocD(ctx->bndCorr, 3*ctx->nB);

    bi = 0;
    for (int pi = 0; pi < ctx->nPatches; ++pi)
    {
        const Patch& p = m.patches[pi];
        if (p.nFaces == 0) continue;
        if (p.faceCells) cudaMemcpy(ctx->bndFaceCell+bi, p.faceCells,
                                     p.nFaces*sizeof(int), cudaMemcpyDeviceToDevice);
        if (p.deltaCoeff) cudaMemcpy(ctx->bndDeltaCoeff+bi, p.deltaCoeff,
                                     p.nFaces*sizeof(double), cudaMemcpyDeviceToDevice);
        if (p.corr) cudaMemcpy(ctx->bndCorr+3*bi, p.corr,
                               3*p.nFaces*sizeof(double), cudaMemcpyDeviceToDevice);
        bi += p.nFaces;
    }

    allocD(ctx->yCell, ctx->nC);
    allocD(ctx->yWallB, ctx->nB);
    allocD(ctx->S2, ctx->nC); allocD(ctx->GbyNu, ctx->nC); allocD(ctx->G, ctx->nC);
    allocD(ctx->CDkOmega, ctx->nC); allocD(ctx->F1, ctx->nC); allocD(ctx->F23, ctx->nC);
    allocD(ctx->nu, ctx->nC); allocD(ctx->nuEff, ctx->nC); allocD(ctx->divU, ctx->nC);
    allocD(ctx->gradK, 3*ctx->nC); allocD(ctx->gradOmega, 3*ctx->nC);
    allocD(ctx->gradKlim, 3*ctx->nC); allocD(ctx->gradOlim, 3*ctx->nC);
    allocD(ctx->gradU, 9*ctx->nC);
    allocD(ctx->gamma, ctx->nC); allocD(ctx->beta, ctx->nC);
    allocD(ctx->alphaK, ctx->nC); allocD(ctx->alphaOmega, ctx->nC);
    allocD(ctx->faceGamma, ctx->nF);
    allocD(ctx->stressF, 9*ctx->nF);
    allocD(ctx->G0, ctx->nC);
    allocD(ctx->omegaWall0, ctx->nC);
    allocD(ctx->wallCnt, ctx->nC);
    allocD(ctx->wallDbgOmW, ctx->nB); allocD(ctx->wallDbgNutW, ctx->nB);
    allocD(ctx->susp, ctx->nC); allocD(ctx->tmpC1, ctx->nC); allocD(ctx->tmpC2, ctx->nC);
    allocD(ctx->gmaxK, ctx->nC); allocD(ctx->gminK, ctx->nC); allocD(ctx->limK, ctx->nC);
    allocD(ctx->gmaxO, ctx->nC); allocD(ctx->gminO, ctx->nC); allocD(ctx->limO, ctx->nC);
    allocD(ctx->bndDiagOm, ctx->nC); allocD(ctx->bndSrcOm, ctx->nC);
    allocD(ctx->bndDiagKm, ctx->nC); allocD(ctx->bndSrcKm, ctx->nC);

    auto allocMat = [&](turb_detail::Mat& A)
    {
        A.nC = ctx->nC; A.nI = ctx->nI;
        allocD(A.diag, ctx->nC); allocD(A.upper, ctx->nI);
        allocD(A.lower, ctx->nI); allocD(A.source, ctx->nC);
    };
    allocMat(ctx->om); allocMat(ctx->km);
    lduBuildAddr(m, ctx->addr);
    return ctx;
}

static void freeContext(TurbContext* ctx)
{
    if (!ctx) return;
    devFree(ctx->bndPatch); devFree(ctx->bndFaceCell);
    devFree(ctx->bndDeltaCoeff); devFree(ctx->bndCorr); devFree(ctx->wallPatch);
    devFree(ctx->yCell);
    devFree(ctx->yWallB);
    devFree(ctx->S2); devFree(ctx->GbyNu); devFree(ctx->G);
    devFree(ctx->CDkOmega); devFree(ctx->F1); devFree(ctx->F23);
    devFree(ctx->nu); devFree(ctx->nuEff); devFree(ctx->divU);
    devFree(ctx->gradK); devFree(ctx->gradOmega); devFree(ctx->gradU);
    devFree(ctx->gradKlim); devFree(ctx->gradOlim);
    devFree(ctx->gamma); devFree(ctx->beta); devFree(ctx->alphaK); devFree(ctx->alphaOmega);
    devFree(ctx->faceGamma); devFree(ctx->stressF); devFree(ctx->G0);
    devFree(ctx->omegaWall0); devFree(ctx->wallCnt);
    devFree(ctx->wallDbgOmW); devFree(ctx->wallDbgNutW);
    devFree(ctx->susp); devFree(ctx->tmpC1); devFree(ctx->tmpC2);
    devFree(ctx->gmaxK); devFree(ctx->gminK); devFree(ctx->limK);
    devFree(ctx->gmaxO); devFree(ctx->gminO); devFree(ctx->limO);
    devFree(ctx->bndDiagOm); devFree(ctx->bndSrcOm);
    devFree(ctx->bndDiagKm); devFree(ctx->bndSrcKm);
    devFree(ctx->om.diag); devFree(ctx->om.upper); devFree(ctx->om.lower); devFree(ctx->om.source);
    devFree(ctx->km.diag); devFree(ctx->km.upper); devFree(ctx->km.lower); devFree(ctx->km.source);
    lduFreeAddr(ctx->addr);
    delete ctx;
}

// 从场 bc 构造边界 kind/v0 设备数组
static void buildBndBC(const Mesh& m, const std::vector<PatchBC>& bc,
                       int*& dKind, double*& dV0)
{
    std::vector<int> kind(m.nBndFaces);
    std::vector<double> v0(m.nBndFaces);
    int bi = 0;
    for (int pi = 0; pi < m.nPatches(); ++pi)
    {
        const Patch& p = m.patches[pi];
        int k = (pi < (int)bc.size()) ? bc[pi].kind : BC_UNKNOWN;
        double v = (pi < (int)bc.size()) ? bc[pi].v[0] : 0.0;
        for (int j = 0; j < p.nFaces; ++j, ++bi) { kind[bi] = k; v0[bi] = v; }
    }
    allocD(dKind, m.nBndFaces);
    allocD(dV0, m.nBndFaces);
    devH2D(dKind, kind.data(), m.nBndFaces*sizeof(int));
    devH2D(dV0, v0.data(), m.nBndFaces*sizeof(double));
}

__global__ void kResidNormSq(const int nC, const double* diag, const double* source,
                             const double* off, const double* psi, double* out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    double r = source[i] - diag[i]*psi[i] - off[i];
    atomicAdd(out, r*r);
}

// Symmetric multi-color Gauss-Seidel (share LduAddr/coloring with S4).
// Falls back to no-op for cells with |diag|<=1e-30 (same guard as Jacobi version).
static void solveSymGS(const Mesh& m, const LduAddr& addr, const turb_detail::Mat& A,
                      double* psi, const SolveCtrl& ctrl, SolveInfo& info,
                      const char* tag, const double* bndDiag, const double* bndSrc)
{
    info.iters = 0; info.initRes = 0; info.finalRes = 0;
    double* off = nullptr; allocD(off, m.nCells);
    double* dsum = nullptr; allocD(dsum, 1);

    auto residualNorm = [&]()
    {
        cudaMemset(dsum, 0, sizeof(double));
        kZeroOff<<<(m.nCells+255)/256,256>>>(m.nCells, off);
        kAccumOff<<<(m.nInternalFaces+255)/256,256>>>(
            m.nInternalFaces, m.owner, m.neighbour, A.upper, A.lower, psi, off);
        kResidNormSq<<<(m.nCells+255)/256,256>>>(
            m.nCells, A.diag, A.source, off, psi, dsum);
        double h = 0.0;
        devD2H(&h, dsum, sizeof(double));
        return sqrt(h);
    };

    {
        static bool dumped = false;
        const char* dd = getenv("TURB_DUMP");
        if (dd && !dumped)
        {
            dumped = true;
            std::string dir(dd);
            auto dump = [&](const char* nm, const double* dev, size_t n) {
                std::vector<double> h(n); devD2H(h.data(), dev, n*sizeof(double));
                FILE* fp = fopen((dir + "/" + nm + ".bin").c_str(), "wb");
                if (fp) { fwrite(h.data(), sizeof(double), n, fp); fclose(fp); }
            };
            auto dumpI = [&](const char* nm, const int* dev, size_t n) {
                std::vector<int> h(n); devD2H(h.data(), dev, n*sizeof(int));
                FILE* fp = fopen((dir + "/" + nm + ".bin").c_str(), "wb");
                if (fp) { fwrite(h.data(), sizeof(int), n, fp); fclose(fp); }
            };
            // 未折叠口径（对齐 golden fvMatrix::diag()/source()，边界对角/源项已扣除）：
            //   diag_raw = diag_folded - bndDiag ;  source_raw = source_folded - bndSrc
            std::vector<double> hd(m.nCells), hs(m.nCells), hbd(m.nCells, 0.0), hbs(m.nCells, 0.0);
            devD2H(hd.data(), A.diag, m.nCells*sizeof(double));
            devD2H(hs.data(), A.source, m.nCells*sizeof(double));
            if (bndDiag) devD2H(hbd.data(), bndDiag, m.nCells*sizeof(double));
            if (bndSrc)  devD2H(hbs.data(), bndSrc,  m.nCells*sizeof(double));
            std::vector<double> hdu(m.nCells), hsu(m.nCells);
            for (int i = 0; i < m.nCells; ++i)
            {
                hdu[i] = hd[i] - hbd[i];
                hsu[i] = hs[i] - hbs[i];
            }
            std::string tg(tag ? tag : "om");
            auto dumpH = [&](const char* nm, const std::vector<double>& h) {
                FILE* fp = fopen((dir + "/" + nm + ".bin").c_str(), "wb");
                if (fp) { fwrite(h.data(), sizeof(double), h.size(), fp); fclose(fp); }
            };
            dumpH((tg + "_diag").c_str(), hdu);
            dumpH((tg + "_source").c_str(), hsu);
            dumpH((tg + "_diag_fold").c_str(), hd);
            dumpH((tg + "_source_fold").c_str(), hs);
            dump((tg + "_psi0").c_str(), psi, m.nCells);
            dump((tg + "_upper").c_str(), A.upper, m.nInternalFaces);
            dump((tg + "_lower").c_str(), A.lower, m.nInternalFaces);
            dumpI("owner", m.owner, m.nInternalFaces);
            dumpI("neighbour", m.neighbour, m.nInternalFaces);
            dump("vol", m.vol, m.nCells);
        }
        static int dbgCount = 0;
        if (dbgCount < 2)
        {
            ++dbgCount;
            std::vector<double> hd(m.nCells), hs(m.nCells), hp(m.nCells);
            devD2H(hd.data(), A.diag, m.nCells*sizeof(double));
            devD2H(hs.data(), A.source, m.nCells*sizeof(double));
            devD2H(hp.data(), psi, m.nCells*sizeof(double));
            double dmin=1e300, dmax=-1e300; int bad=0, neg=0;
            for (int i=0;i<m.nCells;++i){ dmin=std::min(dmin,hd[i]); dmax=std::max(dmax,hd[i]); if (std::fabs(hd[i])<1e-30) ++bad; if (hd[i]<=0) ++neg; }
            fprintf(stderr, "[turbDiag] nC=%d diag=[%.3e, %.3e] bad=%d nonpos=%d\n", m.nCells, dmin, dmax, bad, neg);
        }
    }
    double initR = residualNorm();
    info.initRes = initR;
    double stop = fmax(ctrl.tol, ctrl.relTol*initR);
    double r = initR;
    for (int it = 0; it < ctrl.maxIter; ++it)
    {
        for (int sw = 0; sw < ctrl.nSweeps; ++sw)
        {
            kGsForward(addr, m.owner, m.neighbour, A.upper, A.lower, A.diag, A.source, psi);
            kGsBackward(addr, m.owner, m.neighbour, A.upper, A.lower, A.diag, A.source, psi);
        }
        r = residualNorm();
        info.iters = it + 1;
        info.finalRes = r;
        if (getenv("TURB_DBG") && (it < 8 || it == 9 || it == 19 || it == 49 || it == 99 || it == 199 || it == 499 || it == 999))
        {
            std::vector<double> hp(m.nCells);
            devD2H(hp.data(), psi, m.nCells*sizeof(double));
            double pmax = 0; int nnan = 0;
            for (int i = 0; i < m.nCells; ++i) { pmax = std::max(pmax, std::fabs(hp[i])); if (hp[i] != hp[i]) ++nnan; }
            fprintf(stderr, "[turbIt] it=%d res=%.4e maxpsi=%.4e nan=%d\n", it + 1, r, pmax, nnan);
            if (nnan) break;
        }
        if (r < stop) break;
        if (!(r == r) || r > 1e6 * initR) { break; }  // divergent: abort inner solve, caller holds old field
    }
    fprintf(stderr, "[turbSolve] iters=%d res=%.3e->%.3e (nColors=%d)\n",
            info.iters, info.initRes, info.finalRes, addr.nColors);
    devFree(off);
    devFree(dsum);
}

// ===========================================================================
// 公开 API
// ===========================================================================
const TurbCoeffs& turbCoeffs() { return g_coeff; }
void turbSetCoeffs(const TurbCoeffs& c) { g_coeff = c; }

TurbContext* turbCreateContext(const Mesh& m) { return makeContext(m); }
void turbFreeContext(TurbContext* ctx) { freeContext(ctx); }
const TurbTiming& turbTiming(const TurbContext* ctx) { return ctx->timing; }

void turbNuEff(const Mesh& m, const ScalarField& rho, const ScalarField& mu,
               const ScalarField& nut, double* nu, double* nuEff)
{
    kNuNuEff<<<(m.nCells+255)/256,256>>>(m.nCells, rho.c, mu.c, nut.c, nu, nuEff);
    devSync();
}

void turbProductionG(const Mesh&, const ScalarField& nut, const double* GbyNu, double* G)
{
    kProdG<<<(nut.nCells+255)/256,256>>>(nut.nCells, nut.c, GbyNu, G);
    devSync();
}

void wallDistY(const Mesh& m, double* yCell, double* yBnd, double* yWallBnd)
{
    // Exact replica of OpenFOAM-7 patchWave/FaceCellWave<wallPoint> (meshWave)
    // on host (geometry static). Reproduces OF propagationTol=0.01 queue order.
    const int nC = m.nCells, nF = m.nFaces, nI = m.nInternalFaces, nB = m.nBndFaces;
    std::vector<int> hOwn(nF), hNei(nI);
    std::vector<double> hCf(3*(size_t)nF), hC(3*(size_t)nC);
    cudaMemcpy(hOwn.data(), m.owner, nF*sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(hNei.data(), m.neighbour, nI*sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(hCf.data(), m.cf, 3*(size_t)nF*sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(hC.data(), m.cellC, 3*(size_t)nC*sizeof(double), cudaMemcpyDeviceToHost);

    std::vector<int> cnt(nC,0), off(nC+1,0), fill, cellFaces;
    for (int f = 0; f < nF; ++f) cnt[hOwn[f]]++;
    for (int f = 0; f < nI; ++f) cnt[hNei[f]]++;
    for (int i = 0; i < nC; ++i) off[i+1] = off[i]+cnt[i];
    fill = off; cellFaces.resize(off[nC]);
    for (int f = 0; f < nF; ++f)
    {
        cellFaces[fill[hOwn[f]]++] = f;
        if (f < nI) cellFaces[fill[hNei[f]]++] = f;
    }

    std::vector<char> wallFace(nB, 0);
    std::vector<int> wallFaces;
    {
        int bi = 0;
        for (const auto& pa : m.patches)
        {
            bool isW = (pa.type == "wall");
            for (int j = 0; j < pa.nFaces; ++j, ++bi)
            {
                wallFace[bi] = isW ? 1 : 0;
                if (isW) wallFaces.push_back(nI + bi);
            }
        }
    }

    const double small = 1e-15, tol = 0.01;
    std::vector<double> fo(3*(size_t)nF, 0.0), fd2(nF, -1e300);
    std::vector<double> co(3*(size_t)nC, 0.0), cd2(nC, -1e300);
    std::vector<char> changedFace(nF, 0), changedCell(nC, 0);
    std::vector<int> changedFaces(wallFaces.begin(), wallFaces.end());
    std::vector<int> changedCells;
    for (int f : wallFaces)
    {
        fd2[f] = 0.0;
        fo[3*f+0]=hCf[3*f+0]; fo[3*f+1]=hCf[3*f+1]; fo[3*f+2]=hCf[3*f+2];
        changedFace[f] = 1;
    }

    auto upd = [&](const double* pt, const double* wo,
                   double* curO, double& curD) -> bool
    {
        double dx = pt[0]-wo[0], dy = pt[1]-wo[1], dz = pt[2]-wo[2];
        double d2 = dx*dx + dy*dy + dz*dz;
        if (curD <= -small)
        {
            curD = d2; curO[0]=wo[0]; curO[1]=wo[1]; curO[2]=wo[2];
            return true;
        }
        double diff = curD - d2;
        if (diff < 0) return false;
        if (diff < small || (curD > small && diff/curD < tol)) return false;
        curD = d2; curO[0]=wo[0]; curO[1]=wo[1]; curO[2]=wo[2];
        return true;
    };

    auto wd_wave0 = std::chrono::steady_clock::now();
    int iter = 0;
    for (; iter < 10000; ++iter)
    {
        for (int f : changedFaces)
        {
            const double* wo = &fo[3*(size_t)f];
            int c0 = hOwn[f];
            if (!(cd2[c0] > -small && co[3*c0]==wo[0] && co[3*c0+1]==wo[1] && co[3*c0+2]==wo[2]))
            {
                if (upd(&hC[3*(size_t)c0], wo, &co[3*(size_t)c0], cd2[c0]))
                    if (!changedCell[c0]) { changedCell[c0]=1; changedCells.push_back(c0); }
            }
            if (f < nI)
            {
                int c1 = hNei[f];
                if (!(cd2[c1] > -small && co[3*c1]==wo[0] && co[3*c1+1]==wo[1] && co[3*c1+2]==wo[2]))
                {
                    if (upd(&hC[3*(size_t)c1], wo, &co[3*(size_t)c1], cd2[c1]))
                        if (!changedCell[c1]) { changedCell[c1]=1; changedCells.push_back(c1); }
                }
            }
            changedFace[f] = 0;
        }
        changedFaces.clear();
        if (changedCells.empty()) break;

        for (int c : changedCells)
        {
            const double* wo = &co[3*(size_t)c];
            for (int k = off[c]; k < off[c+1]; ++k)
            {
                int f = cellFaces[k];
                if (fd2[f] > -small && fo[3*f]==wo[0] && fo[3*f+1]==wo[1] && fo[3*f+2]==wo[2]) continue;
                if (upd(&hCf[3*(size_t)f], wo, &fo[3*(size_t)f], fd2[f]))
                    if (!changedFace[f]) { changedFace[f]=1; changedFaces.push_back(f); }
            }
            changedCell[c] = 0;
        }
        changedCells.clear();
        if (changedFaces.empty()) break;
    }

    if (getenv("WALLDIST_DBG")) { double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-wd_wave0).count(); fprintf(stderr,"[wallDist] wave iters=%d %.3f ms\n", iter, ms); }
    std::vector<double> yC(nC);
    for (int i = 0; i < nC; ++i) yC[i] = cd2[i] >= 0 ? sqrt(cd2[i]) : 0.0;
    std::vector<double> yWall(nB, 0.0);  // 逐 wall face ypatch（OF nearWallDist 口径）
    auto wd_t0 = std::chrono::steady_clock::now();

    // ---- correctBoundaryFaceCells + correctBoundaryPointCells (OF7 cellDistFuncs.C) ----
    {
        const int nPts = m.nPoints;
        const std::vector<double>& pts = meshHostPts();
        const std::vector<std::vector<int>>& fv = meshHostFaces();
        auto dist = [](const double* p, const double* q){ double dx=p[0]-q[0],dy=p[1]-q[1],dz=p[2]-q[2]; return sqrt(dx*dx+dy*dy+dz*dz); };
        auto ptTri = [&](const double* p, const double* a, const double* b, const double* c)->double{
            double ab[3]={b[0]-a[0],b[1]-a[1],b[2]-a[2]};
            double ac[3]={c[0]-a[0],c[1]-a[1],c[2]-a[2]};
            double ap[3]={p[0]-a[0],p[1]-a[1],p[2]-a[2]};
            double d1=ab[0]*ap[0]+ab[1]*ap[1]+ab[2]*ap[2];
            double d2=ac[0]*ap[0]+ac[1]*ap[1]+ac[2]*ap[2];
            if(d1<=0.0 && d2<=0.0) return dist(p,a);
            double bp[3]={p[0]-b[0],p[1]-b[1],p[2]-b[2]};
            double d3=ab[0]*bp[0]+ab[1]*bp[1]+ab[2]*bp[2];
            double d4=ac[0]*bp[0]+ac[1]*bp[1]+ac[2]*bp[2];
            if(d3>=0.0 && d4<=d3) return dist(p,b);
            double vc=d1*d4-d3*d2;
            if(vc<=0.0 && d1>=0.0 && d3<=0.0){ double v=d1/(d1-d3); double q[3]={a[0]+v*ab[0],a[1]+v*ab[1],a[2]+v*ab[2]}; return dist(p,q); }
            double cp[3]={p[0]-c[0],p[1]-c[1],p[2]-c[2]};
            double d5=ab[0]*cp[0]+ab[1]*cp[1]+ab[2]*cp[2];
            double d6=ac[0]*cp[0]+ac[1]*cp[1]+ac[2]*cp[2];
            if(d6>=0.0 && d5<=d6) return dist(p,c);
            double vb=d5*d2-d1*d6;
            if(vb<=0.0 && d2>=0.0 && d6<=0.0){ double w=d2/(d2-d6); double q[3]={a[0]+w*ac[0],a[1]+w*ac[1],a[2]+w*ac[2]}; return dist(p,q); }
            double va=d3*d6-d5*d4;
            if(va<=0.0 && (d4-d3)>=0.0 && (d5-d6)>=0.0){ double w=(d4-d3)/((d4-d3)+(d5-d6)); double q[3]={b[0]+w*(c[0]-b[0]),b[1]+w*(c[1]-b[1]),b[2]+w*(c[2]-b[2])}; return dist(p,q); }
            double den=1.0/(va+vb+vc); double v=vb*den, w=vc*den;
            double q[3]={a[0]+ab[0]*v+ac[0]*w,a[1]+ab[1]*v+ac[1]*w,a[2]+ab[2]*v+ac[2]*w};
            return dist(p,q);
        };
        auto faceNearest = [&](int f, const double* p)->double{
            const std::vector<int>& fvv = fv[f]; int np=(int)fvv.size();
            const double* fc = &hCf[3*(size_t)f];
            double best = 1e300;
            for(int i=0;i<np;++i){
                const double* a=&pts[3*(size_t)fvv[i]];
                const double* b=&pts[3*(size_t)fvv[(i+1)%np]];
                double dd=ptTri(p,a,b,fc);
                if(dd<best) best=dd;
            }
            return best;
        };
        // cell adjacency to points (mesh().pointCells(vertI))
        std::vector<std::vector<int>> pointCells(nPts);
        {
            std::vector<int> mark(nC, -1);
            for(int f=0;f<nF;++f){
                int cs[2] = { hOwn[f], (f<nI) ? hNei[f] : -1 };
                for(int k=0;k<2;++k){
                    int c=cs[k]; if(c<0) continue;
                    for(int v: fv[f]){
                        auto& vc=pointCells[v];
                        if(mark[c] != v){ mark[c]=v; vc.push_back(c); }
                    }
                }
            }
        }
        std::vector<char> visited(nC, 0);
        int bi0 = 0;
        for(const auto& pa: m.patches){
            int start=pa.startFace, nf=pa.nFaces;
            if(pa.type == "wall" && !fv.empty()){
                std::vector<std::vector<int>> pfaces(nPts);
                for(int j=0;j<nf;++j){
                    int f=start+j;
                    for(int v: fv[f]) pfaces[v].push_back(j);
                }
                // correctBoundaryFaceCells: for each wall face, cell owner gets smallestDist
                // to all wall faces sharing any point with it (getPointNeighbours).
                std::vector<int> seen(nf, -1);
                for(int j=0;j<nf;++j){
                    int f=start+j, c=hOwn[f];
                    std::vector<int> nb;
                    for(int v: fv[f])
                        for(int jj: pfaces[v]){
                            if(seen[jj] != j){ seen[jj]=j; nb.push_back(jj); }
                        }
                    double best=1e300;
                    for(int jj: nb){ double dd=faceNearest(start+jj, &hC[3*(size_t)c]); if(dd<best) best=dd; }
                    yC[c]=best; visited[c]=1;
                    yWall[bi0+j]=best;  // 该 face 的 nearWallDist ypatch
                }
                // correctBoundaryPointCells: meshPoints ascending (OF meshPoints order),
                // pointCells not yet in nearestFace -> smallestDist over pointFaces.
                for(int v=0;v<nPts;++v){
                    if(pfaces[v].empty()) continue;
                    for(int c: pointCells[v]){
                        if(visited[c]) continue;
                        double best=1e300;
                        for(int jj: pfaces[v]){ double dd=faceNearest(start+jj, &hC[3*(size_t)c]); if(dd<best) best=dd; }
                        yC[c]=best; visited[c]=1;
                    }
                }
            }
            bi0 += nf;
        }
    }
    if (getenv("WALLDIST_DBG")) { double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-wd_t0).count(); fprintf(stderr,"[wallDist] correction %.3f ms\n", ms); }

    devH2D(yCell, yC.data(), (size_t)nC*sizeof(double));
    if (yBnd)
    {
        std::vector<double> yB(nB);
        for (int bi = 0; bi < nB; ++bi)
            yB[bi] = wallFace[bi] ? 2.220446049250313e-16 : yC[hOwn[nI+bi]];
        devH2D(yBnd, yB.data(), (size_t)nB*sizeof(double));
    }
    if (yWallBnd)
    {
        // 几何静态，yWall 与 yCell 一样只算一次即可复用（poc.cu 传入已算好的 yCell 时会走缓存）。
        static std::vector<double> gYWallCache;
        static bool gYWallCacheReady = false;
        gYWallCache = yWall;
        gYWallCacheReady = true;
        devH2D(yWallBnd, yWall.data(), (size_t)nB*sizeof(double));
    }
    devSync();
    fprintf(stderr, "[wallDist] OF-FaceCellWave iters=%d tol=0.01\n", iter);
}

void turbS2GbyNu(const Mesh& m, const VectorField& U, double* S2, double* GbyNu)
{
    TurbContext* ctx = makeContext(m);
    int* dKind = nullptr; double* dV0 = nullptr;
    buildBndBC(m, U.bc, dKind, dV0);
    cudaMemset(ctx->gradU, 0, 9*m.nCells*sizeof(double));
    kGradVAccum<<<(m.nFaces+255)/256,256>>>(
        m.nInternalFaces, m.nFaces, m.owner, m.neighbour, m.sf, m.weight,
        U.c, U.b, ctx->bndPatch, ctx->bndFaceCell, dKind, dV0, ctx->gradU);
    kScaleGradUVol<<<(m.nCells+255)/256,256>>>(m.nCells, m.vol, ctx->gradU);
    kS2GbyNu<<<(m.nCells+255)/256,256>>>(m.nCells, ctx->gradU, S2, GbyNu);
    devSync();
    devFree(dKind); devFree(dV0);
    freeContext(ctx);
}

void turbBlendFunctions(const Mesh& m, const double* yCell, const ScalarField& k,
                        const ScalarField& omega, const double* S2,
                        const ScalarField& mu, const ScalarField& rho,
                        const double* CDkOmega, double* F1, double* F23)
{
    TurbContext* ctx = makeContext(m);
    kNuNuEff<<<(m.nCells+255)/256,256>>>(m.nCells, rho.c, mu.c, ctx->tmpC1, ctx->nu, nullptr);
    kBlend<<<(m.nCells+255)/256,256>>>(
        m.nCells, g_coeff.betaStar, yCell, k.c, omega.c, S2, ctx->nu, CDkOmega,
        g_coeff.alphaOmega2, g_coeff.F3, F1, F23);
    devSync();
    freeContext(ctx);
}

void turbAlphaEff(const Mesh&, const ScalarField& alpha, const ScalarField& alphat,
                  ScalarField& alphaEff)
{
    kAlphaEff<<<(alphaEff.nCells+255)/256,256>>>(
        alphaEff.nCells, alphaEff.nBnd,
        alpha.c, alphat.c, alphaEff.c, alpha.b, alphat.b, alphaEff.b);
    devSync();
}

void turbAlphat(const Mesh& m, const ScalarField& rho, const ScalarField& nut,
                ScalarField& alphat)
{
    TurbContext* ctx = makeContext(m);
    kAlphat<<<(m.nCells+255)/256,256>>>(
        m.nCells, m.nBndFaces, ctx->wallPatch, ctx->bndPatch, ctx->bndFaceCell,
        rho.c, rho.b, nut.c, nut.b, g_coeff.Prt, g_coeff.alphatPrt,
        alphat.c, alphat.b);
    devSync();
    freeContext(ctx);
}

void turbCorrectNut(const Mesh& m, const ScalarField& k, const ScalarField& omega,
                    const double* S2, const double* F23, const ScalarField& rho,
                    const ScalarField& mu, ScalarField& nut)
{
    TurbContext* ctx = makeContext(m);
    kNuNuEff<<<(m.nCells+255)/256,256>>>(m.nCells, rho.c, mu.c, ctx->tmpC1, ctx->nu, nullptr);
    kCorrectNut<<<(m.nCells+255)/256,256>>>(
        m.nCells, g_coeff.a1, g_coeff.b1, k.c, omega.c, S2, F23, nut.c);
    // 上下文无 yCell 输入：壁面 nut 边界按零梯度近似（=邻接单元）；
    // turbCorrect() 流程内由 kNutWall 用 ctx->yCell 精确更新。
    devSync();
    freeContext(ctx);
}

void turbWilcoxNut(const Mesh& m, const ScalarField& k, const ScalarField& omega,
                   const VectorField& U, double Clim, double betaStar, ScalarField& nut)
{
    TurbContext* ctx = makeContext(m);
    int* dKind = nullptr; double* dV0 = nullptr;
    buildBndBC(m, U.bc, dKind, dV0);
    cudaMemset(ctx->gradU, 0, 9*m.nCells*sizeof(double));
    kGradVAccum<<<(m.nFaces+255)/256,256>>>(
        m.nInternalFaces, m.nFaces, m.owner, m.neighbour, m.sf, m.weight,
        U.c, U.b, ctx->bndPatch, ctx->bndFaceCell, dKind, dV0, ctx->gradU);
    kScaleGradUVol<<<(m.nCells+255)/256,256>>>(m.nCells, m.vol, ctx->gradU);
    kWilcoxNut<<<(m.nCells+255)/256,256>>>(m.nCells, Clim, betaStar, ctx->gradU, k.c, omega.c, nut.c);
    devSync();
    devFree(dKind); devFree(dV0);
    freeContext(ctx);
}

// ===========================================================================
// 附加 kernel：源项 susp / 动量应力
// ===========================================================================
namespace {

__global__ void kSuspDivU(const int nC, const double* rho, const double* gamma,
                         const double* divU, bool withGamma, double* out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    out[i] = (2.0/3.0)*rho[i]*(withGamma ? gamma[i] : 1.0)*divU[i];
}

__global__ void kSuspBetaOmega(const int nC, const double* rho, const double* beta,
                               const double* omega, double* out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    out[i] = rho[i]*beta[i]*omega[i];
}

__global__ void kSuspCD(const int nC, const double* rho, const double* F1,
                        const double* CDkOmega, const double* omega, double* out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    out[i] = rho[i]*(F1[i]-1.0)*CDkOmega[i]/omega[i];
}

// gamma 扩散率单元值：rho*(alpha*nut + nu)
__global__ void kGammaCell(const int nC, const double* rho, const double* alpha,
                          const double* nut, const double* nu, double* out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    out[i] = rho[i]*(alpha[i]*nut[i] + nu[i]);
}

// Sp(rho betaStar omega, k)
__global__ void kBetaStarOmega(const int nC, const double* rho, const double betaStar,
                               const double* omega, double* out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    out[i] = rho[i]*betaStar*omega[i];
}

// muEffCell = mu + rho*nut（dynamic）
__global__ void kMuEffCell(const int nC, const double* mu, const double* rho,
                           const double* nut, double* muEff)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    muEff[i] = mu[i] + rho[i]*nut[i];
}

// dev2(T(gradU))：T_rc = g[3c+r]；dev2 = T - 2/3 tr(T) δ；stress = muEff*dev2T
__global__ void kStressCell(const int nC, const double* muEff, const double* gradU,
                           double* stress)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nC) return;
    const double* g = gradU + 9*i;
    double trT = g[0] + g[4] + g[8];
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
        {
            double Trc = g[3*c+r];  // T_rc = dU_c/dx_r
            double dev2 = Trc - (r==c ? (2.0/3.0)*trT : 0.0);
            stress[9*i+3*r+c] = muEff[i]*dev2;
        }
}

// 面应力线性插值（9 分量）
__global__ void kStressFace(const int nI, const int nF,
                            const int* owner, const int* neighbour,
                            const double* weight, const int* bndFaceCell,
                            const double* stressC, double* stressF)
{
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= nF) return;
    if (f < nI)
    {
        int O = owner[f], N = neighbour[f];
        double w = weight[f];
        for (int k = 0; k < 9; ++k)
            stressF[9*f+k] = w*stressC[9*O+k] + (1.0-w)*stressC[9*N+k];
    }
    else
    {
        int bi = f - nI;
        int O = bndFaceCell[bi];
        for (int k = 0; k < 9; ++k) stressF[9*f+k] = stressC[9*O+k];
    }
}

// 显式应力散度：flux_r = Σ_c sf_c stress_{r,c}；source[O] -= flux_r；source[N] += flux_r
__global__ void kDivStress(const int nI, const int nF,
                          const int* owner, const int* neighbour,
                          const double* sf, const double* stressF, double* source3)
{
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= nF) return;
    double sx = sf[3*f+0], sy = sf[3*f+1], sz = sf[3*f+2];
    double flux[3];
    for (int r = 0; r < 3; ++r)
        flux[r] = sx*stressF[9*f+3*r+0] + sy*stressF[9*f+3*r+1] + sz*stressF[9*f+3*r+2];
    if (f < nI)
    {
        int O = owner[f], N = neighbour[f];
        for (int r = 0; r < 3; ++r)
        {
            atomicAdd(&source3[3*O+r], -flux[r]);
            atomicAdd(&source3[3*N+r],  flux[r]);
        }
    }
}

// 向量 laplacian（muEff, U）：逐分量隐式正交 + 非正交源
__global__ void kLapCorrV(
    const int nI, const int nF,
    const int* owner, const int* neighbour,
    const double* magSf, const double* deltaCoeff, const double* corr,
    const double* muEffF, const double* gradU,
    const int* bndFaceCell, const double* bndDeltaCoeff, const double* bndCorr,
    double* diag, double* upper, double* lower, double* source3)
{
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= nF) return;
    double g = muEffF[f];
    if (f < nI)
    {
        int O = owner[f], N = neighbour[f];
        double off = -g*magSf[f]*deltaCoeff[f];
        upper[f] += off; lower[f] += off;   // accumulate with implicit convection coeffs
        atomicAdd(&diag[O], -off); atomicAdd(&diag[N], -off);
        double cx = corr[3*f+0], cy = corr[3*f+1], cz = corr[3*f+2];
        for (int r = 0; r < 3; ++r)
        {
            atomicAdd(&source3[3*O+r], g*(cx*gradU[9*O+3*r+0]+cy*gradU[9*O+3*r+1]+cz*gradU[9*O+3*r+2]));
            atomicAdd(&source3[3*N+r],-g*(cx*gradU[9*N+3*r+0]+cy*gradU[9*N+3*r+1]+cz*gradU[9*N+3*r+2]));
        }
    }
    else
    {
        int bi = f - nI;
        int O = bndFaceCell[bi];
        atomicAdd(&diag[O], g*magSf[f]*bndDeltaCoeff[bi]);
        double cx = bndCorr[3*bi+0], cy = bndCorr[3*bi+1], cz = bndCorr[3*bi+2];
        for (int r = 0; r < 3; ++r)
            atomicAdd(&source3[3*O+r], g*(cx*gradU[9*O+3*r+0]+cy*gradU[9*O+3*r+1]+cz*gradU[9*O+3*r+2]));
    }
}

}  // namespace

// ===========================================================================
// 动量方程湍流应力：divDevRhoReff(U)
// ===========================================================================
void addDivDevRhoReff(const Mesh& m, const ScalarField& rho, const ScalarField& mu,
                      const ScalarField& nut, const VectorField& U,
                      LduVectorMatrix& UEqn)
{
    TurbContext* ctx = makeContext(m);
    int* dKind = nullptr; double* dV0 = nullptr;
    buildBndBC(m, U.bc, dKind, dV0);

    // gradU
    cudaMemset(ctx->gradU, 0, 9*m.nCells*sizeof(double));
    kGradVAccum<<<(m.nFaces+255)/256,256>>>(
        m.nInternalFaces, m.nFaces, m.owner, m.neighbour, m.sf, m.weight,
        U.c, U.b, ctx->bndPatch, ctx->bndFaceCell, dKind, dV0, ctx->gradU);
    kScaleGradUVol<<<(m.nCells+255)/256,256>>>(m.nCells, m.vol, ctx->gradU);

    // muEff 单元 + 面
    kMuEffCell<<<(m.nCells+255)/256,256>>>(m.nCells, mu.c, rho.c, nut.c, ctx->tmpC1);
    kFaceInterpolate<<<(m.nFaces+255)/256,256>>>(
        m.nInternalFaces, m.nFaces, m.owner, m.neighbour, m.weight,
        ctx->bndFaceCell, ctx->tmpC1, ctx->faceGamma);

    // 隐式 laplacian(muEff, U)
    kLapCorrV<<<(m.nFaces+255)/256,256>>>(
        m.nInternalFaces, m.nFaces, m.owner, m.neighbour,
        m.magSf, m.nonOrthDeltaCoeff, m.corr, ctx->faceGamma, ctx->gradU,
        ctx->bndFaceCell, ctx->bndDeltaCoeff, ctx->bndCorr,
        UEqn.diag, UEqn.upper, UEqn.lower, UEqn.source);

    // 显式 dev2(T(gradU)) 应力散度
    kStressCell<<<(m.nCells+255)/256,256>>>(m.nCells, ctx->tmpC1, ctx->gradU, ctx->tmpC2);
    kStressFace<<<(m.nFaces+255)/256,256>>>(
        m.nInternalFaces, m.nFaces, m.owner, m.neighbour, m.weight,
        ctx->bndFaceCell, ctx->tmpC2, ctx->stressF);
    kDivStress<<<(m.nFaces+255)/256,256>>>(
        m.nInternalFaces, m.nFaces, m.owner, m.neighbour, m.sf, ctx->stressF, UEqn.source);

    devSync();
    devFree(dKind); devFree(dV0);
    freeContext(ctx);
}

// ===========================================================================
// 全流程 turbulence->correct() 等价链路
// ===========================================================================
void turbCorrect(TurbContext* ctx, const TurbInputs& in, TurbIO& io)
{
    const Mesh& m = *ctx->m;
    TurbCoeffs& C = ctx->coeff;
    static int turbCallIdx = 0;
    const int curTurbCall = turbCallIdx++;
    const double* rho = in.rho->c;
    const double* rhoOld = in.rhoOld ? in.rhoOld->c : rho;
    const double* mu  = in.mu->c;
    const double* phi = in.phi->f;
    double* k = io.k->c;
    double* omega = io.omega->c;
    double* nut = io.nut->c;

    // 实验口径：逐面法向投影 y=1/dc（默认关闭；默认仍用单元壁面距离 yCell）。
    // 注意：同一 cell 多面同 patch 时 OF nearWallDist 取该 patch 级最近距离，
    // 逐面 1/dc 代理会让 3607 这类同 patch 双面膜格变差，仅作诊断对照。
    const int faceY = getenv("TURB_WALL_FACE") ? 1 : 0;
    const char* wdbg = getenv("TURB_WALL_DBG");
    const bool doWallDbg = wdbg != nullptr;

    // ---- y（壁面距离）----
    if (in.yCell)
    {
        cudaMemcpy(ctx->yCell, in.yCell, m.nCells*sizeof(double), cudaMemcpyDeviceToDevice);
        // 传入了预计算的 yCell 时不会走上面的 wallDistY；面级 ypatch 仍须补算一次。
        if (ctx->yWallB)
        {
            static std::vector<double> gYW;
            static bool ready = false;
            if (!ready)
            {
                wallDistY(m, ctx->yCell, nullptr, ctx->yWallB);
                std::vector<double> tmp(m.nBndFaces);
                devD2H(tmp.data(), ctx->yWallB, tmp.size()*sizeof(double));
                gYW.swap(tmp);
                ready = true;
            }
            else devH2D(ctx->yWallB, gYW.data(), gYW.size()*sizeof(double));
        }
    }
    else
        wallDistY(m, ctx->yCell, nullptr, ctx->yWallB);

    // ---- gradU -> S2 / GbyNu ----
    double t0 = devNowMs();
    int* dKindO = nullptr; double* dV0O = nullptr;
    buildBndBC(m, in.U->bc, dKindO, dV0O);
    cudaMemset(ctx->gradU, 0, 9*m.nCells*sizeof(double));
    kGradVAccum<<<(m.nFaces+255)/256,256>>>(
        m.nInternalFaces, m.nFaces, m.owner, m.neighbour, m.sf, m.weight,
        in.U->c, in.U->b, ctx->bndPatch, ctx->bndFaceCell, dKindO, dV0O, ctx->gradU);
    kScaleGradUVol<<<(m.nCells+255)/256,256>>>(m.nCells, m.vol, ctx->gradU);
    kS2GbyNu<<<(m.nCells+255)/256,256>>>(m.nCells, ctx->gradU, ctx->S2, ctx->GbyNu);
    devSync();
    ctx->timing.gradU = devNowMs()-t0;

    // ---- nu, G ----
    t0 = devNowMs();
    kNuNuEff<<<(m.nCells+255)/256,256>>>(m.nCells, rho, mu, nut, ctx->nu, nullptr);
    kProdG<<<(m.nCells+255)/256,256>>>(m.nCells, nut, ctx->GbyNu, ctx->G);
    devSync();

    // ---- omega 壁面函数 ----
    t0 = devNowMs();
    cudaMemset(ctx->wallCnt, 0, m.nCells*sizeof(int));
    cudaMemset(ctx->omegaWall0, 0, m.nCells*sizeof(double));
    cudaMemset(ctx->G0, 0, m.nCells*sizeof(double));
    kWallCount<<<(m.nBndFaces+255)/256,256>>>(
        m.nBndFaces, ctx->wallPatch, ctx->bndPatch, ctx->bndFaceCell, ctx->wallCnt);
    kOmegaWallAccum<<<(m.nBndFaces+255)/256,256>>>(
        m.nBndFaces, ctx->wallPatch, ctx->bndPatch, ctx->bndFaceCell,
        ctx->yWallB, k, in.mu->b, in.rho->b, ctx->bndDeltaCoeff, faceY,
        in.U->c, in.U->b, ctx->bndDeltaCoeff,
        C.wfKappa, C.wfE, C.wfCmu, C.omegaBeta1, ctx->G, ctx->wallCnt,
        ctx->omegaWall0, ctx->G0, ctx->wallDbgOmW);
    kOmegaWallApply<<<(m.nCells+255)/256,256>>>(
        m.nCells, ctx->wallCnt, ctx->omegaWall0, ctx->G0, omega, ctx->G);
    kOmegaWallFace<<<(m.nBndFaces+255)/256,256>>>(
        m.nBndFaces, ctx->wallPatch, ctx->bndPatch, ctx->bndFaceCell, omega, io.omega->b);
    devSync();

    // ---- optional probe dump: wall snapshot after wallFunction (first outer) ----
    if (getenv("TURB_DUMP_CTX") && curTurbCall == 0)
    {
        const char* dd = getenv("TURB_DUMP_CTX");
        std::string dir(dd);
        auto pd = [&](const char* nm, const double* dev, size_t n) {
            std::vector<double> h(n); devD2H(h.data(), dev, n*sizeof(double));
            FILE* fp = fopen((dir + "/" + nm + ".bin").c_str(), "wb");
            if (fp) { fwrite(h.data(), sizeof(double), n, fp); fclose(fp); }
        };
        pd("wall_ypatch", ctx->yWallB, m.nBndFaces);
        {
            std::vector<double> hmu(m.nBndFaces), hrho(m.nBndFaces), hnu(m.nBndFaces);
            devD2H(hmu.data(), in.mu->b, m.nBndFaces*sizeof(double));
            devD2H(hrho.data(), in.rho->b, m.nBndFaces*sizeof(double));
            for (int i = 0; i < m.nBndFaces; ++i) hnu[i] = hmu[i]/hrho[i];
            FILE* fp = fopen((dir + "/wall_nuw.bin").c_str(), "wb");
            if (fp) { fwrite(hnu.data(), sizeof(double), hnu.size(), fp); fclose(fp); }
        }
        pd("wall_k", k, m.nCells);
        pd("wall_kb", io.k->b, m.nBndFaces);
        pd("wall_omega", omega, m.nCells);
        pd("wall_omegab", io.omega->b, m.nBndFaces);
        pd("wall_nutb", io.nut->b, m.nBndFaces);
        pd("mid_G_wf", ctx->G, m.nCells);
        pd("mid_G0", ctx->G0, m.nCells);
        pd("mid_omegaWall0", ctx->omegaWall0, m.nCells);
        {
            std::vector<int> hwc(m.nCells);
            cudaMemcpy(hwc.data(), ctx->wallCnt, m.nCells*sizeof(int), cudaMemcpyDeviceToHost);
            FILE* fp = fopen((dir + "/wall_Cnt.bin").c_str(), "wb");
            if (fp) { fwrite(hwc.data(), sizeof(int), hwc.size(), fp); fclose(fp); }
        }
    }
    if (getenv("TURB_DBG"))
    {
        static int dbgCall = 0; ++dbgCall;
        int c = 2198;
        double hk,hnu,hy,hg0,homw,hG,hOm; int hwc;
        cudaMemcpy(&hk,k+c,sizeof(double),cudaMemcpyDeviceToHost);
        cudaMemcpy(&hnu,ctx->nu+c,sizeof(double),cudaMemcpyDeviceToHost);
        cudaMemcpy(&hy,ctx->yCell+c,sizeof(double),cudaMemcpyDeviceToHost);
        cudaMemcpy(&hg0,ctx->G0+c,sizeof(double),cudaMemcpyDeviceToHost);
        cudaMemcpy(&homw,ctx->omegaWall0+c,sizeof(double),cudaMemcpyDeviceToHost);
        cudaMemcpy(&hG,ctx->G+c,sizeof(double),cudaMemcpyDeviceToHost);
        cudaMemcpy(&hOm,omega+c,sizeof(double),cudaMemcpyDeviceToHost);
        cudaMemcpy(&hwc,ctx->wallCnt+c,sizeof(int),cudaMemcpyDeviceToHost);
        fprintf(stderr, "[turbWallDbg] call=%d c=%d wallCnt=%d k=%.4e nu=%.4e y=%.4e G0=%.4e omW=%.4e G=%.4e om=%.4e\n",
                dbgCall,c,hwc,hk,hnu,hy,hg0,homw,hG,hOm);
    }
    ctx->timing.wallOmega = devNowMs()-t0;

    // ---- gradK / gradOmega / CDkOmega ----
    t0 = devNowMs();
    cudaMemset(ctx->gradK, 0, 3*m.nCells*sizeof(double));
    cudaMemset(ctx->gradOmega, 0, 3*m.nCells*sizeof(double));
    int* dKindK = nullptr; double* dV0K = nullptr;
    int* dKindW = nullptr; double* dV0W = nullptr;
    buildBndBC(m, io.k->bc, dKindK, dV0K);
    buildBndBC(m, io.omega->bc, dKindW, dV0W);
    kGradSAccum<<<(m.nFaces+255)/256,256>>>(
        m.nInternalFaces, m.nFaces, m.owner, m.neighbour, m.sf, m.weight,
        k, io.k->b, ctx->bndPatch, ctx->bndFaceCell, dKindK, dV0K, phi, ctx->gradK);
    kGradSAccum<<<(m.nFaces+255)/256,256>>>(
        m.nInternalFaces, m.nFaces, m.owner, m.neighbour, m.sf, m.weight,
        omega, io.omega->b, ctx->bndPatch, ctx->bndFaceCell, dKindW, dV0W, phi, ctx->gradOmega);
    kScaleGradSVol<<<(m.nCells+255)/256,256>>>(m.nCells, m.vol, ctx->gradK);
    kScaleGradSVol<<<(m.nCells+255)/256,256>>>(m.nCells, m.vol, ctx->gradOmega);
    // OF7 fvSchemes: grad default Gauss linear (UNLIMITED) is used by CDkOmega,
    // F1/F23 and corrected laplacian non-orthogonal correction.  Only the named
    // limitedGauss (cellLimited Gauss linear 1) used by div(phi,k/omega)
    // linearUpwind needs the minmod-limited gradient -> keep separate copies.
    cudaMemcpy(ctx->gradKlim, ctx->gradK, 3*m.nCells*sizeof(double), cudaMemcpyDeviceToDevice);
    cudaMemcpy(ctx->gradOlim, ctx->gradOmega, 3*m.nCells*sizeof(double), cudaMemcpyDeviceToDevice);
    kLimInit<<<(m.nCells+255)/256,256>>>(m.nCells, k, ctx->gmaxK, ctx->gminK, ctx->limK);
    kLimMaxMinI<<<(m.nInternalFaces+255)/256,256>>>(m.nInternalFaces, m.owner, m.neighbour, k, ctx->gmaxK, ctx->gminK);
    kLimMaxMinB<<<(m.nBndFaces+255)/256,256>>>(m.nBndFaces, ctx->bndFaceCell, io.k->b, ctx->gmaxK, ctx->gminK);
    kLimFaceI<<<(m.nInternalFaces+255)/256,256>>>(m.nInternalFaces, m.owner, m.neighbour, m.cf, m.cellC, k, ctx->gmaxK, ctx->gminK, ctx->gradK, ctx->limK);
    kLimFaceB<<<(m.nBndFaces+255)/256,256>>>(m.nBndFaces, m.nInternalFaces, ctx->bndFaceCell, m.cf, m.cellC, k, ctx->gmaxK, ctx->gminK, ctx->gradK, ctx->limK);
    kLimScale<<<(m.nCells+255)/256,256>>>(m.nCells, ctx->limK, ctx->gradKlim);
    kLimInit<<<(m.nCells+255)/256,256>>>(m.nCells, omega, ctx->gmaxO, ctx->gminO, ctx->limO);
    kLimMaxMinI<<<(m.nInternalFaces+255)/256,256>>>(m.nInternalFaces, m.owner, m.neighbour, omega, ctx->gmaxO, ctx->gminO);
    kLimMaxMinB<<<(m.nBndFaces+255)/256,256>>>(m.nBndFaces, ctx->bndFaceCell, io.omega->b, ctx->gmaxO, ctx->gminO);
    kLimFaceI<<<(m.nInternalFaces+255)/256,256>>>(m.nInternalFaces, m.owner, m.neighbour, m.cf, m.cellC, omega, ctx->gmaxO, ctx->gminO, ctx->gradOmega, ctx->limO);
    kLimFaceB<<<(m.nBndFaces+255)/256,256>>>(m.nBndFaces, m.nInternalFaces, ctx->bndFaceCell, m.cf, m.cellC, omega, ctx->gmaxO, ctx->gminO, ctx->gradOmega, ctx->limO);
    kLimScale<<<(m.nCells+255)/256,256>>>(m.nCells, ctx->limO, ctx->gradOlim);
    kCDkOmega<<<(m.nCells+255)/256,256>>>(m.nCells, C.alphaOmega2, ctx->gradK, ctx->gradOmega, omega, ctx->CDkOmega);
    devSync();

    // ---- F1 / F23 + 混合系数 ----
    kBlend<<<(m.nCells+255)/256,256>>>(
        m.nCells, C.betaStar, ctx->yCell, k, omega, ctx->S2, ctx->nu, ctx->CDkOmega,
        C.alphaOmega2, C.F3, ctx->F1, ctx->F23);
    kMixCoeffs<<<(m.nCells+255)/256,256>>>(
        m.nCells, ctx->F1, C.alphaK1, C.alphaK2, C.alphaOmega1, C.alphaOmega2,
        C.gamma1, C.gamma2, C.beta1, C.beta2,
        ctx->alphaK, ctx->alphaOmega, ctx->gamma, ctx->beta);
    devSync();
    ctx->timing.blend = devNowMs()-t0;

    // ---- divU ----
    cudaMemset(ctx->divU, 0, m.nCells*sizeof(double));
    kDivUAccum<<<(m.nFaces+255)/256,256>>>(
        m.nInternalFaces, m.nFaces, m.owner, m.neighbour, phi, ctx->bndFaceCell, ctx->divU);
    kScaleVol1<<<(m.nCells+255)/256,256>>>(m.nCells, m.vol, ctx->divU);
    devSync();

    // ============ omega 方程 ============
    t0 = devNowMs();
    static bool stageDoneO = false;
    const char* sd = getenv("TURB_STAGE");
    const bool doStage = (sd && !stageDoneO);
    std::string sdir = doStage ? std::string(sd) : std::string();
    auto dstage = [&](const char* nm, const double* dg, const double* sr) {
        if (!doStage) return;
        auto wr = [&](const char* a, const double* dev) {
            std::vector<double> h(m.nCells); devD2H(h.data(), dev, m.nCells*sizeof(double));
            FILE* fp = fopen((sdir + "/" + nm + "_" + a + ".bin").c_str(), "wb");
            if (fp) { fwrite(h.data(), sizeof(double), m.nCells, fp); fclose(fp); }
        };
        wr("diag", dg); wr("src", sr);
    };
    kZeroMat<<<((std::max(m.nCells, m.nInternalFaces)+255)/256),256>>>(m.nCells, m.nInternalFaces,
        ctx->om.diag, ctx->om.upper, ctx->om.lower, ctx->om.source);
    cudaMemset(ctx->bndDiagOm, 0, m.nCells*sizeof(double));
    cudaMemset(ctx->bndSrcOm,  0, m.nCells*sizeof(double));
    kDdt<<<(m.nCells+255)/256,256>>>(m.nCells, m.vol, rho, rhoOld, in.dt, omega,
        ctx->om.diag, ctx->om.source);

    dstage("01_ddt", ctx->om.diag, ctx->om.source);
    kDivLU<<<(m.nFaces+255)/256,256>>>(
        m.nInternalFaces, m.nFaces, m.owner, m.neighbour, m.cf, m.cellC, m.weight,
        phi, omega, io.omega->b, ctx->gradOlim,
        ctx->bndPatch, ctx->bndFaceCell, dKindW, dV0W,
        ctx->wallPatch, 1,
        ctx->om.diag, ctx->om.upper, ctx->om.lower, ctx->om.source,
        ctx->bndDiagOm, ctx->bndSrcOm);
    dstage("02_div", ctx->om.diag, ctx->om.source);

    // gammaF = rho*(alphaOmega*nut + nu)
    kGammaCell<<<(m.nCells+255)/256,256>>>(
        m.nCells, rho, ctx->alphaOmega, nut, ctx->nu, ctx->tmpC1);
    kFaceInterpolate<<<(m.nFaces+255)/256,256>>>(
        m.nInternalFaces, m.nFaces, m.owner, m.neighbour, m.weight,
        ctx->bndFaceCell, ctx->tmpC1, ctx->faceGamma);
    kGammaBnd<<<(m.nBndFaces+255)/256,256>>>(
        m.nBndFaces, ctx->bndFaceCell, ctx->alphaOmega,
        in.rho->b, in.mu->b, io.nut->b, ctx->faceGamma + m.nInternalFaces);
    kLapCorr<<<(m.nFaces+255)/256,256>>>(
        m.nInternalFaces, m.nFaces, m.owner, m.neighbour,
        m.magSf, m.nonOrthDeltaCoeff, m.weight, m.corr, ctx->faceGamma, ctx->gradOmega,
        ctx->bndPatch, ctx->bndFaceCell, dKindW, dV0W, io.omega->b, phi,
        ctx->wallPatch, ctx->bndDeltaCoeff, ctx->bndCorr, 1,
        ctx->om.diag, ctx->om.upper, ctx->om.lower, ctx->om.source,
        ctx->bndDiagOm, ctx->bndSrcOm);
    dstage("03_lap", ctx->om.diag, ctx->om.source);

    kOmegaProd<<<(m.nCells+255)/256,256>>>(
        m.nCells, m.vol, rho, ctx->gamma, ctx->GbyNu,
        C.c1, C.a1, C.betaStar, omega, C.b1, ctx->F23, ctx->S2, ctx->om.source);
    dstage("04_prod", ctx->om.diag, ctx->om.source);

    kSuspDivU<<<(m.nCells+255)/256,256>>>(m.nCells, rho, ctx->gamma, ctx->divU, true, ctx->susp);
    kSuSp<<<(m.nCells+255)/256,256>>>(m.nCells, m.vol, ctx->susp, omega, ctx->om.diag, ctx->om.source);
    dstage("05_suspDivU", ctx->om.diag, ctx->om.source);
    kSuspBetaOmega<<<(m.nCells+255)/256,256>>>(m.nCells, rho, ctx->beta, omega, ctx->susp);
    kSp<<<(m.nCells+255)/256,256>>>(m.nCells, m.vol, ctx->susp, ctx->om.diag);
    dstage("06_spBeta", ctx->om.diag, ctx->om.source);
    kSuspCD<<<(m.nCells+255)/256,256>>>(m.nCells, rho, ctx->F1, ctx->CDkOmega, omega, ctx->susp);
    kSuSp<<<(m.nCells+255)/256,256>>>(m.nCells, m.vol, ctx->susp, omega, ctx->om.diag, ctx->om.source);
    dstage("07_suspCD", ctx->om.diag, ctx->om.source);

    kOmegaPinOff<<<(m.nInternalFaces+255)/256,256>>>(
        m.nInternalFaces, m.owner, m.neighbour, ctx->wallCnt, omega,
        ctx->om.upper, ctx->om.lower, ctx->om.source);
    kOmegaPinRow<<<(m.nCells+255)/256,256>>>(
        m.nCells, ctx->wallCnt, omega, ctx->om.diag, ctx->om.source);
    devSync();
    dstage("08_pin", ctx->om.diag, ctx->om.source);
    if (doStage) stageDoneO = true;
    if (const char* dd = getenv("TURB_DUMP_CTX"))
    {
        static bool dumpedCtx = false;
        if (!dumpedCtx)
        {
            dumpedCtx = true;
            std::string dir(dd);
            auto dump = [&](const char* nm, const double* dev, size_t n) {
                std::vector<double> h(n); devD2H(h.data(), dev, n*sizeof(double));
                FILE* fp = fopen((dir + "/" + nm + ".bin").c_str(), "wb");
                if (fp) { fwrite(h.data(), sizeof(double), n, fp); fclose(fp); }
            };
            auto dumpI = [&](const char* nm, const int* dev, size_t n) {
                std::vector<int> h(n); devD2H(h.data(), dev, n*sizeof(int));
                FILE* fp = fopen((dir + "/" + nm + ".bin").c_str(), "wb");
                if (fp) { fwrite(h.data(), sizeof(int), n, fp); fclose(fp); }
            };
            dump("c_gradU", ctx->gradU, 9*m.nCells);
            dump("c_gradK", ctx->gradK, 3*m.nCells);
            dump("c_gradOm", ctx->gradOmega, 3*m.nCells);
            dump("c_S2", ctx->S2, m.nCells);
            dump("c_GbyNu", ctx->GbyNu, m.nCells);
            dump("c_G", ctx->G, m.nCells);
            dump("c_CDk", ctx->CDkOmega, m.nCells);
            dump("c_F1", ctx->F1, m.nCells);
            dump("c_F23", ctx->F23, m.nCells);
            dump("c_divU", ctx->divU, m.nCells);
            dump("c_alphaK", ctx->alphaK, m.nCells);
            dump("c_alphaOm", ctx->alphaOmega, m.nCells);
            dump("c_gamma", ctx->gamma, m.nCells);
            dump("c_beta", ctx->beta, m.nCells);
            dump("c_nu", ctx->nu, m.nCells);
            dump("c_rho", rho, m.nCells);
            dump("c_mu", mu, m.nCells);
            dump("c_nut", nut, m.nCells);
            dump("c_om", omega, m.nCells);
            dump("c_k", k, m.nCells);
            dump("c_faceGamma", ctx->faceGamma, m.nFaces);
            dump("c_phi", phi, m.nFaces);
            // 未折叠口径：扣除账本记录的边界对角/源项贡献（同 solveSymGS dump）
            auto dumpUnfolded = [&](const char* nm, const double* devD, const double* devS,
                                    const double* bndD, const double* bndS) {
                std::vector<double> hd(m.nCells), hs(m.nCells), hbd(m.nCells, 0.0), hbs(m.nCells, 0.0);
                devD2H(hd.data(), devD, m.nCells*sizeof(double));
                devD2H(hs.data(), devS, m.nCells*sizeof(double));
                if (bndD) devD2H(hbd.data(), bndD, m.nCells*sizeof(double));
                if (bndS) devD2H(hbs.data(), bndS, m.nCells*sizeof(double));
                std::vector<double> hdu(m.nCells), hsu(m.nCells);
                for (int i = 0; i < m.nCells; ++i) { hdu[i] = hd[i]-hbd[i]; hsu[i] = hs[i]-hbs[i]; }
                auto w = [&](const char* xn, const std::vector<double>& h) {
                    FILE* fp = fopen((dir + "/" + xn + ".bin").c_str(), "wb");
                    if (fp) { fwrite(h.data(), sizeof(double), h.size(), fp); fclose(fp); }
                };
                w(nm, hdu);
                w((std::string(nm) + "_src").c_str(), hsu);
                w((std::string(nm) + "_foldDiag").c_str(), hd);
                w((std::string(nm) + "_foldSource").c_str(), hs);
            };
            dumpUnfolded("c_omDiag", ctx->om.diag, ctx->om.source, ctx->bndDiagOm, ctx->bndSrcOm);
            dumpUnfolded("c_kmDiag", ctx->km.diag, ctx->km.source, ctx->bndDiagKm, ctx->bndSrcKm);
            // 面级 LDU 系数（omega 方程已装配；km 矩阵在 k 方程装配后另存）
            dump("c_omUpper", ctx->om.upper, m.nInternalFaces);
            dump("c_omLower", ctx->om.lower, m.nInternalFaces);
            dump("b_k", io.k->b, m.nBndFaces);
            dump("b_om", io.omega->b, m.nBndFaces);
            dump("b_nut", io.nut->b, m.nBndFaces);
            dumpI("c_wallCnt", ctx->wallCnt, m.nCells);
            dump("c_Uc", in.U->c, 3*m.nCells);
            if (in.U->b) dump("c_Ub", in.U->b, 3*m.nBndFaces);
            dump("g_magSf", m.magSf, m.nFaces);
            dump("g_deltaCoeff", m.deltaCoeff, m.nInternalFaces);
            dump("g_corr", m.corr, 3*m.nInternalFaces);
            dump("g_weight", m.weight, m.nInternalFaces);
            dump("g_cf", m.cf, 3*m.nFaces);
            dump("g_cellC", m.cellC, 3*m.nCells);
            dump("g_sf", m.sf, 3*m.nFaces);
            dumpI("b_bndPatch", ctx->bndPatch, m.nBndFaces);
            dumpI("b_bndFaceCell", ctx->bndFaceCell, m.nBndFaces);
            dump("b_bndCorr", ctx->bndCorr, 3*m.nBndFaces);
            dump("b_bndDeltaCoeff", ctx->bndDeltaCoeff, m.nBndFaces);
            dumpI("b_kindW", dKindW, m.nBndFaces);
            dump("b_v0W", dV0W, m.nBndFaces);
            dumpI("b_wallPatch", ctx->wallPatch, ctx->nPatches);
        }
    }
    ctx->timing.omegaAssemble = devNowMs()-t0;

    t0 = devNowMs();
    SolveInfo infoO;
    // under-relaxation (OF kOmegaSST usually runs with relaxation; keeps multi-outer stable)
    std::vector<double> omOld(m.nCells);
    devD2H(omOld.data(), omega, m.nCells*sizeof(double));
    solveSymGS(m, ctx->addr, ctx->om, omega, in.ctrlOmega, infoO,
               "om", ctx->bndDiagOm, ctx->bndSrcOm);
    {
        std::vector<double> omNew(m.nCells);
        devD2H(omNew.data(), omega, m.nCells*sizeof(double));
        const char* rl = getenv("TURB_RELAX");
        const double a = rl ? atof(rl) : 1.0;   // fvSolution 无 k/omega relaxation -> relax no-op
        const bool bad = !(infoO.finalRes == infoO.finalRes) || infoO.finalRes > infoO.initRes;
        if (a < 1.0 - 1e-12)
            for (int i = 0; i < m.nCells; ++i)
                omNew[i] = bad ? omOld[i] : (1.0-a)*omOld[i] + a*omNew[i];
        else if (bad)
            omNew = omOld;
        devH2D(omega, omNew.data(), m.nCells*sizeof(double));
        if (bad) { infoO.iters = 0; infoO.finalRes = infoO.initRes; }
    }
    kBound<<<(m.nCells+255)/256,256>>>(m.nCells, C.omegaMin, omega);
    ctx->timing.omegaSolve = devNowMs()-t0;

    // ============ k 方程 ============
    t0 = devNowMs();
    static bool stageDoneK = false;
    const bool doStageK = (sd && !stageDoneK);
    std::string sdirK = doStageK ? std::string(sd) : std::string();
    auto dstageK = [&](const char* nm, const double* dg, const double* sr) {
        if (!doStageK) return;
        auto wr = [&](const char* a, const double* dev) {
            std::vector<double> h(m.nCells); devD2H(h.data(), dev, m.nCells*sizeof(double));
            FILE* fp = fopen((sdirK + "/k" + nm + "_" + a + ".bin").c_str(), "wb");
            if (fp) { fwrite(h.data(), sizeof(double), m.nCells, fp); fclose(fp); }
        };
        wr("diag", dg); wr("src", sr);
    };
    kZeroMat<<<((std::max(m.nCells, m.nInternalFaces)+255)/256),256>>>(m.nCells, m.nInternalFaces,
        ctx->km.diag, ctx->km.upper, ctx->km.lower, ctx->km.source);
    cudaMemset(ctx->bndDiagKm, 0, m.nCells*sizeof(double));
    cudaMemset(ctx->bndSrcKm,  0, m.nCells*sizeof(double));
    kDdt<<<(m.nCells+255)/256,256>>>(m.nCells, m.vol, rho, rhoOld, in.dt, k,
        ctx->km.diag, ctx->km.source);
    dstageK("01_ddt", ctx->km.diag, ctx->km.source);

    kDivLU<<<(m.nFaces+255)/256,256>>>(
        m.nInternalFaces, m.nFaces, m.owner, m.neighbour, m.cf, m.cellC, m.weight,
        phi, k, io.k->b, ctx->gradKlim,
        ctx->bndPatch, ctx->bndFaceCell, dKindK, dV0K,
        ctx->wallPatch, 0,
        ctx->km.diag, ctx->km.upper, ctx->km.lower, ctx->km.source,
        ctx->bndDiagKm, ctx->bndSrcKm);
    dstageK("02_div", ctx->km.diag, ctx->km.source);

    // gammaFK = rho*(alphaK*nut + nu)
    kGammaCell<<<(m.nCells+255)/256,256>>>(
        m.nCells, rho, ctx->alphaK, nut, ctx->nu, ctx->tmpC1);
    kFaceInterpolate<<<(m.nFaces+255)/256,256>>>(
        m.nInternalFaces, m.nFaces, m.owner, m.neighbour, m.weight,
        ctx->bndFaceCell, ctx->tmpC1, ctx->faceGamma);
    kGammaBnd<<<(m.nBndFaces+255)/256,256>>>(
        m.nBndFaces, ctx->bndFaceCell, ctx->alphaK,
        in.rho->b, in.mu->b, io.nut->b, ctx->faceGamma + m.nInternalFaces);
    kLapCorr<<<(m.nFaces+255)/256,256>>>(
        m.nInternalFaces, m.nFaces, m.owner, m.neighbour,
        m.magSf, m.nonOrthDeltaCoeff, m.weight, m.corr, ctx->faceGamma, ctx->gradK,
        ctx->bndPatch, ctx->bndFaceCell, dKindK, dV0K, io.k->b, phi,
        ctx->wallPatch, ctx->bndDeltaCoeff, ctx->bndCorr, 0,
        ctx->km.diag, ctx->km.upper, ctx->km.lower, ctx->km.source,
        ctx->bndDiagKm, ctx->bndSrcKm);
    dstageK("03_lap", ctx->km.diag, ctx->km.source);

    kKProd<<<(m.nCells+255)/256,256>>>(
        m.nCells, m.vol, rho, ctx->G, C.c1, C.betaStar, k, omega, ctx->km.source);
    dstageK("04_prod", ctx->km.diag, ctx->km.source);

    kSuspDivU<<<(m.nCells+255)/256,256>>>(m.nCells, rho, nullptr, ctx->divU, false, ctx->susp);
    kSuSp<<<(m.nCells+255)/256,256>>>(m.nCells, m.vol, ctx->susp, k, ctx->km.diag, ctx->km.source);
    dstageK("05_suspDivU", ctx->km.diag, ctx->km.source);
    // Sp(rho betaStar omega, k)
    kBetaStarOmega<<<(m.nCells+255)/256,256>>>(m.nCells, rho, C.betaStar, omega, ctx->tmpC2);
    kSp<<<(m.nCells+255)/256,256>>>(m.nCells, m.vol, ctx->tmpC2, ctx->km.diag);
    dstageK("06_spBeta", ctx->km.diag, ctx->km.source);
    if (doStageK) stageDoneK = true;
    devSync();
    // k 方程装配完成后另存面级 LDU（TURB_DUMP_CTX；与 omega 侧 c_omUpper/Lower 对应）
    if (const char* kd = getenv("TURB_DUMP_CTX"))
    {
        if (curTurbCall == 0)
        {
            std::string dir(kd);
            auto dumpK = [&](const char* nm, const double* dev, size_t n) {
                std::vector<double> h(n); devD2H(h.data(), dev, n*sizeof(double));
                FILE* fp = fopen((dir + "/" + nm + ".bin").c_str(), "wb");
                if (fp) { fwrite(h.data(), sizeof(double), n, fp); fclose(fp); }
            };
            dumpK("c_kmUpper", ctx->km.upper, m.nInternalFaces);
            dumpK("c_kmLower", ctx->km.lower, m.nInternalFaces);
            // unfolded k matrix diag/source (same convention as solveSymGS dump)
            std::vector<double> hd(m.nCells), hs(m.nCells), hbd(m.nCells,0.0), hbs(m.nCells,0.0);
            devD2H(hd.data(), ctx->km.diag, m.nCells*sizeof(double));
            devD2H(hs.data(), ctx->km.source, m.nCells*sizeof(double));
            devD2H(hbd.data(), ctx->bndDiagKm, m.nCells*sizeof(double));
            devD2H(hbs.data(), ctx->bndSrcKm, m.nCells*sizeof(double));
            std::vector<double> hdu(m.nCells), hsu(m.nCells);
            for (int i = 0; i < m.nCells; ++i) { hdu[i] = hd[i]-hbd[i]; hsu[i] = hs[i]-hbs[i]; }
            auto wv = [&](const char* nm, const std::vector<double>& h) {
                FILE* fp = fopen((dir + "/" + nm + ".bin").c_str(), "wb");
                if (fp) { fwrite(h.data(), sizeof(double), h.size(), fp); fclose(fp); }
            };
            wv("c_kmDiag", hdu);
            wv("c_kmDiag_src", hsu);
            wv("c_kmDiag_foldDiag", hd);
            wv("c_kmDiag_foldSource", hs);
        }
    }
    ctx->timing.kAssemble = devNowMs()-t0;

    t0 = devNowMs();
    SolveInfo infoK;
    std::vector<double> kOld(m.nCells);
    devD2H(kOld.data(), k, m.nCells*sizeof(double));
    solveSymGS(m, ctx->addr, ctx->km, k, in.ctrlK, infoK,
               "km", ctx->bndDiagKm, ctx->bndSrcKm);
    {
        std::vector<double> kNew(m.nCells);
        devD2H(kNew.data(), k, m.nCells*sizeof(double));
        const char* rl = getenv("TURB_RELAX");
        const double a = rl ? atof(rl) : 1.0;   // fvSolution 无 k/omega relaxation -> relax no-op
        const bool badK = !(infoK.finalRes == infoK.finalRes) || infoK.finalRes > infoK.initRes;
        if (a < 1.0 - 1e-12)
            for (int i = 0; i < m.nCells; ++i)
                kNew[i] = badK ? kOld[i] : (1.0-a)*kOld[i] + a*kNew[i];
        else if (badK)
            kNew = kOld;
        devH2D(k, kNew.data(), m.nCells*sizeof(double));
        if (badK) { infoK.iters = 0; infoK.finalRes = infoK.initRes; }
    }
    kBound<<<(m.nCells+255)/256,256>>>(m.nCells, C.kMin, k);
    ctx->timing.kSolve = devNowMs()-t0;

    // ============ correctNut + 壁面 nut ============
    t0 = devNowMs();
    kCorrectNut<<<(m.nCells+255)/256,256>>>(
        m.nCells, C.a1, C.b1, k, omega, ctx->S2, ctx->F23, nut);
    kNutWall<<<(m.nBndFaces+255)/256,256>>>(
        m.nBndFaces, ctx->wallPatch, ctx->bndPatch, ctx->bndFaceCell,
        ctx->yWallB, k, in.mu->b, in.rho->b, ctx->bndDeltaCoeff, faceY,
        C.wfKappa, C.wfE, C.wfCmu, io.nut->b, ctx->wallDbgNutW);
    devSync();

    // env-gated 壁面函数逐面诊断（omegaW / nutW / 面级 nuw / 面距代理）
    if (doWallDbg)
    {
        const char* wd = getenv("TURB_WALL_DBG");
        std::string dir = wd ? std::string(wd)
                             : (getenv("TURB_STAGE") ? std::string(getenv("TURB_STAGE")) : std::string("."));
        auto wrD = [&](const char* nm, const double* dev, size_t n) {
            std::vector<double> h(n); devD2H(h.data(), dev, n*sizeof(double));
            FILE* fp = fopen((dir + "/wall_" + nm + ".bin").c_str(), "wb");
            if (fp) { fwrite(h.data(), sizeof(double), n, fp); fclose(fp); }
        };
        auto wrI = [&](const char* nm, const int* dev, size_t n) {
            std::vector<int> h(n); devD2H(h.data(), dev, n*sizeof(int));
            FILE* fp = fopen((dir + "/wall_" + nm + ".bin").c_str(), "wb");
            if (fp) { fwrite(h.data(), sizeof(int), n, fp); fclose(fp); }
        };
        wrD("omW", ctx->wallDbgOmW, m.nBndFaces);
        wrD("nutW", ctx->wallDbgNutW, m.nBndFaces);
        wrD("yWallB", ctx->yWallB, m.nBndFaces);
        wrD("dc", ctx->bndDeltaCoeff, m.nBndFaces);
        wrD("muB", in.mu->b, m.nBndFaces);
        wrD("rhoB", in.rho->b, m.nBndFaces);
        wrI("faceCell", ctx->bndFaceCell, m.nBndFaces);
        wrI("patch", ctx->bndPatch, m.nBndFaces);
    }
    ctx->timing.nut = devNowMs()-t0;

    // ============ alphat ============
    t0 = devNowMs();
    kAlphat<<<(m.nCells+255)/256,256>>>(
        m.nCells, m.nBndFaces, ctx->wallPatch, ctx->bndPatch, ctx->bndFaceCell,
        rho, in.rho->b, nut, io.nut->b, C.Prt, C.alphatPrt,
        io.alphat->c, io.alphat->b);
    devSync();
    ctx->timing.alphat = devNowMs()-t0;

    devFree(dKindO); devFree(dV0O); devFree(dKindW); devFree(dV0W);
    devFree(dKindK); devFree(dV0K);
}

}  // namespace ws