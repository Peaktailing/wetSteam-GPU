// fv_kernels.cu -- S3 FV operators + implicit assembly kernels (device side).
// Formulas follow OpenFOAM-7 sources (see docs/S3_fvops.md for the file/
// function provenance). All quantities double. Scatter to cells uses
// atomicAdd on double; 35k cells, correctness first.
//
// LDU convention (wsfv.h / S4):
//   (A psi)_i = diag_i psi_i + sum_{owner=i} upper_f psi_nb
//             + sum_{neighbour=i} lower_f psi_own
#include "fv_internal.h"
#include <cuda_runtime.h>

namespace ws {
namespace {

constexpr int kBlock = 256;
inline int nGrid(int n) { return (n + kBlock - 1) / kBlock; }

__device__ inline double vdot3(const double* a, const double* b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

// minmod limiter on one component (cellLimited Gauss linear 1, OF7 minmod).
__device__ inline void limitFaceCmpt(double& limiter, double maxDelta,
                                     double minDelta, double extrapolate)
{
    if (extrapolate > 1e-12)
    {
        const double r = maxDelta / extrapolate;
        limiter = fmin(limiter, fmin(r, 1.0));
    }
    else if (extrapolate < -1e-12)
    {
        const double r = minDelta / extrapolate;
        limiter = fmin(limiter, fmin(r, 1.0));
    }
}

__global__ void kZeroD(double* p, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = 0.0;
}

__global__ void kOneD(double* p, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = 1.0;
}

// CUDA atomicMax/atomicMin have no double overloads; CAS-loop helpers.
__device__ inline double atomicMaxD(double* addr, double val)
{
    unsigned long long old = __double_as_longlong(*addr);
    while (val > __longlong_as_double(old))
    {
        const unsigned long long next = __double_as_longlong(val);
        const unsigned long long prev = atomicCAS(reinterpret_cast<unsigned long long*>(addr),
                                                  old, next);
        if (prev == old) break;
        old = prev;
    }
    return __longlong_as_double(old);
}

__device__ inline double atomicMinD(double* addr, double val)
{
    unsigned long long old = __double_as_longlong(*addr);
    while (val < __longlong_as_double(old))
    {
        const unsigned long long next = __double_as_longlong(val);
        const unsigned long long prev = atomicCAS(reinterpret_cast<unsigned long long*>(addr),
                                                  old, next);
        if (prev == old) break;
        old = prev;
    }
    return __longlong_as_double(old);
}

// ===========================================================================
// explicit (fvc::) kernels
// ===========================================================================

__global__ void kInterpolateSKernel(const Mesh m, const FvPatchDev* dp,
                                    const ScalarField f, double* out)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= m.nFaces) return;
    if (g < m.nInternalFaces)
    {
        const int o = m.owner[g], n = m.neighbour[g];
        out[g] = m.weight[g] * f.c[o] + (1.0 - m.weight[g]) * f.c[n];
    }
    else
    {
        out[g] = f.b[g - m.nInternalFaces];
    }
}

__global__ void kInterpolateVKernel(const Mesh m, const FvPatchDev* dp,
                                    const VectorField f, double* out)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= m.nFaces) return;
    if (g < m.nInternalFaces)
    {
        const int o = m.owner[g], n = m.neighbour[g];
        for (int k = 0; k < 3; ++k)
            out[3 * g + k] = m.weight[g] * f.c[3 * o + k]
                           + (1.0 - m.weight[g]) * f.c[3 * n + k];
    }
    else
    {
        const int bi = g - m.nInternalFaces;
        for (int k = 0; k < 3; ++k) out[3 * g + k] = f.b[3 * bi + k];
    }
}

// ---- scalar Gauss gradient ----

__global__ void kGradSScatterIKernel(const Mesh m, const ScalarField f, double* g)
{
    const int gidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (gidx < m.nInternalFaces)
    {
        const int o = m.owner[gidx], n = m.neighbour[gidx];
        const double ff = m.weight[gidx] * f.c[o] + (1.0 - m.weight[gidx]) * f.c[n];
        for (int k = 0; k < 3; ++k)
        {
            atomicAdd(&g[3 * o + k],  m.sf[3 * gidx + k] * ff);
            atomicAdd(&g[3 * n + k], -m.sf[3 * gidx + k] * ff);
        }
    }
}

__global__ void kGradSScatterBndKernel(const Mesh m, const FvPatchDev* dp,
                                       const ScalarField f, double* g, int pi)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= dp[pi].nFaces) return;
    const int c = dp[pi].faceCells[j];
    const int gf = dp[pi].startFace + j;
    const double ff = f.b[gf - m.nInternalFaces];
    for (int k = 0; k < 3; ++k)
        atomicAdd(&g[3 * c + k], m.sf[3 * gf + k] * ff);
}

__global__ void kGradDivKernel(const Mesh m, double* g, int stride)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= m.nCells) return;
    const double v = m.vol[c];
    for (int k = 0; k < stride; ++k) g[stride * c + k] /= v;
}

__global__ void kGradSInitKernel(const ScalarField f, double* gmax, double* gmin)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= f.nCells) return;
    gmax[c] = f.c[c]; gmin[c] = f.c[c];
}

__global__ void kGradSMaxMinIKernel(const Mesh m, const ScalarField f,
                                    double* gmax, double* gmin)
{
    const int gidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (gidx < m.nInternalFaces)
    {
        const int o = m.owner[gidx], n = m.neighbour[gidx];
        atomicMaxD(gmax + o, f.c[n]); atomicMinD(gmin + o, f.c[n]);
        atomicMaxD(gmax + n, f.c[o]); atomicMinD(gmin + n, f.c[o]);
    }
}

__global__ void kGradSMaxMinBndKernel(const Mesh m, const FvPatchDev* dp,
                                      const ScalarField f, double* gmax, double* gmin, int pi)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= dp[pi].nFaces) return;
    const int c = dp[pi].faceCells[j];
    const double fb = f.b[dp[pi].startFace - m.nInternalFaces + j];
    atomicMaxD(gmax + c, fb); atomicMinD(gmin + c, fb);
}

__global__ void kGradSLimitIKernel(const Mesh m, const ScalarField f,
                                   const double* gmax, const double* gmin,
                                   const double* g, double* lim)
{
    const int gidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (gidx < m.nInternalFaces)
    {
        const int o = m.owner[gidx], n = m.neighbour[gidx];
        double d[3], ext;
        for (int k = 0; k < 3; ++k) d[k] = m.cf[3 * gidx + k] - m.cellC[3 * o + k];
        ext = vdot3(d, g + 3 * o);
        limitFaceCmpt(lim[o], gmax[o] - f.c[o], gmin[o] - f.c[o], ext);
        for (int k = 0; k < 3; ++k) d[k] = m.cf[3 * gidx + k] - m.cellC[3 * n + k];
        ext = vdot3(d, g + 3 * n);
        limitFaceCmpt(lim[n], gmax[n] - f.c[n], gmin[n] - f.c[n], ext);
    }
}

__global__ void kGradSLimitBndKernel(const Mesh m, const FvPatchDev* dp,
                                     const ScalarField f, const double* gmax,
                                     const double* gmin, const double* g,
                                     double* lim, int pi)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= dp[pi].nFaces) return;
    const int c = dp[pi].faceCells[j];
    const int gf = dp[pi].startFace + j;
    double d[3];
    for (int k = 0; k < 3; ++k) d[k] = m.cf[3 * gf + k] - m.cellC[3 * c + k];
    const double ext = vdot3(d, g + 3 * c);
    limitFaceCmpt(lim[c], gmax[c] - f.c[c], gmin[c] - f.c[c], ext);
}

__global__ void kGradSScaleKernel(int n, const double* lim, double* g)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    for (int k = 0; k < 3; ++k) g[3 * c + k] *= lim[c];
}

// ---- vector Gauss gradient (tensor) ----

__global__ void kGradVScatterIKernel(const Mesh m, const VectorField f, double* t)
{
    const int gidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (gidx < m.nInternalFaces)
    {
        const int o = m.owner[gidx], n = m.neighbour[gidx];
        double uf[3];
        for (int k = 0; k < 3; ++k)
            uf[k] = m.weight[gidx] * f.c[3 * o + k] + (1.0 - m.weight[gidx]) * f.c[3 * n + k];
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
            {
                atomicAdd(&t[9 * o + 3 * r + c],  m.sf[3 * gidx + c] * uf[r]);
                atomicAdd(&t[9 * n + 3 * r + c], -m.sf[3 * gidx + c] * uf[r]);
            }
    }
}

__global__ void kGradVScatterBndKernel(const Mesh m, const FvPatchDev* dp,
                                       const VectorField f, double* t, int pi)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= dp[pi].nFaces) return;
    const int c = dp[pi].faceCells[j];
    const int g = dp[pi].startFace + j;
    double uf[3];
    for (int k = 0; k < 3; ++k) uf[k] = f.b[3 * (g - m.nInternalFaces) + k];
    for (int r = 0; r < 3; ++r)
        for (int c2 = 0; c2 < 3; ++c2)
            atomicAdd(&t[9 * c + 3 * r + c2], m.sf[3 * g + c2] * uf[r]);
}

__global__ void kGradVInitKernel(const VectorField f, double* gmax, double* gmin)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= f.nCells) return;
    for (int k = 0; k < 3; ++k)
    {
        gmax[3 * c + k] = f.c[3 * c + k];
        gmin[3 * c + k] = f.c[3 * c + k];
    }
}

__global__ void kGradVMaxMinIKernel(const Mesh m, const VectorField f,
                                   double* gmax, double* gmin)
{
    const int gidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (gidx < m.nInternalFaces)
    {
        const int o = m.owner[gidx], n = m.neighbour[gidx];
        for (int k = 0; k < 3; ++k)
        {
            atomicMaxD(gmax + 3 * o + k, f.c[3 * n + k]); atomicMinD(gmin + 3 * o + k, f.c[3 * n + k]);
            atomicMaxD(gmax + 3 * n + k, f.c[3 * o + k]); atomicMinD(gmin + 3 * n + k, f.c[3 * o + k]);
        }
    }
}

__global__ void kGradVMaxMinBndKernel(const Mesh m, const FvPatchDev* dp,
                                      const VectorField f, double* gmax, double* gmin, int pi)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= dp[pi].nFaces) return;
    const int c = dp[pi].faceCells[j];
    const double* fb = f.b + 3 * (dp[pi].startFace - m.nInternalFaces + j);
    for (int k = 0; k < 3; ++k)
    {
        atomicMaxD(gmax + 3 * c + k, fb[k]); atomicMinD(gmin + 3 * c + k, fb[k]);
    }
}

__global__ void kGradVLimitIKernel(const Mesh m, const VectorField f,
                                   const double* gmax, const double* gmin,
                                   const double* t, double* lim)
{
    const int gidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (gidx < m.nInternalFaces)
    {
        const int o = m.owner[gidx], n = m.neighbour[gidx];
        double d[3], extO[3], extN[3];
        for (int k = 0; k < 3; ++k) d[k] = m.cf[3 * gidx + k] - m.cellC[3 * o + k];
        for (int r = 0; r < 3; ++r)
            extO[r] = d[0] * t[9 * o + 3 * r] + d[1] * t[9 * o + 3 * r + 1] + d[2] * t[9 * o + 3 * r + 2];
        for (int k = 0; k < 3; ++k) d[k] = m.cf[3 * gidx + k] - m.cellC[3 * n + k];
        for (int r = 0; r < 3; ++r)
            extN[r] = d[0] * t[9 * n + 3 * r] + d[1] * t[9 * n + 3 * r + 1] + d[2] * t[9 * n + 3 * r + 2];
        for (int k = 0; k < 3; ++k)
        {
            limitFaceCmpt(lim[3 * o + k], gmax[3 * o + k] - f.c[3 * o + k],
                          gmin[3 * o + k] - f.c[3 * o + k], extO[k]);
            limitFaceCmpt(lim[3 * n + k], gmax[3 * n + k] - f.c[3 * n + k],
                          gmin[3 * n + k] - f.c[3 * n + k], extN[k]);
        }
    }
}

__global__ void kGradVLimitBndKernel(const Mesh m, const FvPatchDev* dp,
                                    const VectorField f, const double* gmax,
                                    const double* gmin, const double* t, double* lim, int pi)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= dp[pi].nFaces) return;
    const int c = dp[pi].faceCells[j];
    const int g = dp[pi].startFace + j;
    double d[3], ext[3];
    for (int k = 0; k < 3; ++k) d[k] = m.cf[3 * g + k] - m.cellC[3 * c + k];
    for (int r = 0; r < 3; ++r)
        ext[r] = d[0] * t[9 * c + 3 * r] + d[1] * t[9 * c + 3 * r + 1] + d[2] * t[9 * c + 3 * r + 2];
    for (int k = 0; k < 3; ++k)
        limitFaceCmpt(lim[3 * c + k], gmax[3 * c + k] - f.c[3 * c + k],
                      gmin[3 * c + k] - f.c[3 * c + k], ext[k]);
}

__global__ void kGradVScaleKernel(int n, const double* lim, double* t)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    for (int r = 0; r < 3; ++r)
        for (int cc = 0; cc < 3; ++cc)
            t[9 * c + 3 * r + cc] *= lim[3 * c + r];
}

// ---- div(phi) ----

__global__ void kDivPhiIKernel(const Mesh m, const double* phi, double* out)
{
    const int gidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (gidx < m.nInternalFaces)
    {
        const int o = m.owner[gidx], n = m.neighbour[gidx];
        atomicAdd(&out[o],  phi[gidx]);
        atomicAdd(&out[n], -phi[gidx]);
    }
}

__global__ void kDivPhiBndKernel(const Mesh m, const FvPatchDev* dp,
                                 const double* phi, double* out, int pi)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= dp[pi].nFaces) return;
    const int c = dp[pi].faceCells[j];
    atomicAdd(&out[c], phi[dp[pi].startFace + j]);
}

__global__ void kDivDivKernel(const Mesh m, double* out)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= m.nCells) return;
    out[c] /= m.vol[c];
}

// ---- corrected snGrad ----

__global__ void kSnGradIKernel(const Mesh m, const ScalarField f,
                               const double* grad, double* out)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= m.nInternalFaces) return;
    const int o = m.owner[g], n = m.neighbour[g];
    double gf[3];
    for (int k = 0; k < 3; ++k)
        gf[k] = m.weight[g] * grad[3 * o + k] + (1.0 - m.weight[g]) * grad[3 * n + k];
    out[g] = m.nonOrthDeltaCoeff[g] * (f.c[n] - f.c[o]) + vdot3(m.corr + 3 * g, gf);
}

__global__ void kSnGradBndKernel(const Mesh m, const FvPatchDev* dp,
                                 const ScalarField f, const double* grad,
                                 double* out, int pi)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= dp[pi].nFaces) return;
    const int c = dp[pi].faceCells[j];
    const int g = dp[pi].startFace + j;
    out[g] = dp[pi].deltaCoeff[j] * (f.b[g - m.nInternalFaces] - f.c[c])
           + vdot3(dp[pi].corr + 3 * j, grad + 3 * c);
}

// ---- linearUpwind face values ----

__global__ void kLUFaceIKernel(const Mesh m, const double* phi, const ScalarField f,
                               const double* grad, double* out)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= m.nInternalFaces) return;
    const int o = m.owner[g], n = m.neighbour[g];
    const int up = phi[g] >= 0.0 ? o : n;
    double d[3];
    for (int k = 0; k < 3; ++k) d[k] = m.cf[3 * g + k] - m.cellC[3 * up + k];
    out[g] = f.c[up] + vdot3(d, grad + 3 * up);
}

__global__ void kLUFaceBndKernel(const Mesh m, const FvPatchDev* dp,
                                 const ScalarField f, double* out, int pi)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= dp[pi].nFaces) return;
    const int g = dp[pi].startFace + j;
    out[g] = f.b[g - m.nInternalFaces];
}

__global__ void kDivFaceIKernel(const Mesh m, const double* phi, const double* face,
                               double* out)
{
    const int gidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (gidx < m.nInternalFaces)
    {
        const int o = m.owner[gidx], n = m.neighbour[gidx];
        atomicAdd(&out[o],  phi[gidx] * face[gidx]);
        atomicAdd(&out[n], -phi[gidx] * face[gidx]);
    }
}

__global__ void kDivFaceBndKernel(const Mesh m, const FvPatchDev* dp,
                                   const double* phi, const ScalarField f, double* out, int pi)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= dp[pi].nFaces) return;
    const int c = dp[pi].faceCells[j];
    const int g = dp[pi].startFace + j;
    atomicAdd(&out[c], phi[g] * f.b[g - m.nInternalFaces]);
}

}  // namespace (anonymous)

// ===========================================================================
// explicit launchers
// ===========================================================================

void kInterpolateS(const Mesh& m, const FvPatchDev* dp, const ScalarField& f,
                   double* out)
{
    kInterpolateSKernel<<<nGrid(m.nFaces), kBlock>>>(m, dp, f, out);
}

void kInterpolateV(const Mesh& m, const FvPatchDev* dp, const VectorField& f,
                   double* out)
{
    kInterpolateVKernel<<<nGrid(m.nFaces), kBlock>>>(m, dp, f, out);
}

void kGradS(const Mesh& m, const FvPatchDev* dp, const ScalarField& f,
            double* outCells, bool limited)
{
    kZeroD<<<nGrid(3 * m.nCells), kBlock>>>(outCells, 3 * m.nCells);
    kGradSScatterIKernel<<<nGrid(m.nInternalFaces), kBlock>>>(m, f, outCells);
    for (int pi = 0; pi < m.nPatches(); ++pi)
        kGradSScatterBndKernel<<<nGrid(fvHostPatches()[pi].nFaces), kBlock>>>(m, dp, f, outCells, pi);
    kGradDivKernel<<<nGrid(m.nCells), kBlock>>>(m, outCells, 3);

    if (limited)
    {
        double* gmax = devAllocN<double>(m.nCells);
        double* gmin = devAllocN<double>(m.nCells);
        double* lim = devAllocN<double>(m.nCells);
        kGradSInitKernel<<<nGrid(m.nCells), kBlock>>>(f, gmax, gmin);
        kGradSMaxMinIKernel<<<nGrid(m.nInternalFaces), kBlock>>>(m, f, gmax, gmin);
        for (int pi = 0; pi < m.nPatches(); ++pi)
            kGradSMaxMinBndKernel<<<nGrid(fvHostPatches()[pi].nFaces), kBlock>>>(m, dp, f, gmax, gmin, pi);
        kOneD<<<nGrid(m.nCells), kBlock>>>(lim, m.nCells);
        kGradSLimitIKernel<<<nGrid(m.nInternalFaces), kBlock>>>(m, f, gmax, gmin, outCells, lim);
        for (int pi = 0; pi < m.nPatches(); ++pi)
            kGradSLimitBndKernel<<<nGrid(fvHostPatches()[pi].nFaces), kBlock>>>(m, dp, f, gmax, gmin, outCells, lim, pi);
        kGradSScaleKernel<<<nGrid(m.nCells), kBlock>>>(m.nCells, lim, outCells);
        devFree(gmax); devFree(gmin); devFree(lim);
    }
}

void kGradV(const Mesh& m, const FvPatchDev* dp, const VectorField& f,
            double* outTensors, bool limited)
{
    kZeroD<<<nGrid(9 * m.nCells), kBlock>>>(outTensors, 9 * m.nCells);
    kGradVScatterIKernel<<<nGrid(m.nInternalFaces), kBlock>>>(m, f, outTensors);
    for (int pi = 0; pi < m.nPatches(); ++pi)
        kGradVScatterBndKernel<<<nGrid(fvHostPatches()[pi].nFaces), kBlock>>>(m, dp, f, outTensors, pi);
    kGradDivKernel<<<nGrid(m.nCells), kBlock>>>(m, outTensors, 9);

    if (limited)
    {
        double* gmax = devAllocN<double>(3 * m.nCells);
        double* gmin = devAllocN<double>(3 * m.nCells);
        double* lim = devAllocN<double>(3 * m.nCells);
        kGradVInitKernel<<<nGrid(m.nCells), kBlock>>>(f, gmax, gmin);
        kGradVMaxMinIKernel<<<nGrid(m.nInternalFaces), kBlock>>>(m, f, gmax, gmin);
        for (int pi = 0; pi < m.nPatches(); ++pi)
            kGradVMaxMinBndKernel<<<nGrid(fvHostPatches()[pi].nFaces), kBlock>>>(m, dp, f, gmax, gmin, pi);
        kOneD<<<nGrid(3 * m.nCells), kBlock>>>(lim, 3 * m.nCells);
        kGradVLimitIKernel<<<nGrid(m.nInternalFaces), kBlock>>>(m, f, gmax, gmin, outTensors, lim);
        for (int pi = 0; pi < m.nPatches(); ++pi)
            kGradVLimitBndKernel<<<nGrid(fvHostPatches()[pi].nFaces), kBlock>>>(m, dp, f, gmax, gmin, outTensors, lim, pi);
        kGradVScaleKernel<<<nGrid(m.nCells), kBlock>>>(m.nCells, lim, outTensors);
        devFree(gmax); devFree(gmin); devFree(lim);
    }
}

void kDivPhi(const Mesh& m, const FvPatchDev* dp, const double* phiFaces, double* outCells)
{
    kZeroD<<<nGrid(m.nCells), kBlock>>>(outCells, m.nCells);
    kDivPhiIKernel<<<nGrid(m.nInternalFaces), kBlock>>>(m, phiFaces, outCells);
    for (int pi = 0; pi < m.nPatches(); ++pi)
        kDivPhiBndKernel<<<nGrid(fvHostPatches()[pi].nFaces), kBlock>>>(m, dp, phiFaces, outCells, pi);
    kDivDivKernel<<<nGrid(m.nCells), kBlock>>>(m, outCells);
}

void kSnGradCorrectedS(const Mesh& m, const FvPatchDev* dp, const ScalarField& f,
                       const double* gradCells, double* outFaces)
{
    kSnGradIKernel<<<nGrid(m.nInternalFaces), kBlock>>>(m, f, gradCells, outFaces);
    for (int pi = 0; pi < m.nPatches(); ++pi)
        kSnGradBndKernel<<<nGrid(fvHostPatches()[pi].nFaces), kBlock>>>(m, dp, f, gradCells, outFaces, pi);
}

void kLinearUpwindFaceS(const Mesh& m, const FvPatchDev* dp,
                        const double* phiFaces, const ScalarField& f,
                        const double* gradCells, double* outFaces)
{
    kLUFaceIKernel<<<nGrid(m.nInternalFaces), kBlock>>>(m, phiFaces, f, gradCells, outFaces);
    for (int pi = 0; pi < m.nPatches(); ++pi)
        kLUFaceBndKernel<<<nGrid(fvHostPatches()[pi].nFaces), kBlock>>>(m, dp, f, outFaces, pi);
}

void kDivLinearUpwindS(const Mesh& m, const FvPatchDev* dp,
                      const double* phiFaces, const ScalarField& f,
                      const double* gradCells, double* outCells)
{
    double* lu = devAllocN<double>(m.nFaces);
    kLinearUpwindFaceS(m, dp, phiFaces, f, gradCells, lu);
    kZeroD<<<nGrid(m.nCells), kBlock>>>(outCells, m.nCells);
    kDivFaceIKernel<<<nGrid(m.nInternalFaces), kBlock>>>(m, phiFaces, lu, outCells);
    for (int pi = 0; pi < m.nPatches(); ++pi)
        kDivFaceBndKernel<<<nGrid(fvHostPatches()[pi].nFaces), kBlock>>>(m, dp, phiFaces, f, outCells, pi);
    kDivDivKernel<<<nGrid(m.nCells), kBlock>>>(m, outCells);
    devFree(lu);
}

// ===========================================================================
// implicit (fvm::) kernels
// ===========================================================================

namespace {

__global__ void kZeroLduKernel(const Mesh m, LduMatrix A)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < m.nCells)
    {
        A.diag[c] = 0.0;
        A.source[c] = 0.0;
        A.bndDiag[c] = 0.0;
        A.bndDiagAbs[c] = 0.0;
        A.bndOff[c] = 0.0;
        A.bndCoupled[c] = 0.0;
        A.bndSrc[c] = 0.0;
    }
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f < m.nInternalFaces)
    {
        A.upper[f] = 0.0;
        A.lower[f] = 0.0;
    }
}

__global__ void kZeroLduVKernel(const Mesh m, LduVectorMatrix A)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < m.nCells)
    {
        A.diag[c] = 0.0;
        A.bndDiag[c] = 0.0;
        A.bndDiagAbs[c] = 0.0;
        A.bndOff[c] = 0.0;
        A.bndCoupled[c] = 0.0;
        for (int k = 0; k < 3; ++k) A.source[3 * c + k] = 0.0;
    }
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f < m.nInternalFaces)
    {
        A.upper[f] = 0.0;
        A.lower[f] = 0.0;
    }
}

__global__ void kFvmDdtKernel(const Mesh m, const double* rho, double dtInv,
                              const ScalarField fOld, LduMatrix A)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= m.nCells) return;
    const double r = rho ? rho[c] : 1.0;
    const double coef = m.vol[c] * r * dtInv;
    A.diag[c] += coef;
    A.source[c] += coef * fOld.c[c];
}

__global__ void kFvmDdtVKernel(const Mesh m, const double* rho, double dtInv,
                              const VectorField fOld, LduVectorMatrix A)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= m.nCells) return;
    const double r = rho ? rho[c] : 1.0;
    const double coef = m.vol[c] * r * dtInv;
    A.diag[c] += coef;
    for (int k = 0; k < 3; ++k) A.source[3 * c + k] += coef * fOld.c[3 * c + k];
}

// upwind owner-side weight: 1 if phi>=0 (owner side), else 0.
__global__ void kUpwindWeightKernel(const Mesh m, const double* phi, double* w)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= m.nInternalFaces) return;
    w[g] = phi[g] >= 0.0 ? 1.0 : 0.0;
}

// convection internal face: owner weight w.
// upper[f] = coeff in owner row on psi_nb ; lower[f] = coeff in nb row on psi_own.
__global__ void kFvmDivIKernel(const Mesh m, const double* phi, const double* weight,
                                LduMatrix A)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= m.nInternalFaces) return;
    const int o = m.owner[g], n = m.neighbour[g];
    const double w = weight[g];
    // OF7 LDU: upper[f] is coeff on psi_nb in row owner, lower[f] on psi_own in row nb.
    // upwind: flux = phi*(w*psi_o + (1-w)*psi_n) out of owner;
    //   row owner: diag += w*phi, upper += (1-w)*phi
    //   row nb:    diag += -(1-w)*phi, lower += -w*phi
    A.upper[g] = (1.0 - w) * phi[g];
    A.lower[g] = -w * phi[g];
    atomicAdd(&A.diag[o], -A.lower[g]);
    atomicAdd(&A.diag[n], -A.upper[g]);
}

// convection boundary, scalar field.
__global__ void kFvmDivBndKernel(const Mesh m, const FvPatchDev* dp,
                                 const double* phi, const ScalarField f, LduMatrix A, int pi)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= dp[pi].nFaces) return;
    const int c = dp[pi].faceCells[j];
    const int g = dp[pi].startFace + j;
    const double phib = phi[g];
    if (dp[pi].kind == 1)   // zeroGradient: internalCoeffs = phi_b
    {
        atomicAdd(&A.diag[c], phib);
        atomicAdd(&A.bndDiag[c], phib);
        atomicAdd(&A.bndDiagAbs[c], fabs(phib));
    }
    else if (dp[pi].kind == 2)  // cyclic coupled: iCoeff=phi*w, pCoeff=-phi*(1-w)
    {
        const double w = dp[pi].weight[j];
        atomicAdd(&A.diag[c], phib * w);
        atomicAdd(&A.bndCoupled[c], phib * w);
        atomicAdd(&A.bndOff[c], fabs(phib * (1.0 - w)));
        const int bi = g - m.nInternalFaces;
        const double nbv = f.bn ? f.bn[bi] : f.b[bi];
        const double bs = -phib * (1.0 - w) * nbv;
        atomicAdd(&A.source[c], bs);
        atomicAdd(&A.bndSrc[c], bs);
    }
    else                    // Dirichlet: source -= phi_b * f.b (OF boundaryCoeffs)
    {
        const double bs = -phib * f.b[g - m.nInternalFaces];
        atomicAdd(&A.source[c], bs);
        atomicAdd(&A.bndSrc[c], bs);
    }
}

// explicit linearUpwind correction: source += div(phi * LUcorr), internal faces.
__global__ void kFvmDivLUCorrKernel(const Mesh m, const double* phi,
                                    const ScalarField f, const double* grad, LduMatrix A)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= m.nInternalFaces) return;
    const int o = m.owner[g], n = m.neighbour[g];
    const int up = phi[g] >= 0.0 ? o : n;
    double d[3];
    for (int k = 0; k < 3; ++k) d[k] = m.cf[3 * g + k] - m.cellC[3 * up + k];
    const double corr = vdot3(d, grad + 3 * up);
    atomicAdd(&A.source[o],  phi[g] * corr);
    atomicAdd(&A.source[n], -phi[g] * corr);
}

// convection internal face, vector matrix (scalar offdiag, vector source).
__global__ void kFvmDivIVKernel(const Mesh m, const double* phi, const double* weight,
                                LduVectorMatrix A)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= m.nInternalFaces) return;
    const int o = m.owner[g], n = m.neighbour[g];
    const double w = weight[g];
    // OF7 LDU: upper[f] is coeff on psi_nb in row owner, lower[f] on psi_own in row nb.
    // upwind: flux = phi*(w*psi_o + (1-w)*psi_n) out of owner;
    //   row owner: diag += w*phi, upper += (1-w)*phi
    //   row nb:    diag += -(1-w)*phi, lower += -w*phi
    A.upper[g] = (1.0 - w) * phi[g];
    A.lower[g] = -w * phi[g];
    atomicAdd(&A.diag[o], -A.lower[g]);
    atomicAdd(&A.diag[n], -A.upper[g]);
}

__global__ void kFvmDivBndVKernel(const Mesh m, const FvPatchDev* dp,
                                  const double* phi, const VectorField f,
                                  LduVectorMatrix A, int pi)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= dp[pi].nFaces) return;
    const int c = dp[pi].faceCells[j];
    const int g = dp[pi].startFace + j;
    const double phib = phi[g];
    if (dp[pi].kind == 1)
    {
        atomicAdd(&A.diag[c], phib);
        atomicAdd(&A.bndDiag[c], phib);
        atomicAdd(&A.bndDiagAbs[c], fabs(phib));
    }
    else if (dp[pi].kind == 2)  // cyclic coupled
    {
        const double w = dp[pi].weight[j];
        atomicAdd(&A.diag[c], phib * w);
        atomicAdd(&A.bndCoupled[c], phib * w);
        atomicAdd(&A.bndOff[c], fabs(phib * (1.0 - w)));
        const int bi = g - m.nInternalFaces;
        const double* nbv = f.bn ? (f.bn + 3 * bi) : (f.b + 3 * bi);
        for (int k = 0; k < 3; ++k)
            atomicAdd(&A.source[3 * c + k], -phib * (1.0 - w) * nbv[k]);
    }
    else
    {
        for (int k = 0; k < 3; ++k)
            atomicAdd(&A.source[3 * c + k], -phib * f.b[3 * (g - m.nInternalFaces) + k]);
    }
}

__global__ void kFvmDivLUCorrVKernel(const Mesh m, const double* phi,
                                    const VectorField f, const double* t, LduVectorMatrix A)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= m.nInternalFaces) return;
    const int o = m.owner[g], n = m.neighbour[g];
    const int up = phi[g] >= 0.0 ? o : n;
    double d[3];
    for (int k = 0; k < 3; ++k) d[k] = m.cf[3 * g + k] - m.cellC[3 * up + k];
    double corr[3];
    for (int r = 0; r < 3; ++r)
        corr[r] = d[0] * t[9 * up + 3 * r] + d[1] * t[9 * up + 3 * r + 1] + d[2] * t[9 * up + 3 * r + 2];
    for (int k = 0; k < 3; ++k)
    {
        atomicAdd(&A.source[3 * o + k],  phi[g] * corr[k]);
        atomicAdd(&A.source[3 * n + k], -phi[g] * corr[k]);
    }
}

// laplacian internal: symmetric K on upper/lower + explicit non-orth corr.
__global__ void kFvmLapIKernel(const Mesh m, const double* gamma, const ScalarField f,
                               const double* grad, LduMatrix A)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= m.nInternalFaces) return;
    const int o = m.owner[g], n = m.neighbour[g];
    const double gammaMagSf = gamma[g] * m.magSf[g];
    const double K = gammaMagSf * m.nonOrthDeltaCoeff[g];
    A.upper[g] = K;
    A.lower[g] = K;
    atomicAdd(&A.diag[o], -K);
    atomicAdd(&A.diag[n], -K);

    double gf[3];
    for (int k = 0; k < 3; ++k)
        gf[k] = m.weight[g] * grad[3 * o + k] + (1.0 - m.weight[g]) * grad[3 * n + k];
    const double cf = gammaMagSf * vdot3(m.corr + 3 * g, gf);
    atomicAdd(&A.source[o], -cf);
    atomicAdd(&A.source[n],  cf);
}

// laplacian boundary.
__global__ void kFvmLapBndKernel(const Mesh m, const FvPatchDev* dp,
                                 const double* gamma, const ScalarField f,
                                 const double* grad, LduMatrix A, int pi)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= dp[pi].nFaces) return;
    const int c = dp[pi].faceCells[j];
    const int g = dp[pi].startFace + j;
    const double gammaMagSf = gamma[g] * m.magSf[g];
    const double cf = gammaMagSf * vdot3(dp[pi].corr + 3 * j, grad + 3 * c);
    if (dp[pi].kind == 1)   // zeroGradient: no matrix/source boundary coeffs
    {
        atomicAdd(&A.source[c], -cf);
        return;
    }
    const double Kb = gammaMagSf * dp[pi].deltaCoeff[j];
    if (dp[pi].kind == 2)   // cyclic: OF coupled boundary (iCoeff=-Kb, pCoeff=-Kb)
    {
        atomicAdd(&A.diag[c], -Kb);            // addBoundaryDiag iCoeff
        atomicAdd(&A.bndOff[c], Kb);           // relax sumOff += |pCoeff|
        atomicAdd(&A.bndCoupled[c], -Kb);      // H()/boundaryDiag bookkeeping
        const int bi = g - m.nInternalFaces;
        const double nbv = f.bn ? f.bn[bi] : f.b[bi];
        const double bs = -Kb * nbv; // boundaryCoeffs*pnf (cyclic coupled neighbour field)
        atomicAdd(&A.source[c], bs);
        atomicAdd(&A.bndSrc[c], bs);
        atomicAdd(&A.source[c], -cf);          // non-orth correction: internal explicit, not bndSrc
        return;
    }
    // non-coupled Dirichlet (fixedValue): iCoeff=-Kb, boundaryCoeffs=-Kb*value
    atomicAdd(&A.diag[c], -Kb);
    atomicAdd(&A.bndDiag[c], -Kb);
    atomicAdd(&A.bndDiagAbs[c], Kb);
    const double bs = -Kb * f.b[g - m.nInternalFaces];
    atomicAdd(&A.source[c], bs);
    atomicAdd(&A.bndSrc[c], bs);
    atomicAdd(&A.source[c], -cf);          // non-orth correction: internal explicit, not bndSrc
}

// laplacian face flux for pEqn.flux()
__global__ void kFvmLapFluxIKernel(const Mesh m, const FvPatchDev* dp,
                                  const double* gamma, const ScalarField f,
                                  const double* grad, double* out)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= m.nInternalFaces) return;
    const int o = m.owner[g], n = m.neighbour[g];
    const double gammaMagSf = gamma[g] * m.magSf[g];
    double gf[3];
    for (int k = 0; k < 3; ++k)
        gf[k] = m.weight[g] * grad[3 * o + k] + (1.0 - m.weight[g]) * grad[3 * n + k];
    out[g] = gammaMagSf * m.nonOrthDeltaCoeff[g] * (f.c[n] - f.c[o])
           + gammaMagSf * vdot3(m.corr + 3 * g, gf);
}

__global__ void kFvmLapFluxBndKernel(const Mesh m, const FvPatchDev* dp,
                                    const double* gamma, const ScalarField f,
                                    const double* grad, double* out, int pi)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= dp[pi].nFaces) return;
    const int c = dp[pi].faceCells[j];
    const int g = dp[pi].startFace + j;
    const double gammaMagSf = gamma[g] * m.magSf[g];
    if (dp[pi].kind == 1)
    {
        out[g] = 0.0;
    }
    else
    {
        out[g] = gammaMagSf * dp[pi].deltaCoeff[j] * (f.b[g - m.nInternalFaces] - f.c[c]);
    }
}

// div(phi,f) Gauss-linear face flux for pEqn.flux() (transonic)
__global__ void kFvmDivFluxIKernel(const Mesh m, const double* phi, const double* weight,
                                   const ScalarField f, double* out)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= m.nInternalFaces) return;
    const int o = m.owner[g], n = m.neighbour[g];
    const double w = weight[g];
    out[g] = phi[g] * (w * f.c[o] + (1.0 - w) * f.c[n]);
}

__global__ void kFvmDivFluxBndKernel(const Mesh m, const FvPatchDev* dp,
                                     const double* phi, const ScalarField f,
                                     double* out, int pi)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= dp[pi].nFaces) return;
    const int c = dp[pi].faceCells[j];
    const int g = dp[pi].startFace + j;
    const double phib = phi[g];
    if (dp[pi].kind == 1)          // zeroGradient: face value = cell value
        out[g] = phib * f.c[c];
    else if (dp[pi].kind == 2)     // cyclic coupled
    {
        const double w = dp[pi].weight[j];
        out[g] = phib * (w * f.c[c] + (1.0 - w) * f.b[g - m.nInternalFaces]);
    }
    else                           // Dirichlet
        out[g] = phib * f.b[g - m.nInternalFaces];
}

// relax: sumOff accumulation from internal faces.
__global__ void kRelaxSumOffKernel(const Mesh m, const LduMatrix A, double* sumOff)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= m.nInternalFaces) return;
    const int o = m.owner[g], n = m.neighbour[g];
    // OF lduMatrix::sumMagOffDiag: sumOff[u(neigh)] += |lower|; sumOff[l(owner)] += |upper|
    atomicAdd(&sumOff[o], fabs(A.upper[g]));
    atomicAdd(&sumOff[n], fabs(A.lower[g]));
}

__global__ void kRelaxSumOffVKernel(const Mesh m, const LduVectorMatrix A, double* sumOff)
{
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= m.nInternalFaces) return;
    const int o = m.owner[g], n = m.neighbour[g];
    // OF lduMatrix::sumMagOffDiag: sumOff[u(neigh)] += |lower|; sumOff[l(owner)] += |upper|
    atomicAdd(&sumOff[o], fabs(A.upper[g]));
    atomicAdd(&sumOff[n], fabs(A.lower[g]));
}

__global__ void kRelaxKernel(LduMatrix A, double alphaInv, const ScalarField f,
                             const double* sumOff)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= f.nCells) return;
    const double bd = A.bndDiag ? A.bndDiag[c] : 0.0;
    const double bdAbs = A.bndDiagAbs ? A.bndDiagAbs[c] : 0.0;
    const double D1 = A.diag[c] - bd + bdAbs;
    const double so = sumOff[c] + (A.bndOff ? A.bndOff[c] : 0.0);
    const double D2 = fmax(fabs(D1), so);
    const double D3 = D2 * alphaInv;
    A.source[c] += (D3 - A.diag[c]) * f.c[c];
    A.diag[c] = D3;
}

__global__ void kRelaxVKernel(LduVectorMatrix A, double alphaInv, const VectorField f,
                              const double* sumOff)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= f.nCells) return;
    const double bd = A.bndDiag ? A.bndDiag[c] : 0.0;
    const double bdAbs = A.bndDiagAbs ? A.bndDiagAbs[c] : 0.0;
    const double D1 = A.diag[c] - bd + bdAbs;
    const double so = sumOff[c] + (A.bndOff ? A.bndOff[c] : 0.0);
    const double D2 = fmax(fabs(D1), so);
    const double D3 = D2 * alphaInv;
    for (int k = 0; k < 3; ++k)
        A.source[3 * c + k] += (D3 - A.diag[c]) * f.c[3 * c + k];
    A.diag[c] = D3;
}

__global__ void kAddCellKernel(const Mesh m, const double* cellField, LduMatrix A, double sign)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= m.nCells) return;
    A.source[c] += sign * m.vol[c] * cellField[c];
}

__global__ void kAddCellVKernel(const Mesh m, const double* cellField, LduVectorMatrix A, double sign)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= m.nCells) return;
    for (int k = 0; k < 3; ++k)
        A.source[3 * c + k] += sign * m.vol[c] * cellField[3 * c + k];
}

}  // namespace

// ===========================================================================
// implicit launchers
// ===========================================================================

void kZeroLdu(const Mesh& m, LduMatrix& A)
{
    A.diag = devAllocN<double>(m.nCells);
    A.upper = devAllocN<double>(m.nInternalFaces);
    A.lower = devAllocN<double>(m.nInternalFaces);
    A.source = devAllocN<double>(m.nCells);
    A.bndDiag = devAllocN<double>(m.nCells);
    A.bndDiagAbs = devAllocN<double>(m.nCells);
    A.bndOff = devAllocN<double>(m.nCells);
    A.bndCoupled = devAllocN<double>(m.nCells);
    A.bndSrc = devAllocN<double>(m.nCells);
    kZeroLduKernel<<<nGrid(std::max(m.nCells, m.nInternalFaces)), kBlock>>>(m, A);
}

void kZeroLduV(const Mesh& m, LduVectorMatrix& A)
{
    A.diag = devAllocN<double>(m.nCells);
    A.upper = devAllocN<double>(m.nInternalFaces);
    A.lower = devAllocN<double>(m.nInternalFaces);
    A.source = devAllocN<double>(3 * m.nCells);
    A.bndDiag = devAllocN<double>(m.nCells);
    A.bndDiagAbs = devAllocN<double>(m.nCells);
    A.bndOff = devAllocN<double>(m.nCells);
    A.bndCoupled = devAllocN<double>(m.nCells);
    kZeroLduVKernel<<<nGrid(std::max(m.nCells, m.nInternalFaces)), kBlock>>>(m, A);
}

void kFvmDdt(const Mesh& m, const double* rhoCells, double dt,
             const ScalarField& fOld, LduMatrix& A)
{
    const double dtInv = dt > 0.0 ? 1.0 / dt : 0.0;
    kFvmDdtKernel<<<nGrid(m.nCells), kBlock>>>(m, rhoCells, dtInv, fOld, A);
}

void kFvmDdtV(const Mesh& m, const double* rhoCells, double dt,
              const VectorField& fOld, LduVectorMatrix& A)
{
    const double dtInv = dt > 0.0 ? 1.0 / dt : 0.0;
    kFvmDdtVKernel<<<nGrid(m.nCells), kBlock>>>(m, rhoCells, dtInv, fOld, A);
}

void kFvmDivLU(const Mesh& m, const FvPatchDev* dp, const double* phiFaces,
               const ScalarField& f, const double* gradCells, LduMatrix& A)
{
    double* uw = devAllocN<double>(m.nInternalFaces);
    kUpwindWeightKernel<<<nGrid(m.nInternalFaces), kBlock>>>(m, phiFaces, uw);
    kFvmDivIKernel<<<nGrid(m.nInternalFaces), kBlock>>>(m, phiFaces, uw, A);
    devFree(uw);
    for (int pi = 0; pi < m.nPatches(); ++pi)
        kFvmDivBndKernel<<<nGrid(fvHostPatches()[pi].nFaces), kBlock>>>(m, dp, phiFaces, f, A, pi);
    kFvmDivLUCorrKernel<<<nGrid(m.nInternalFaces), kBlock>>>(m, phiFaces, f, gradCells, A);
}

void kFvmDivLUV(const Mesh& m, const FvPatchDev* dp, const double* phiFaces,
                const VectorField& f, const double* gradTensors, LduVectorMatrix& A)
{
    double* uw = devAllocN<double>(m.nInternalFaces);
    kUpwindWeightKernel<<<nGrid(m.nInternalFaces), kBlock>>>(m, phiFaces, uw);
    kFvmDivIVKernel<<<nGrid(m.nInternalFaces), kBlock>>>(m, phiFaces, uw, A);
    devFree(uw);
    for (int pi = 0; pi < m.nPatches(); ++pi)
        kFvmDivBndVKernel<<<nGrid(fvHostPatches()[pi].nFaces), kBlock>>>(m, dp, phiFaces, f, A, pi);
    kFvmDivLUCorrVKernel<<<nGrid(m.nInternalFaces), kBlock>>>(m, phiFaces, f, gradTensors, A);
}

void kFvmDivLinear(const Mesh& m, const FvPatchDev* dp, const double* phiFaces,
                   const ScalarField& f, LduMatrix& A)
{
    kFvmDivIKernel<<<nGrid(m.nInternalFaces), kBlock>>>(m, phiFaces, m.weight, A);
    for (int pi = 0; pi < m.nPatches(); ++pi)
        kFvmDivBndKernel<<<nGrid(fvHostPatches()[pi].nFaces), kBlock>>>(m, dp, phiFaces, f, A, pi);
}

void kFvmLaplacianCorrected(const Mesh& m, const FvPatchDev* dp,
                            const double* gammaFaces, const ScalarField& f, LduMatrix& A)
{
    // Non-orthogonal explicit correction uses fvc::grad(f) (Gauss linear),
    // matching gaussLaplacianScheme::fvmLaplacian -> correctedSnGrad.
    double* grad = devAllocN<double>(3 * m.nCells);
    kGradS(m, dp, f, grad, false);
    kFvmLapIKernel<<<nGrid(m.nInternalFaces), kBlock>>>(m, gammaFaces, f, grad, A);
    for (int pi = 0; pi < m.nPatches(); ++pi)
        kFvmLapBndKernel<<<nGrid(fvHostPatches()[pi].nFaces), kBlock>>>(m, dp, gammaFaces, f, grad, A, pi);
    devFree(grad);
}

void kFvmLaplacianFlux(const Mesh& m, const FvPatchDev* dp,
                       const double* gammaFaces, const ScalarField& f,
                       const double* gradCells, double* outFlux)
{
    kFvmLapFluxIKernel<<<nGrid(m.nInternalFaces), kBlock>>>(m, dp, gammaFaces, f, gradCells, outFlux);
    for (int pi = 0; pi < m.nPatches(); ++pi)
        kFvmLapFluxBndKernel<<<nGrid(fvHostPatches()[pi].nFaces), kBlock>>>(m, dp, gammaFaces, f, gradCells, outFlux, pi);
}

void kFvmDivLinearFlux(const Mesh& m, const FvPatchDev* dp, const double* phiFaces,
                       const ScalarField& f, double* outFlux)
{
    kFvmDivFluxIKernel<<<nGrid(m.nInternalFaces), kBlock>>>(m, phiFaces, m.weight, f, outFlux);
    for (int pi = 0; pi < m.nPatches(); ++pi)
        kFvmDivFluxBndKernel<<<nGrid(fvHostPatches()[pi].nFaces), kBlock>>>(m, dp, phiFaces, f, outFlux, pi);
}

void kRelaxMatrix(const Mesh& m, LduMatrix& A, double alpha, const ScalarField& f)
{
    const double alphaInv = alpha > 0.0 ? 1.0 / alpha : 1.0;
    double* sumOff = devAllocN<double>(f.nCells);
    kZeroD<<<nGrid(f.nCells), kBlock>>>(sumOff, f.nCells);
    kRelaxSumOffKernel<<<nGrid(m.nInternalFaces), kBlock>>>(m, A, sumOff);
    kRelaxKernel<<<nGrid(f.nCells), kBlock>>>(A, alphaInv, f, sumOff);
    devFree(sumOff);
}

void kRelaxMatrixV(const Mesh& m, LduVectorMatrix& A, double alpha, const VectorField& f)
{
    const double alphaInv = alpha > 0.0 ? 1.0 / alpha : 1.0;
    double* sumOff = devAllocN<double>(f.nCells);
    kZeroD<<<nGrid(f.nCells), kBlock>>>(sumOff, f.nCells);
    kRelaxSumOffVKernel<<<nGrid(m.nInternalFaces), kBlock>>>(m, A, sumOff);
    kRelaxVKernel<<<nGrid(f.nCells), kBlock>>>(A, alphaInv, f, sumOff);
    devFree(sumOff);
}

void kAddCellFieldSource(const Mesh& m, const double* cellField, LduMatrix& A, double sign)
{
    kAddCellKernel<<<nGrid(m.nCells), kBlock>>>(m, cellField, A, sign);
}

void kAddCellFieldSourceV(const Mesh& m, const double* cellField3, LduVectorMatrix& A, double sign)
{
    kAddCellVKernel<<<nGrid(m.nCells), kBlock>>>(m, cellField3, A, sign);
}

}  // namespace ws
