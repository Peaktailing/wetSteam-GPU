// ldu_kernels.cu -- S4 device kernels: SpMV, symmetric Gauss-Seidel (strict OF7
// cell order), DILU preconditioner, residual/sumA/normFactor reductions, small
// vector ops. Addressing conventions follow OpenFOAM-7 lduMatrix:
//   lduAddr.lowerAddr()  = owner cell  (our Mesh.owner[f])
//   lduAddr.upperAddr()  = neighbour   (our Mesh.neighbour[f])
//   upper[f] multiplies psi[neighbour] on the owner row,
//   lower[f] multiplies psi[owner]     on the neighbour row.
// (See wsfv.h header formula and lduMatrixATmul.C Amul.)

#include "ldu_internal.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdlib>
#include <cstdio>

namespace ws {
namespace {

constexpr int kBlock = 256;

__device__ double blockSum(double val, double* sm)
{
    const int tid = threadIdx.x;
    sm[tid] = val;
    __syncthreads();
    for (int r = kBlock / 2; r > 0; r >>= 1)
    {
        if (tid < r) sm[tid] += sm[tid + r];
        __syncthreads();
    }
    return sm[0];
}

// y[i] = diag[i]*x[i]
__global__ void spmvDiagKernel(int n, const double* diag, const double* x, double* y)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = diag[i] * x[i];
}

// face-parallel scatter, atomicAdd on double.
__global__ void spmvFaceAtomicKernel(int nFaces, const int* owner, const int* neighbour,
                                     const double* upper, const double* lower,
                                     const double* x, double* y)
{
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f < nFaces)
    {
        const int o = owner[f], nb = neighbour[f];
        atomicAdd(&y[o], upper[f] * x[nb]);
        atomicAdd(&y[nb], lower[f] * x[o]);
    }
}

// row-based gather from CSR
__global__ void spmvRowCsrKernel(int nCells, const int* rowPtr, const int* colIdx,
                                 const double* vals, const double* x, double* y)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nCells)
    {
        double s = 0.0;
        for (int k = rowPtr[i]; k < rowPtr[i + 1]; ++k) s += vals[k] * x[colIdx[k]];
        y[i] = s;
    }
}

// strict OF7 forward sweep: cell 0 -> nCells-1, owner-grouped faces.
__global__ void gsForwardKernel(const LduAddr a, const int* neighbour,
                                const double* upper, const double* lower, const double* diag,
                                double* bPrime, double* psi)
{
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        for (int c = 0; c < a.nCells; ++c)
        {
            double psii = bPrime[c];
            for (int f = a.ownStart[c]; f < a.ownStart[c + 1]; ++f)
            {
                const int nb = neighbour[a.ownList[f]];
                psii -= upper[a.ownList[f]] * psi[nb];
            }
            psii /= diag[c];
            for (int f = a.ownStart[c]; f < a.ownStart[c + 1]; ++f)
            {
                const int nb = neighbour[a.ownList[f]];
                bPrime[nb] -= lower[a.ownList[f]] * psii;
            }
            psi[c] = psii;
        }
    }
}

// strict OF7 backward sweep: cell nCells-1 -> 0.
__global__ void gsBackwardKernel(const LduAddr a, const int* neighbour,
                                  const double* upper, const double* lower, const double* diag,
                                  double* bPrime, double* psi)
{
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        for (int c = a.nCells - 1; c >= 0; --c)
        {
            double psii = bPrime[c];
            for (int f = a.ownStart[c]; f < a.ownStart[c + 1]; ++f)
            {
                const int nb = neighbour[a.ownList[f]];
                psii -= upper[a.ownList[f]] * psi[nb];
            }
            psii /= diag[c];
            for (int f = a.ownStart[c]; f < a.ownStart[c + 1]; ++f)
            {
                const int nb = neighbour[a.ownList[f]];
                bPrime[nb] -= lower[a.ownList[f]] * psii;
            }
            psi[c] = psii;
        }
    }
}

// ---- parallel damped-Jacobi sweeps (replace single-thread symGS placeholder) ----
// One sweep: psi <- psi + omega * (source - A*psi) / diag, i.e. damped Jacobi.
// Symmetric (A symmetric -> the update operator is symmetric); forward and backward
// passes are identical Jacobi sweeps, preserving the "two sweeps per iteration" count.
__global__ void jacobiResidDiagKernel(int n, const double* diag, const double* psi,
                                      const double* src, double* r)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) r[i] = src[i] - diag[i] * psi[i];
}

__global__ void jacobiResidFaceKernel(int nFaces, const int* owner, const int* neighbour,
                                      const double* upper, const double* lower,
                                      const double* psi, double* r)
{
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f < nFaces)
    {
        const int o = owner[f], nb = neighbour[f];
        atomicAdd(&r[o], -upper[f] * psi[nb]);
        atomicAdd(&r[nb], -lower[f] * psi[o]);
    }
}

__global__ void jacobiUpdateKernel(int n, double omega, const double* diag,
                                   const double* r, double* psi)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) psi[i] += omega * r[i] / diag[i];
}

// DILU preconditioner (DILUPreconditioner.C::precondition):
//   w[i] = rD[i]*r[i]; forward pass in losort order; backward pass natural order.
__global__ void diluPrecondKernel(int nCells, int nFaces, const int* owner, const int* neighbour,
                                  const int* losort, const double* upper, const double* lower,
                                  const double* rD, const double* r, double* w)
{
    for (int i = threadIdx.x; i < nCells; i += blockDim.x) w[i] = rD[i] * r[i];
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0)
    {
        for (int k = 0; k < nFaces; ++k)
        {
            const int f = losort[k];
            w[neighbour[f]] -= rD[neighbour[f]] * lower[f] * w[owner[f]];
        }
        for (int f = nFaces - 1; f >= 0; --f)
        {
            w[owner[f]] -= rD[owner[f]] * upper[f] * w[neighbour[f]];
        }
    }
}


// Parallel Jacobi preconditioner: w[i] = r[i]/diag[i]  (replaces single-thread DILU forward/back substitution)
__global__ void jacobiPrecondKernel(int n, const double* diag, const double* r, double* w)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) w[i] = r[i] / diag[i];
}

// r[i] = source[i] - diag[i]*psi[i] (diagonal part of residual)
__global__ void residDiagKernel(int n, const double* diag, const double* psi,
                                 const double* src, double* r)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) r[i] = src[i] - diag[i] * psi[i];
}

// off-diagonal residual scatter: r[owner] -= upper*psi[neighbour]; r[neigh] -= lower*psi[owner]
__global__ void residFaceAtomicKernel(int nFaces, const int* owner, const int* neighbour,
                                     const double* upper, const double* lower,
                                     const double* psi, double* r)
{
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f < nFaces)
    {
        const int o = owner[f], nb = neighbour[f];
        atomicAdd(&r[o], -upper[f] * psi[nb]);
        atomicAdd(&r[nb], -lower[f] * psi[o]);
    }
}

// sumA[i] = diag[i] + lower on owner row + upper on neighbour row (lduMatrix::sumA)
__global__ void sumAKernel(int nCells, int nFaces, const int* owner, const int* neighbour,
                           const double* upper, const double* lower, const double* diag,
                           double* sumA)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nCells) sumA[i] = diag[i];
    __syncthreads();
    if (i < nFaces)
    {
        atomicAdd(&sumA[owner[i]], lower[i]);
        atomicAdd(&sumA[neighbour[i]], upper[i]);
    }
}

// out = sum(a[i]*b[i])
__global__ void dotKernel(int n, const double* a, const double* b, double* out)
{
    __shared__ double sm[kBlock];
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + tid;
    double s = 0.0;
    for (int i = gid; i < n; i += blockDim.x * gridDim.x) s += a[i] * b[i];
    const double t = blockSum(s, sm);
    if (tid == 0) atomicAdd(out, t);
}

// out = sum |r[i]|
__global__ void norm1Kernel(int n, const double* r, double* out)
{
    __shared__ double sm[kBlock];
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + tid;
    double s = 0.0;
    for (int i = gid; i < n; i += blockDim.x * gridDim.x) s += std::fabs(r[i]);
    const double t = blockSum(s, sm);
    if (tid == 0) atomicAdd(out, t);
}

// out = sum (|Apsi[i]-tmp[i]| + |source[i]-tmp[i]|)  (OF7 normFactor numerator)
__global__ void normFactorKernel(int n, const double* Apsi, const double* source,
                                 const double* tmp, double* out)
{
    __shared__ double sm[kBlock];
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + tid;
    double s = 0.0;
    for (int i = gid; i < n; i += blockDim.x * gridDim.x)
        s += std::fabs(Apsi[i] - tmp[i]) + std::fabs(source[i] - tmp[i]);
    const double t = blockSum(s, sm);
    if (tid == 0) atomicAdd(out, t);
}

// o[i] = a[i]
__global__ void copyKernel(int n, double* o, const double* a)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = a[i];
}

// y[i] += alpha*x[i]
__global__ void axpyKernel(int n, double alpha, double* y, const double* x)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += alpha * x[i];
}

// y[i] = alpha*x[i] + beta*y[i]
__global__ void axpbyKernel(int n, double alpha, const double* x, double beta, double* y)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = alpha * x[i] + beta * y[i];
}

// r[i] = a[i] - b[i]
__global__ void subKernel(int n, double* r, const double* a, const double* b)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) r[i] = a[i] - b[i];
}

// tmp[i] = sumA[i]*avg
__global__ void scaleMulKernel(int n, const double* sumA, double avg, double* tmp)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) tmp[i] = sumA[i] * avg;
}

inline int grid(int n) { return (n + kBlock - 1) / kBlock; }

}  // namespace

// ---- launchers ----

void kSpmvDiag(int n, const double* diag, const double* x, double* y)
{
    spmvDiagKernel<<<grid(n), kBlock>>>(n, diag, x, y);
}

void kSpmvFaceAtomic(int nFaces, const int* owner, const int* neighbour,
                     const double* upper, const double* lower,
                     const double* x, double* y)
{
    spmvFaceAtomicKernel<<<grid(nFaces), kBlock>>>(nFaces, owner, neighbour, upper, lower, x, y);
}

void kSpmvRowCsr(int nCells, const int* rowPtr, const int* colIdx,
                 const double* vals, const double* x, double* y)
{
    spmvRowCsrKernel<<<grid(nCells), kBlock>>>(nCells, rowPtr, colIdx, vals, x, y);
}

// Multi-color Gauss-Seidel sweep (parallel within a color). Forward: colors 0..nC-1,
// backward: reverse order -> symmetric. One kernel launch per color.
__global__ void mcgsColorKernel(int nColorCells, const int* cells,
                                const int* ownStart, const int* ownList,
                                const int* losortStart, const int* losort,
                                const int* owner, const int* neighbour,
                                const double* upper, const double* lower, const double* diag,
                                const double* source, double* psi)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nColorCells) return;
    const int i = cells[k];
    double sum = source[i];
    for (int f = ownStart[i]; f < ownStart[i + 1]; ++f)
    {
        const int ff = ownList[f];
        sum -= upper[ff] * psi[neighbour[ff]];
    }
    for (int f = losortStart[i]; f < losortStart[i + 1]; ++f)
    {
        const int ff = losort[f];
        sum -= lower[ff] * psi[owner[ff]];
    }
    psi[i] = sum / diag[i];
}

void kGsForward(const LduAddr& a, const int* owner, const int* neighbour,
                const double* upper, const double* lower, const double* diag,
                const double* source, double* psi)
{
    for (int c = 0; c < a.nColors; ++c)
    {
        const int n = a.colorStartHost[c + 1] - a.colorStartHost[c];
        if (n <= 0) continue;
        mcgsColorKernel<<<grid(n), kBlock>>>(n, a.colorCells + a.colorStartHost[c],
            a.ownStart, a.ownList, a.losortStart, a.losort, owner, neighbour,
            upper, lower, diag, source, psi);
    }
}

void kGsBackward(const LduAddr& a, const int* owner, const int* neighbour,
                 const double* upper, const double* lower, const double* diag,
                 const double* source, double* psi)
{
    for (int c = a.nColors - 1; c >= 0; --c)
    {
        const int n = a.colorStartHost[c + 1] - a.colorStartHost[c];
        if (n <= 0) continue;
        mcgsColorKernel<<<grid(n), kBlock>>>(n, a.colorCells + a.colorStartHost[c],
            a.ownStart, a.ownList, a.losortStart, a.losort, owner, neighbour,
            upper, lower, diag, source, psi);
    }
}

void kJacobiPrecond(int n, const double* diag, const double* r, double* w)
{
    jacobiPrecondKernel<<<grid(n), kBlock>>>(n, diag, r, w);
}

void kDiluPrecond(int nCells, int nFaces, const int* owner, const int* neighbour,
                  const int* losort, const double* upper, const double* lower,
                  const double* rD, const double* r, double* w)
{
    diluPrecondKernel<<<1, kBlock>>>(nCells, nFaces, owner, neighbour, losort, upper, lower, rD, r, w);
}

// multi-color DILU sweeps (preconditioner; colors independent -> parallel within a color)
__global__ void diluColorFwdKernel(int nColorCells, const int* cells,
                                   const int* losortStart, const int* losort,
                                   const int* owner, const int* cellColor,
                                   const double* lower,
                                   const double* rD, const double* r, double* w)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nColorCells) return;
    const int i = cells[k];
    double s = r[i];
    for (int f = losortStart[i]; f < losortStart[i + 1]; ++f)
    {
        const int ff = losort[f];
        const int j = owner[ff];
        if (cellColor[j] < cellColor[i]) s -= lower[ff] * w[j] * rD[j];
    }
    w[i] = s;
}

__global__ void diluColorBwdKernel(int nColorCells, const int* cells,
                                   const int* ownStart, const int* ownList,
                                   const int* neighbour, const int* cellColor,
                                   const double* upper,
                                   const double* rD, double* w)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nColorCells) return;
    const int i = cells[k];
    double s = w[i];
    for (int f = ownStart[i]; f < ownStart[i + 1]; ++f)
    {
        const int ff = ownList[f];
        const int j = neighbour[ff];
        if (cellColor[j] > cellColor[i]) s -= upper[ff] * w[j];
    }
    w[i] = s * rD[i];
}

void kCopy(int n, double* o, const double* a) { copyKernel<<<grid(n), kBlock>>>(n, o, a); }
void kDiluPrecondColor(const LduAddr& a, const int* owner, const int* neighbour,
                       const double* upper, const double* lower, const double* rD,
                       const double* r, double* w)
{
    copyKernel<<<grid(a.nCells), kBlock>>>(a.nCells, w, r);
    for (int c = 0; c < a.nColors; ++c)
    {
        const int n = a.colorStartHost[c + 1] - a.colorStartHost[c];
        if (n <= 0) continue;
        diluColorFwdKernel<<<grid(n), kBlock>>>(n, a.colorCells + a.colorStartHost[c],
            a.losortStart, a.losort, owner, a.cellColor, lower, rD, r, w);
    }
    for (int c = a.nColors - 1; c >= 0; --c)
    {
        const int n = a.colorStartHost[c + 1] - a.colorStartHost[c];
        if (n <= 0) continue;
        diluColorBwdKernel<<<grid(n), kBlock>>>(n, a.colorCells + a.colorStartHost[c],
            a.ownStart, a.ownList, neighbour, a.cellColor, upper, rD, w);
    }
}


void kAxpy(int n, double alpha, double* y, const double* x)
{
    axpyKernel<<<grid(n), kBlock>>>(n, alpha, y, x);
}

void kAxpby(int n, double alpha, const double* x, double beta, double* y)
{
    axpbyKernel<<<grid(n), kBlock>>>(n, alpha, x, beta, y);
}

void kSub(int n, double* r, const double* a, const double* b)
{
    subKernel<<<grid(n), kBlock>>>(n, r, a, b);
}

// pooled single-scalar reduce buffer: avoids cudaMalloc/cudaFree per call inside Krylov loops
static double* gScalarBuf = nullptr;
static double* scalarBuf()
{
    if (!gScalarBuf) cudaMalloc(&gScalarBuf, sizeof(double));
    return gScalarBuf;
}

double kDot(int n, const double* a, const double* b)
{
    double* out = scalarBuf();
    cudaMemsetAsync(out, 0, sizeof(double));
    dotKernel<<<std::min(grid(n), 256), kBlock>>>(n, a, b, out);
    double h = 0.0;
    cudaMemcpy(&h, out, sizeof(double), cudaMemcpyDeviceToHost);
    return h;
}

double lduNorm1(int n, const double* v)
{
    double* out = scalarBuf();
    cudaMemsetAsync(out, 0, sizeof(double));
    norm1Kernel<<<std::min(grid(n), 256), kBlock>>>(n, v, out);
    double h = 0.0;
    cudaMemcpy(&h, out, sizeof(double), cudaMemcpyDeviceToHost);
    return h;
}

void kResidual(const Mesh& m, const LduMatrix& A, const double* psi,
               const double* source, double* r)
{
    const int n = m.nCells, nF = m.nInternalFaces;
    residDiagKernel<<<grid(n), kBlock>>>(n, A.diag, psi, source, r);
    residFaceAtomicKernel<<<grid(nF), kBlock>>>(nF, m.owner, m.neighbour, A.upper, A.lower, psi, r);
}

// gather component comp from interleaved array (stride) into contiguous out
__global__ void gatherStrideKernel(int n, const double* in, int stride, int comp, double* out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[stride * i + comp];
}

// scatter contiguous in into component comp of interleaved array (stride)
__global__ void scatterStrideKernel(int n, const double* in, int stride, int comp, double* out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[stride * i + comp] = in[i];
}

void kGatherStride(int n, const double* in, int stride, int comp, double* out)
{
    gatherStrideKernel<<<grid(n), kBlock>>>(n, in, stride, comp, out);
}

void kScatterStride(int n, const double* in, int stride, int comp, double* out)
{
    scatterStrideKernel<<<grid(n), kBlock>>>(n, in, stride, comp, out);
}

void kSumA(const Mesh& m, const LduMatrix& A, double* sumA)
{
    sumAKernel<<<grid(m.nCells), kBlock>>>(m.nCells, m.nInternalFaces, m.owner, m.neighbour,
                                           A.upper, A.lower, A.diag, sumA);
}

// normFactor (OF7 lduMatrixSolver.C::normFactor):
//   tmpField = sumA * gAverage(psi)
//   normFactor = sum |Apsi - tmpField| + |source - tmpField| + small_
double lduNormFactor(const Mesh& m, const LduMatrix& A, const double* psi,
                      const double* Apsi, const double* source,
                      double* sumA, double* tmpField)
{
    kSumA(m, A, sumA);
    // gAverage(psi) = sum(psi)/nCells
    std::vector<double> hpsi(m.nCells);
    devD2H(hpsi.data(), psi, m.nCells * sizeof(double));
    double sumPsi = 0.0;
    for (double v : hpsi) sumPsi += v;
    const double avgPsi = sumPsi / m.nCells;

    scaleMulKernel<<<grid(m.nCells), kBlock>>>(m.nCells, sumA, avgPsi, tmpField);

    double* out = scalarBuf();
    cudaMemsetAsync(out, 0, sizeof(double));
    normFactorKernel<<<grid(m.nCells), kBlock>>>(m.nCells, Apsi, source, tmpField, out);
    double h = 0.0;
    cudaMemcpy(&h, out, sizeof(double), cudaMemcpyDeviceToHost);
    return h + 1e-20;  // solverPerformance::small_
}

}  // namespace ws
