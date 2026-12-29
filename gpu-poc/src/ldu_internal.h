// ldu_internal.h -- internal addressing / launcher declarations shared between
// ldu.cpp (host orchestration, g++) and ldu_kernels.cu (CUDA kernels, nvcc).
// Not part of the public wsfv.h interface.
#ifndef WSFV_LDU_INTERNAL_H
#define WSFV_LDU_INTERNAL_H

#include "wsfv.h"

namespace ws {

// Owner/neighbour-grouped face addressing, mirroring OF7 lduAddressing:
//   ownStart/ownList : faces grouped by owner cell  (ownerStartAddr)
//   losort           : faces grouped by neighbour cell (losortAddr)
// Device arrays; allocated/freed by lduBuildAddr / lduFreeAddr.
struct LduAddr {
    int nCells = 0, nFaces = 0;
    int* ownStart = nullptr;
    int* ownList  = nullptr;
    int* losort   = nullptr;
    int* losortStart = nullptr;   // per-neighbour-cell grouping starts (for row gather)
    int* colorStart = nullptr;    // multi-color GS: cell list per color
    int* colorCells = nullptr;
    int* cellColor = nullptr;          // per-cell color index (device)
    const int* colorStartHost = nullptr;  // host mirror of colorStart (for per-color launch loop)
    int nColors = 0;
};

void lduBuildAddr(const Mesh& m, LduAddr& a);
void lduFreeAddr(LduAddr& a);

// ---- kernel launchers (ldu_kernels.cu) ----

// y = diag*x (diagonal part of SpMV)
void kSpmvDiag(int n, const double* diag, const double* x, double* y);

// face-parallel scatter: y[owner] += upper*x[neighbour]; y[neighbour] += lower*x[owner]
// (atomicAdd on double)
void kSpmvFaceAtomic(int nFaces, const int* owner, const int* neighbour,
                     const double* upper, const double* lower,
                     const double* x, double* y);

// row-based gather from CSR: y[row] = sum vals[k]*x[colIdx[k]]
void kSpmvRowCsr(int nCells, const int* rowPtr, const int* colIdx,
                 const double* vals, const double* x, double* y);

// strict OF-order symmetric Gauss-Seidel: one forward + one backward pass.
// bPrime = source on entry; psi updated in place.
// Multi-color Gauss-Seidel: forward = colors 0..nColors-1, backward = reverse (symmetric).
void kGsForward(const LduAddr& a, const int* owner, const int* neighbour,
                const double* upper, const double* lower, const double* diag,
                const double* source, double* psi);
void kGsBackward(const LduAddr& a, const int* owner, const int* neighbour,
                 const double* upper, const double* lower, const double* diag,
                 const double* source, double* psi);

// DILU preconditioner: w = M^-1 r (rD precomputed reciprocal diagonal).
void kJacobiPrecond(int n, const double* diag, const double* r, double* w);
void kDiluPrecond(int nCells, int nFaces, const int* owner, const int* neighbour,
                  const int* losort, const double* upper, const double* lower,
                  const double* rD, const double* r, double* w);
// multi-color DILU: forward colors 0..nC-1, backward reverse, w = rD*(...)
void kDiluPrecondColor(const LduAddr& a, const int* owner, const int* neighbour,
                       const double* upper, const double* lower, const double* rD,
                       const double* r, double* w);

// ---- vector / reduction helpers ----

void kCopy(int n, double* o, const double* a);
void kAxpy(int n, double alpha, double* y, const double* x);        // y += alpha*x
void kAxpby(int n, double alpha, const double* x, double beta, double* y); // y=alpha*x+beta*y
void kSub(int n, double* r, const double* a, const double* b);       // r = a-b
double kDot(int n, const double* a, const double* b);

// residual r = source - A*psi (internal faces only; boundary terms already in diag/source)
void kResidual(const Mesh& m, const LduMatrix& A, const double* psi,
               const double* source, double* r);

// sumA[i] = diag[i] + sum off-diagonal (per OF lduMatrix::sumA)
void kSumA(const Mesh& m, const LduMatrix& A, double* sumA);

// OF7 normFactor: tmpField = sumA*gAverage(psi);
// return sum|Apsi-tmpField| + |source-tmpField| + small_
double lduNormFactor(const Mesh& m, const LduMatrix& A, const double* psi,
                     const double* Apsi, const double* source,
                     double* sumA, double* tmpField);

// L1 norm of a device vector: sum |v[i]|
double lduNorm1(int n, const double* v);

// gather/scatter one component from/to an interleaved array (stride)
void kGatherStride(int n, const double* in, int stride, int comp, double* out);
void kScatterStride(int n, const double* in, int stride, int comp, double* out);

}  // namespace ws

#endif  // WSFV_LDU_INTERNAL_H
