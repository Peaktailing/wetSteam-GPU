// ldu.cpp -- S4 host orchestration: SpMV, smoothSolver+symGaussSeidel,
// PBiCGStab+DILU, vector variant, CSR mirror. Numerical conventions follow
// OpenFOAM-7 (verified against server ~/OpenFOAM/OpenFOAM-7/src/OpenFOAM/
// matrices/lduMatrix):
//   * residual r = source - A*psi
//   * normFactor = sum|Apsi - sumA*avg(psi)| + |source - sumA*avg(psi)| + small_
//   * normalized residual = ||r||_1 / normFactor  (SolverPerformance::initial/finalResidual)
//   * convergence: finalRes < tolerance OR (relTol > small_ && finalRes < relTol*initRes)
// Boundary contributions are already folded into diag/source by S3 assembly;
// the solvers see a pure internal matrix (no interface coupling logic).

#include "ldu_internal.h"
#include <unordered_set>
#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace ws {
namespace {

constexpr double kSmall = 1e-20;      // solverPerformance::small_
constexpr double kVSmall = 1e-30;     // singularity guard denominator

// ---------------------------------------------------------------------------
// owner/neighbour grouped face addressing (OF7 ownerStartAddr / losortAddr)
// ---------------------------------------------------------------------------
void buildAddrHost(const Mesh& m, std::vector<int>& ownStart, std::vector<int>& ownList,
                   std::vector<int>& losort, std::vector<int>& losortStartOut,
                   std::vector<int>& colorStart, std::vector<int>& colorCells,
                   std::vector<int>& cellColor)
{
    const int nC = m.nCells, nF = m.nInternalFaces;
    std::vector<int> hOwner(nF), hNeighbour(nF);
    devD2H(hOwner.data(), m.owner, nF * sizeof(int));
    devD2H(hNeighbour.data(), m.neighbour, nF * sizeof(int));

    std::vector<int> cnt(nC, 0);
    for (int f = 0; f < nF; ++f) ++cnt[hOwner[f]];
    ownStart.assign(nC + 1, 0);
    for (int i = 0; i < nC; ++i) ownStart[i + 1] = ownStart[i] + cnt[i];
    std::vector<int> pos = ownStart;
    ownList.resize(nF);
    for (int f = 0; f < nF; ++f) ownList[pos[hOwner[f]]++] = f;

    std::vector<int> cntN(nC, 0);
    for (int f = 0; f < nF; ++f) ++cntN[hNeighbour[f]];
    std::vector<int> losortStart(nC + 1, 0);
    for (int i = 0; i < nC; ++i) losortStart[i + 1] = losortStart[i] + cntN[i];
    std::vector<int> posN = losortStart;
    losort.resize(nF);
    for (int f = 0; f < nF; ++f) losort[posN[hNeighbour[f]]++] = f;
    losortStartOut = losortStart;

    // ---- greedy graph coloring (adjacent cells must get different colors) ----
    std::vector<int> color(nC, -1);
    std::vector<int> mark(nC + 2, 0);
    int stamp = 0;
    for (int i = 0; i < nC; ++i)
    {
        ++stamp;
        for (int k = ownStart[i]; k < ownStart[i + 1]; ++k)
        {
            const int nb = hNeighbour[ownList[k]];
            if (color[nb] >= 0) mark[color[nb]] = stamp;
        }
        for (int k = losortStart[i]; k < losortStart[i + 1]; ++k)
        {
            const int nb = hOwner[losort[k]];
            if (color[nb] >= 0) mark[color[nb]] = stamp;
        }
        int c = 0;
        while (c <= nC && mark[c] == stamp) ++c;
        color[i] = c;
    }
    int nColors = 0;
    for (int i = 0; i < nC; ++i) nColors = std::max(nColors, color[i] + 1);
    std::vector<int> cntC(nColors, 0);
    for (int i = 0; i < nC; ++i) ++cntC[color[i]];
    colorStart.assign(nColors + 1, 0);
    for (int c = 0; c < nColors; ++c) colorStart[c + 1] = colorStart[c] + cntC[c];
    std::vector<int> posC = colorStart;
    colorCells.resize(nC);
    for (int i = 0; i < nC; ++i) colorCells[posC[color[i]]++] = i;
    cellColor = color;
}

// color-consistent DILU reciprocal diagonal: elimination follows the same
// color ordering as the multi-color sweeps (color asc = sweep order).
std::vector<double> buildDiluRDColor(const Mesh& m, const LduMatrix& A, const LduAddr& addr)
{
    const int nC = m.nCells, nF = m.nInternalFaces;
    std::vector<int> hOwner(nF), hNeighbour(nF), hCC(nC);
    std::vector<double> hDiag(nC), hUpper(nF), hLower(nF);
    devD2H(hOwner.data(), m.owner, nF * sizeof(int));
    devD2H(hNeighbour.data(), m.neighbour, nF * sizeof(int));
    devD2H(hDiag.data(), A.diag, nC * sizeof(double));
    devD2H(hUpper.data(), A.upper, nF * sizeof(double));
    devD2H(hLower.data(), A.lower, nF * sizeof(double));
    devD2H(hCC.data(), addr.colorCells, nC * sizeof(int));
    const int nColors = addr.nColors;
    std::vector<int> color(nC);
    for (int c = 0; c < nColors; ++c)
        for (int k = addr.colorStartHost[c]; k < addr.colorStartHost[c + 1]; ++k)
            color[hCC[k]] = c;
    std::vector<double> rD = hDiag;
    for (int c = 0; c < nColors; ++c)
    {
        for (int f = 0; f < nF; ++f)
        {
            const int o = hOwner[f], nb = hNeighbour[f];
            if (color[o] == c && color[nb] > c)
            {
                const double rdo = std::fabs(rD[o]) > kVSmall ? rD[o] : kVSmall;
                rD[nb] -= hUpper[f] * hLower[f] / rdo;
            }
            else if (color[nb] == c && color[o] > c)
            {
                const double rdn = std::fabs(rD[nb]) > kVSmall ? rD[nb] : kVSmall;
                rD[o] -= hUpper[f] * hLower[f] / rdn;
            }
        }
    }
    for (int i = 0; i < nC; ++i) rD[i] = 1.0 / (std::fabs(rD[i]) > kVSmall ? rD[i] : kVSmall);
    return rD;
}

// DILU reciprocal diagonal (DILUPreconditioner.C::calcReciprocalD), sequential
// natural face order exactly as OF7: rD[neigh] -= upper*lower/rD[owner]; then inv.
std::vector<double> buildDiluRD(const Mesh& m, const LduMatrix& A)
{
    const int nC = m.nCells, nF = m.nInternalFaces;
    std::vector<int> hOwner(nF), hNeighbour(nF);
    std::vector<double> hDiag(nC), hUpper(nF), hLower(nF);
    devD2H(hOwner.data(), m.owner, nF * sizeof(int));
    devD2H(hNeighbour.data(), m.neighbour, nF * sizeof(int));
    devD2H(hDiag.data(), A.diag, nC * sizeof(double));
    devD2H(hUpper.data(), A.upper, nF * sizeof(double));
    devD2H(hLower.data(), A.lower, nF * sizeof(double));

    std::vector<double> rD = hDiag;
    for (int f = 0; f < nF; ++f)
    {
        const int o = hOwner[f], nb = hNeighbour[f];
        const double rdo = std::fabs(rD[o]) > kVSmall ? rD[o] : kVSmall;
        rD[nb] -= hUpper[f] * hLower[f] / rdo;
    }
    for (int i = 0; i < nC; ++i) rD[i] = 1.0 / (std::fabs(rD[i]) > kVSmall ? rD[i] : kVSmall);
    return rD;
}

// Refresh boundary values after the solve: zeroGradient / symmetryPlane keep the
// internal cell value; fixedValue / calculated / inletOutlet etc. keep the
// driver-provided f.b (boundary contribution was folded into diag/source).
void refreshPsiBnd(const Mesh& m, const double* psiCell, double* psiBnd)
{
    if (!psiBnd) return;
    // psiCell / psiBnd are DEVICE pointers: copy to host, edit, copy back.
    std::vector<double> hPsi((size_t)m.nCells), hBnd((size_t)m.nBndFaces);
    devD2H(hPsi.data(), psiCell, (size_t)m.nCells * sizeof(double));
    devD2H(hBnd.data(), psiBnd, (size_t)m.nBndFaces * sizeof(double));
    bool touched = false;
    for (const Patch& p : m.patches)
    {
        const bool zeroGrad = (p.type == "zeroGradient" || p.type == "symmetryPlane" ||
                               p.type == "symmetry");
        if (!zeroGrad) continue;
        std::vector<int> hfc(p.nFaces);
        if (p.nFaces) devD2H(hfc.data(), p.faceCells, p.nFaces * sizeof(int));
        for (int k = 0; k < p.nFaces; ++k)
        {
            const int bi = p.startFace - m.nInternalFaces + k;
            hBnd[bi] = hPsi[hfc[k]];
        }
        touched = true;
    }
    if (touched) devH2D(psiBnd, hBnd.data(), (size_t)m.nBndFaces * sizeof(double));
}

bool converged(double finalRes, double initRes, const SolveCtrl& ctrl)
{
    if (finalRes < ctrl.tol) return true;
    if (ctrl.relTol > kSmall && finalRes < ctrl.relTol * initRes) return true;
    return false;
}

// Scalar smoothSolver + symGaussSeidel on one component (psi/source device).
void smoothSymGSScalar(const Mesh& m, const LduMatrix& A, double* psi,
                       const double* source, const SolveCtrl& ctrl, SolveInfo& info)
{
    const int nC = m.nCells, nF = m.nInternalFaces;
    LduAddr addr;
    lduBuildAddr(m, addr);

    double* bPrime = devAllocN<double>(nC);
    double* Apsi   = devAllocN<double>(nC);
    double* res    = devAllocN<double>(nC);
    double* sumA   = devAllocN<double>(nC);
    double* tmpF   = devAllocN<double>(nC);

    // Apsi = A*psi
    kSpmvDiag(nC, A.diag, psi, Apsi);
    kSpmvFaceAtomic(nF, m.owner, m.neighbour, A.upper, A.lower, psi, Apsi);

    // OF default minIter = 0 (wsfv.h SolveCtrl exposes no minIter field).
    constexpr int minIter = 0;
    const double normF = lduNormFactor(m, A, psi, Apsi, source, sumA, tmpF);
    kResidual(m, A, psi, source, res);
    const double initRes = lduNorm1(nC, res) / normF;
    double finalRes = initRes;
    int iters = 0;

    if (minIter > 0 || !converged(finalRes, initRes, ctrl))
    {
        do
        {
            for (int sw = 0; sw < ctrl.nSweeps; ++sw)
            {
                kCopy(nC, bPrime, source);
                kGsForward(addr, m.owner, m.neighbour, A.upper, A.lower, A.diag, bPrime, psi);
                kGsBackward(addr, m.owner, m.neighbour, A.upper, A.lower, A.diag, bPrime, psi);
            }
            kResidual(m, A, psi, source, res);
            finalRes = lduNorm1(nC, res) / normF;
            iters += ctrl.nSweeps;
            if (getenv("LDU_DEBUG")) { fprintf(stderr, "[symGS] it=%d init=%.3e final=%.3e\n", iters, initRes, finalRes); fflush(stderr); }
        } while ((iters < ctrl.maxIter && !converged(finalRes, initRes, ctrl)) ||
                 iters < minIter);
    }

    info.iters = iters;
    info.initRes = initRes;
    info.finalRes = finalRes;

    devFree(bPrime); devFree(Apsi); devFree(res); devFree(sumA); devFree(tmpF);
    lduFreeAddr(addr);
}

}  // namespace

// ===========================================================================
// public interface (wsfv.h "S4" section)
// ===========================================================================

void lduBuildAddr(const Mesh& m, LduAddr& a)
{
    std::vector<int> ownStart, ownList, losort, losortStart, colorStart, colorCells, cellColor;
    buildAddrHost(m, ownStart, ownList, losort, losortStart, colorStart, colorCells, cellColor);
    a.nCells = m.nCells;
    a.nFaces = m.nInternalFaces;
    a.nColors = (int)colorStart.size() - 1;
    a.ownStart = devAllocN<int>(ownStart.size());
    devH2D(a.ownStart, ownStart.data(), ownStart.size() * sizeof(int));
    a.ownList = devAllocN<int>(ownList.size());
    devH2D(a.ownList, ownList.data(), ownList.size() * sizeof(int));
    a.losort = devAllocN<int>(losort.size());
    devH2D(a.losort, losort.data(), losort.size() * sizeof(int));
    a.losortStart = devAllocN<int>(losortStart.size());
    devH2D(a.losortStart, losortStart.data(), losortStart.size() * sizeof(int));
    a.colorStart = devAllocN<int>(colorStart.size());
    devH2D(a.colorStart, colorStart.data(), colorStart.size() * sizeof(int));
    static std::vector<int> hColorStartCache;
    hColorStartCache = colorStart;
    a.colorStartHost = hColorStartCache.data();
    a.colorCells = devAllocN<int>(colorCells.size());
    devH2D(a.colorCells, colorCells.data(), colorCells.size() * sizeof(int));
    a.cellColor = devAllocN<int>(cellColor.size());
    devH2D(a.cellColor, cellColor.data(), cellColor.size() * sizeof(int));
}

void lduFreeAddr(LduAddr& a)
{
    devFree(a.ownStart); devFree(a.ownList); devFree(a.losort);
    devFree(a.losortStart); devFree(a.colorStart); devFree(a.colorCells); devFree(a.cellColor);
    a.ownStart = a.ownList = a.losort = a.losortStart = a.colorStart = a.colorCells = a.cellColor = nullptr;
    a.nColors = 0;
}

void spmvLdu(const Mesh& m, const LduMatrix& A, const double* x, double* y)
{
    kSpmvDiag(m.nCells, A.diag, x, y);
    kSpmvFaceAtomic(m.nInternalFaces, m.owner, m.neighbour, A.upper, A.lower, x, y);
}

void solveSmoothSymGS(const Mesh& m, const LduMatrix& A, double* psiCell, double* psiBnd,
                      int nCells, int nBnd, const SolveCtrl& ctrl, SolveInfo& info)
{
    (void)nCells; (void)nBnd;
    smoothSymGSScalar(m, A, psiCell, A.source, ctrl, info);
    refreshPsiBnd(m, psiCell, psiBnd);
}

void solveSmoothSymGSV(const Mesh& m, const LduVectorMatrix& A, double* psiCell3,
                       double* psiBnd3, const SolveCtrl& ctrl, SolveInfo& info)
{
    // Shared scalar diag/upper/lower; three components interleaved (xyz).
    // Deinterleave each component into a contiguous scratch, solve, scatter back.
    const int nC = m.nCells;
    LduMatrix scalarA;
    scalarA.nCells = nC;
    scalarA.nFaces = m.nInternalFaces;
    scalarA.diag = A.diag;
    scalarA.upper = A.upper;
    scalarA.lower = A.lower;
    scalarA.source = nullptr;

    double* psiScr = devAllocN<double>(nC);
    double* srcScr = devAllocN<double>(nC);
    SolveInfo compInfo[3];
    for (int k = 0; k < 3; ++k)
    {
        kGatherStride(nC, psiCell3, 3, k, psiScr);
        kGatherStride(nC, A.source, 3, k, srcScr);
        scalarA.source = srcScr;
        smoothSymGSScalar(m, scalarA, psiScr, srcScr, ctrl, compInfo[k]);
        kScatterStride(nC, psiScr, 3, k, psiCell3);
    }
    info.iters = compInfo[0].iters;
    info.initRes = compInfo[0].initRes;
    info.finalRes = compInfo[0].finalRes;

    devFree(psiScr);
    devFree(srcScr);

    // refresh boundary: zeroGrad b[3*bi+c] = psiCell[3*fc+c]
    // psiCell3 / psiBnd3 are DEVICE pointers: copy to host, edit, copy back.
    if (psiBnd3)
    {
        std::vector<double> hPsi(3 * (size_t)m.nCells), hBnd(3 * (size_t)m.nBndFaces);
        devD2H(hPsi.data(), psiCell3, 3 * (size_t)m.nCells * sizeof(double));
        devD2H(hBnd.data(), psiBnd3, 3 * (size_t)m.nBndFaces * sizeof(double));
        bool touched = false;
        for (const Patch& p : m.patches)
        {
            const bool zeroGrad = (p.type == "zeroGradient" || p.type == "symmetryPlane" ||
                                   p.type == "symmetry");
            if (!zeroGrad) continue;
            std::vector<int> hfc(p.nFaces);
            if (p.nFaces) devD2H(hfc.data(), p.faceCells, p.nFaces * sizeof(int));
            for (int k = 0; k < p.nFaces; ++k)
                for (int c = 0; c < 3; ++c)
                {
                    const int bi = p.startFace - m.nInternalFaces + k;
                    hBnd[3 * bi + c] = hPsi[3 * hfc[k] + c];
                }
            touched = true;
        }
        if (touched) devH2D(psiBnd3, hBnd.data(), 3 * (size_t)m.nBndFaces * sizeof(double));
    }
}

void solvePBiCGStabDILU(const Mesh& m, const LduMatrix& A, double* psiCell, double* psiBnd,
                         int nCells, int nBnd, const SolveCtrl& ctrl, SolveInfo& info)
{
    (void)nCells; (void)nBnd;
    const int nC = m.nCells, nF = m.nInternalFaces;
    LduAddr addr;
    lduBuildAddr(m, addr);

    double* p   = devAllocN<double>(nC);
    double* y   = devAllocN<double>(nC);
    double* AyA = devAllocN<double>(nC);
    double* s   = devAllocN<double>(nC);
    double* z   = devAllocN<double>(nC);
    double* t   = devAllocN<double>(nC);
    double* r   = devAllocN<double>(nC);
    double* r0  = devAllocN<double>(nC);
    double* rD  = devAllocN<double>(nC);
    double* sumA = devAllocN<double>(nC);
    double* tmpF = devAllocN<double>(nC);

    // multi-color DILU preconditioner: rD = reciprocal modified diagonal (host, OF7 calcReciprocalD).
    const bool useDilu = (getenv("P_DILU_OFF") == nullptr);
    if (useDilu)
    {
        std::vector<double> hRD = buildDiluRDColor(m, A, addr);
        devH2D(rD, hRD.data(), (size_t)nC * sizeof(double));
    }

    // yA = A*psi ; r = source - yA
    kSpmvDiag(nC, A.diag, psiCell, AyA);
    kSpmvFaceAtomic(nF, m.owner, m.neighbour, A.upper, A.lower, psiCell, AyA);
    kSub(nC, r, A.source, AyA);

    const double normF = lduNormFactor(m, A, psiCell, AyA, A.source, sumA, tmpF);
    const double initRes = lduNorm1(nC, r) / normF;
    double finalRes = initRes;

    kCopy(nC, r0, r);
    double r0r0 = 0.0;
    double alpha = 0.0;
    double omega = 0.0;
    int nIter = 0;
    bool convergedFlag = false;

    while (nIter < ctrl.maxIter)
    {
        const double r0r0old = r0r0;
        r0r0 = kDot(nC, r0, r);

        if (nIter == 0)
        {
            kCopy(nC, p, r);
        }
        else
        {
            if (std::fabs(omega) < kVSmall) break;  // OF checkSingularity(omega)
            const double beta = (r0r0 / (std::fabs(r0r0old) > kVSmall ? r0r0old : kVSmall))
                                * (alpha / omega);
            // p = r + beta*(p - omega*AyA)
            kAxpby(nC, -beta * omega, AyA, beta, p);
            kAxpy(nC, 1.0, p, r);
        }

        // y = M^-1 p ; AyA = A*y
        if (useDilu) kDiluPrecondColor(addr, m.owner, m.neighbour, A.upper, A.lower, rD, p, y);
        else kJacobiPrecond(nC, A.diag, p, y);
        kSpmvDiag(nC, A.diag, y, AyA);
        kSpmvFaceAtomic(nF, m.owner, m.neighbour, A.upper, A.lower, y, AyA);

        const double r0AyA = kDot(nC, r0, AyA);
        alpha = r0r0 / (std::fabs(r0AyA) > kVSmall ? r0AyA : kVSmall);

        // s = r - alpha*AyA
        kCopy(nC, s, r);
        kAxpy(nC, -alpha, s, AyA);

        finalRes = lduNorm1(nC, s) / normF;
        convergedFlag = converged(finalRes, initRes, ctrl);
        if (convergedFlag)
        {
            kAxpy(nC, alpha, psiCell, y);
            ++nIter;
            break;
        }

        // z = M^-1 s ; t = A*z
        if (useDilu) kDiluPrecondColor(addr, m.owner, m.neighbour, A.upper, A.lower, rD, s, z);
        else kJacobiPrecond(nC, A.diag, s, z);
        kSpmvDiag(nC, A.diag, z, t);
        kSpmvFaceAtomic(nF, m.owner, m.neighbour, A.upper, A.lower, z, t);

        const double tAtA = kDot(nC, t, t);
        omega = kDot(nC, t, s) / (std::fabs(tAtA) > kVSmall ? tAtA : kVSmall);

        // psi += alpha*y + omega*z ; r = s - omega*t
        kAxpy(nC, alpha, psiCell, y);
        kAxpy(nC, omega, psiCell, z);
        kCopy(nC, r, s);
        kAxpy(nC, -omega, r, t);

        finalRes = lduNorm1(nC, r) / normF;
        ++nIter;
        convergedFlag = converged(finalRes, initRes, ctrl);
        if (convergedFlag) break;
    }

    info.iters = nIter;
    info.initRes = initRes;
    info.finalRes = finalRes;

    devFree(p); devFree(y); devFree(AyA); devFree(s); devFree(z); devFree(t);
    devFree(r); devFree(r0); devFree(rD); devFree(sumA); devFree(tmpF);
    lduFreeAddr(addr);

    refreshPsiBnd(m, psiCell, psiBnd);
}

void lduToCsr(const Mesh& m, const LduMatrix& A, int** rowPtr, int** colIdx,
              double** vals, int* nnz)
{
    const int nC = m.nCells, nF = m.nInternalFaces;
    std::vector<int> hOwner(nF), hNeighbour(nF);
    std::vector<double> hDiag(nC), hUpper(nF), hLower(nF);
    devD2H(hOwner.data(), m.owner, nF * sizeof(int));
    devD2H(hNeighbour.data(), m.neighbour, nF * sizeof(int));
    devD2H(hDiag.data(), A.diag, nC * sizeof(double));
    devD2H(hUpper.data(), A.upper, nF * sizeof(double));
    devD2H(hLower.data(), A.lower, nF * sizeof(double));

    // duplicate off-diagonal pair check (unordered pair, i<j)
    std::unordered_set<long long> pairs;
    int dup = 0;
    for (int f = 0; f < nF; ++f)
    {
        const int o = hOwner[f], nb = hNeighbour[f];
        const long long key = (long long)std::min(o, nb) * nC + std::max(o, nb);
        if (!pairs.insert(key).second) ++dup;
    }
    if (dup > 0)
        std::fprintf(stderr, "[lduToCsr] warning: %d repeated cell pairs in internal faces\n", dup);

    std::vector<int> cnt(nC, 0);
    for (int i = 0; i < nC; ++i) ++cnt[i];
    for (int f = 0; f < nF; ++f) { ++cnt[hOwner[f]]; ++cnt[hNeighbour[f]]; }

    std::vector<int> rp(nC + 1, 0);
    for (int i = 0; i < nC; ++i) rp[i + 1] = rp[i] + cnt[i];
    const int N = rp[nC];
    std::vector<int> ci(N);
    std::vector<double> va(N);
    std::vector<int> pos = rp;

    for (int i = 0; i < nC; ++i)
    {
        ci[pos[i]] = i;
        va[pos[i]] = hDiag[i];
        ++pos[i];
    }
    for (int f = 0; f < nF; ++f)
    {
        const int o = hOwner[f], nb = hNeighbour[f];
        ci[pos[o]] = nb; va[pos[o]] = hUpper[f]; ++pos[o];
        ci[pos[nb]] = o; va[pos[nb]] = hLower[f]; ++pos[nb];
    }

    *rowPtr = devAllocN<int>(nC + 1);
    *colIdx = devAllocN<int>(N);
    *vals   = devAllocN<double>(N);
    devH2D(*rowPtr, rp.data(), (nC + 1) * sizeof(int));
    devH2D(*colIdx, ci.data(), N * sizeof(int));
    devH2D(*vals, va.data(), N * sizeof(double));
    *nnz = N;
}

}  // namespace ws
