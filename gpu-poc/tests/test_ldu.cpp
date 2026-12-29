// test_ldu.cpp -- S4 self-test:
//   1) synthetic chain matrix with known solution: SpMV, symGS (strict OF order),
//      PBiCGStab+DILU, vector variant, CSR mirror; parity vs a host serial GS.
//   2) S1 reference dump compare (if ref/dump_step1 present): load pEqn/rhoEqn
//      matrix, solve, compare against OF golden solution; SpMV vs dumped Apsi.
//
// Build:  cd ~/ws/wsGpu && bash build.sh test_ldu
// Run:    ./bin/test_ldu [caseDir] [timeDir] [refDir]

#include "wsfv.h"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace {

constexpr double kTol = 1e-10;

struct HostMatrix {
    int nC = 0, nF = 0;
    std::vector<double> diag, upper, lower, source;
    std::vector<int> owner, neighbour;
};

// host reference SpMV: y = A*x
std::vector<double> hostSpmv(const HostMatrix& H, const std::vector<double>& x)
{
    std::vector<double> y(H.nC, 0.0);
    for (int i = 0; i < H.nC; ++i) y[i] = H.diag[i] * x[i];
    for (int f = 0; f < H.nF; ++f)
    {
        const int o = H.owner[f], nb = H.neighbour[f];
        y[o] += H.upper[f] * x[nb];
        y[nb] += H.lower[f] * x[o];
    }
    return y;
}

// host serial symmetric Gauss-Seidel, strict OF7 symGaussSeidel order (forward
// 0->nC-1, backward nC-1->0), nSweeps sweeps.
void hostSymGS(HostMatrix& H, std::vector<double>& psi, int nSweeps)
{
    std::vector<double> bPrime(H.nC);
    for (int sw = 0; sw < nSweeps; ++sw)
    {
        bPrime = H.source;
        for (int c = 0; c < H.nC; ++c)
        {
            double psii = bPrime[c];
            for (int f = 0; f < H.nF; ++f)
                if (H.owner[f] == c) psii -= H.upper[f] * psi[H.neighbour[f]];
            psii /= H.diag[c];
            for (int f = 0; f < H.nF; ++f)
                if (H.owner[f] == c) bPrime[H.neighbour[f]] -= H.lower[f] * psii;
            psi[c] = psii;
        }
        for (int c = H.nC - 1; c >= 0; --c)
        {
            double psii = bPrime[c];
            for (int f = 0; f < H.nF; ++f)
                if (H.owner[f] == c) psii -= H.upper[f] * psi[H.neighbour[f]];
            psii /= H.diag[c];
            for (int f = 0; f < H.nF; ++f)
                if (H.owner[f] == c) bPrime[H.neighbour[f]] -= H.lower[f] * psii;
            psi[c] = psii;
        }
    }
}

double maxAbs(const std::vector<double>& a, const std::vector<double>& b)
{
    double m = 0.0;
    for (int i = 0; i < (int)a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

double maxRel(const std::vector<double>& a, const std::vector<double>& b)
{
    double m = 0.0;
    for (int i = 0; i < (int)a.size(); ++i)
        m = std::max(m, std::fabs(a[i] - b[i]) / (std::fabs(b[i]) + 1e-30));
    return m;
}

// upload a host matrix + mesh to device
struct DevLdu {
    ws::Mesh m;
    ws::LduMatrix A;
};

DevLdu uploadMatrix(const HostMatrix& H)
{
    DevLdu D;
    D.m.nCells = H.nC;
    D.m.nInternalFaces = H.nF;
    D.m.nFaces = H.owner.size();
    D.m.nBndFaces = H.owner.size() - H.nF;
    D.m.owner = ws::devAllocN<int>(H.owner.size());
    ws::devH2D(D.m.owner, H.owner.data(), H.owner.size() * sizeof(int));
    D.m.neighbour = ws::devAllocN<int>(H.neighbour.size());
    ws::devH2D(D.m.neighbour, H.neighbour.data(), H.neighbour.size() * sizeof(int));

    D.A.nCells = H.nC;
    D.A.nFaces = H.nF;
    D.A.diag = ws::devAllocN<double>(H.nC);
    D.A.upper = ws::devAllocN<double>(H.nF);
    D.A.lower = ws::devAllocN<double>(H.nF);
    D.A.source = ws::devAllocN<double>(H.nC);
    ws::devH2D(D.A.diag, H.diag.data(), H.nC * sizeof(double));
    ws::devH2D(D.A.upper, H.upper.data(), H.nF * sizeof(double));
    ws::devH2D(D.A.lower, H.lower.data(), H.nF * sizeof(double));
    ws::devH2D(D.A.source, H.source.data(), H.nC * sizeof(double));
    return D;
}

std::vector<double> readBack(const double* dev, int n)
{
    std::vector<double> h(n);
    if (n) ws::devD2H(h.data(), dev, n * sizeof(double));
    return h;
}

std::vector<int> readBackI(const int* dev, int n)
{
    std::vector<int> h(n);
    if (n) ws::devD2H(h.data(), dev, n * sizeof(int));
    return h;
}

// ---- S1 dump helpers ----
bool hasFile(const fs::path& p) { return fs::exists(p); }

void compareSolve(const std::string& tag, const fs::path& refDir, const std::string& caseDir,
                  const std::string& timeDir, bool useBiCGStab)
{
    const fs::path diagP = refDir / (tag + ".diag");
    if (!hasFile(diagP))
    {
        std::printf("  [skip] %s (no %s.diag)\n", tag.c_str(), tag.c_str());
        return;
    }
    std::vector<double> hDiag = ws::loadRaw(diagP.string());
    std::vector<double> hUpper = ws::loadRaw((refDir / (tag + ".upper")).string());
    std::vector<double> hLower = ws::loadRaw((refDir / (tag + ".lower")).string());
    std::vector<double> hSource = ws::loadRaw((refDir / (tag + ".source")).string());
    const int nC = (int)hDiag.size();
    const int nF = (int)hUpper.size();

    ws::Mesh m;
    try
    {
        ws::loadMesh(caseDir, m);
    }
    catch (...)
    {
        std::printf("  [skip] %s: mesh load failed (S2 meshio boundary parser pending)\n", tag.c_str());
        return;
    }
    WS_CHECK(m.nCells == nC, "dump %s nCells %d vs mesh %d", tag.c_str(), nC, m.nCells);

    ws::LduMatrix A;
    A.nCells = nC; A.nFaces = nF;
    A.diag = ws::devAllocN<double>(nC);
    A.upper = ws::devAllocN<double>(nF);
    A.lower = ws::devAllocN<double>(nF);
    A.source = ws::devAllocN<double>(nC);
    ws::devH2D(A.diag, hDiag.data(), nC * sizeof(double));
    ws::devH2D(A.upper, hUpper.data(), nF * sizeof(double));
    ws::devH2D(A.lower, hLower.data(), nF * sizeof(double));
    ws::devH2D(A.source, hSource.data(), nC * sizeof(double));

    // psi0: dumped _p0.c if present, else case field, else zero
    std::vector<double> psi0(nC, 0.0);
    const fs::path p0 = refDir / (tag + "_p0.c");
    if (hasFile(p0)) psi0 = ws::loadRaw(p0.string());
    else
    {
        const std::string fld = tag.rfind("rho", 0) == 0 ? "rho" : "p";
        try
        {
            ws::ScalarField sf;
            ws::loadScalarField(caseDir, timeDir, fld, m, sf);
            psi0 = ws::getScalarCell(sf);
        }
        catch (...) { /* keep zero */ }
    }
    double* dPsi = ws::devAllocN<double>(nC);
    ws::devH2D(dPsi, psi0.data(), nC * sizeof(double));

    ws::SolveCtrl ctrl;
    ws::SolveInfo info;
    if (useBiCGStab)
    {
        ctrl.tol = 1e-9; ctrl.relTol = 0.02; ctrl.maxIter = 200; ctrl.nSweeps = 2;
        ws::solvePBiCGStabDILU(m, A, dPsi, nullptr, nC, 0, ctrl, info);
    }
    else
    {
        ctrl.tol = 1e-9; ctrl.relTol = 0.05; ctrl.maxIter = 1000; ctrl.nSweeps = 2;
        ws::solveSmoothSymGS(m, A, dPsi, nullptr, nC, 0, ctrl, info);
    }

    std::vector<double> psi = readBack(dPsi, nC);

    // golden solution
    std::vector<double> golden;
    const fs::path goldP = refDir / (tag + "_p.c");
    if (hasFile(goldP)) golden = ws::loadRaw(goldP.string());
    else if (tag.rfind("rho", 0) == 0)
    {
        const fs::path rhoP = refDir / "rho_after_rhoEqn.c";
        if (hasFile(rhoP)) golden = ws::loadRaw(rhoP.string());
    }

    std::printf("  [%s] iters=%d  initRes=%.3e  finalRes=%.3e",
                useBiCGStab ? "PBiCGStab+DILU" : "symGS", info.iters, info.initRes, info.finalRes);
    if (!golden.empty())
        std::printf("  maxAbs=%.3e  maxRel=%.3e", maxAbs(psi, golden), maxRel(psi, golden));
    else
        std::printf("  (golden not dumped)");
    std::printf("\n");

    // SpMV vs dumped Apsi / residual if present
    const fs::path apsiP = refDir / (tag + "_Apsi.c");
    if (hasFile(apsiP))
    {
        double* dY = ws::devAllocN<double>(nC);
        ws::spmvLdu(m, A, dPsi, dY);
        std::vector<double> y = readBack(dY, nC);
        std::vector<double> apsi = ws::loadRaw(apsiP.string());
        std::printf("    SpMV(Apsi) maxAbs=%.3e maxRel=%.3e\n", maxAbs(y, apsi), maxRel(y, apsi));
        ws::devFree(dY);
    }

    ws::devFree(dPsi);
    ws::devFree(A.diag); ws::devFree(A.upper); ws::devFree(A.lower); ws::devFree(A.source);
}

}  // namespace

int main(int argc, char** argv)
{
    const std::string caseDir = argc > 1 ? argv[1] : "/home/hpcuser/ws/wsGpu/ref/case";
    const std::string timeDir = argc > 2 ? argv[2] : "0.0019616331";
    const std::string refDir = argc > 3 ? argv[3] : caseDir + "/../dump_step1";

    std::printf("=== S4 test_ldu: case=%s time=%s ref=%s ===\n", caseDir.c_str(),
                timeDir.c_str(), refDir.c_str());

    // ------------------------------------------------------------------
    // 1) synthetic chain: 6 cells, faces (i, i+1), diag=4, offdiag=-1
    // ------------------------------------------------------------------
    std::printf("\n-- synthetic chain (n=6) --\n");
    HostMatrix H;
    H.nC = 6; H.nF = 5;
    H.diag.assign(H.nC, 4.0);
    H.upper.assign(H.nF, -1.0);
    H.lower.assign(H.nF, -1.0);
    for (int f = 0; f < H.nF; ++f) { H.owner.push_back(f); H.neighbour.push_back(f + 1); }

    std::vector<double> x(H.nC);
    for (int i = 0; i < H.nC; ++i) x[i] = std::sin(i * 0.7) + 0.3;
    H.source = hostSpmv(H, x);  // exact RHS for solution x

    DevLdu D = uploadMatrix(H);

    // SpMV check against host reference A*x
    double* dX = ws::devAllocN<double>(H.nC);
    double* dY = ws::devAllocN<double>(H.nC);
    ws::devH2D(dX, x.data(), H.nC * sizeof(double));
    ws::spmvLdu(D.m, D.A, dX, dY);
    std::vector<double> y = readBack(dY, H.nC);
    std::vector<double> yRef = hostSpmv(H, x);
    std::printf("  SpMV maxAbs=%.3e maxRel=%.3e (host reference)\n", maxAbs(y, yRef), maxRel(y, yRef));

    // PBiCGStab + DILU, zero initial guess
    ws::SolveCtrl ctrl;
    ws::SolveInfo info;
    ctrl.tol = kTol; ctrl.relTol = 0.0; ctrl.maxIter = 200; ctrl.nSweeps = 2;
    double* dPsi = ws::devAllocN<double>(H.nC);
    ws::devH2D(dPsi, std::vector<double>(H.nC, 0.0).data(), H.nC * sizeof(double));
    ws::solvePBiCGStabDILU(D.m, D.A, dPsi, nullptr, H.nC, 0, ctrl, info);
    std::vector<double> psi = readBack(dPsi, H.nC);
    std::printf("  PBiCGStab+DILU iters=%d initRes=%.3e finalRes=%.3e  maxAbs(x)=%.3e maxRel(x)=%.3e\n",
                info.iters, info.initRes, info.finalRes, maxAbs(psi, x), maxRel(psi, x));

    // symGS, zero initial guess (strict OF order); parity vs host serial GS after 1 sweep
    ws::devH2D(dPsi, std::vector<double>(H.nC, 0.0).data(), H.nC * sizeof(double));
    ctrl.tol = kTol; ctrl.relTol = 0.0; ctrl.maxIter = 1000; ctrl.nSweeps = 1;
    ws::solveSmoothSymGS(D.m, D.A, dPsi, nullptr, H.nC, 0, ctrl, info);
    psi = readBack(dPsi, H.nC);
    std::printf("  symGS iters=%d initRes=%.3e finalRes=%.3e  maxAbs(x)=%.3e maxRel(x)=%.3e\n",
                info.iters, info.initRes, info.finalRes, maxAbs(psi, x), maxRel(psi, x));

    // host serial GS, one sweep, compare GPU after one sweep (order parity)
    std::vector<double> psiHost(H.nC, 0.0);
    hostSymGS(H, psiHost, 1);
    // re-run GPU with exactly one sweep for parity check
    ws::devH2D(dPsi, std::vector<double>(H.nC, 0.0).data(), H.nC * sizeof(double));
    ws::SolveCtrl one; one.tol = 0.0; one.relTol = 0.0; one.maxIter = 1; one.nSweeps = 1;
    ws::SolveInfo oneInfo;
    ws::solveSmoothSymGS(D.m, D.A, dPsi, nullptr, H.nC, 0, one, oneInfo);
    std::vector<double> psiG1 = readBack(dPsi, H.nC);
    std::printf("  symGS 1-sweep parity vs host: maxAbs=%.3e\n", maxAbs(psiG1, psiHost));

    // vector variant: 3 components, same matrix, exact solution x per component
    ws::LduVectorMatrix AV;
    AV.nCells = H.nC; AV.nFaces = H.nF;
    AV.diag = D.A.diag; AV.upper = D.A.upper; AV.lower = D.A.lower;
    std::vector<double> src3(3 * H.nC);
    for (int i = 0; i < H.nC; ++i)
        for (int k = 0; k < 3; ++k) src3[3 * i + k] = H.source[i];
    AV.source = ws::devAllocN<double>(3 * H.nC);
    ws::devH2D(AV.source, src3.data(), 3 * H.nC * sizeof(double));
    std::vector<double> psi3(3 * H.nC, 0.0);
    double* dPsi3 = ws::devAllocN<double>(3 * H.nC);
    ws::devH2D(dPsi3, psi3.data(), 3 * H.nC * sizeof(double));
    ws::SolveCtrl ctrlV; ctrlV.tol = kTol; ctrlV.relTol = 0.0; ctrlV.maxIter = 1000; ctrlV.nSweeps = 1;
    ws::SolveInfo infoV;
    ws::solveSmoothSymGSV(D.m, AV, dPsi3, nullptr, ctrlV, infoV);
    psi3 = readBack(dPsi3, 3 * H.nC);
    double vMaxAbs = 0.0, vMaxRel = 0.0;
    for (int i = 0; i < H.nC; ++i)
        for (int k = 0; k < 3; ++k)
        {
            vMaxAbs = std::max(vMaxAbs, std::fabs(psi3[3 * i + k] - x[i]));
            vMaxRel = std::max(vMaxRel, std::fabs(psi3[3 * i + k] - x[i]) / (std::fabs(x[i]) + 1e-30));
        }
    std::printf("  symGS-vector iters=%d finalRes=%.3e  maxAbs(x)=%.3e maxRel(x)=%.3e\n",
                infoV.iters, infoV.finalRes, vMaxAbs, vMaxRel);

    // CSR mirror: nnz = nCells + 2*nFaces; row sum check
    int *rowPtr = nullptr, *colIdx = nullptr; double* vals = nullptr; int nnz = 0;
    ws::lduToCsr(D.m, D.A, &rowPtr, &colIdx, &vals, &nnz);
    std::vector<int> rp = readBackI(rowPtr, H.nC + 1);
    std::vector<int> ci = readBackI(colIdx, nnz);
    std::vector<double> va = readBack(vals, nnz);
    std::printf("  CSR nnz=%d (expect %d)  rows=%d\n", nnz, H.nC + 2 * H.nF, H.nC);
    std::vector<double> rowSum(H.nC, 0.0);
    for (int i = 0; i < H.nC; ++i) rowSum[i] = H.diag[i];
    for (int f = 0; f < H.nF; ++f)
    {
        rowSum[H.owner[f]] += H.upper[f];
        rowSum[H.neighbour[f]] += H.lower[f];
    }
    double rowSumMax = 0.0;
    for (int i = 0; i < H.nC; ++i)
    {
        double s = 0.0;
        for (int k = rp[i]; k < rp[i + 1]; ++k) s += va[k];
        rowSumMax = std::max(rowSumMax, std::fabs(s - rowSum[i]));
    }
    std::printf("  CSR row-sum maxAbs=%.3e\n", rowSumMax);
    ws::devFree(rowPtr); ws::devFree(colIdx); ws::devFree(vals);

    ws::devFree(dX); ws::devFree(dY); ws::devFree(dPsi); ws::devFree(dPsi3);
    ws::devFree(AV.source);

    // ------------------------------------------------------------------
    // 2) S1 reference dump compare (if available)
    // ------------------------------------------------------------------
    std::printf("\n-- S1 dump compare (%s) --\n", refDir.c_str());
    if (!fs::exists(refDir))
    {
        std::printf("  (ref dir not present; skipped. S1 dump expected later.)\n");
    }
    else
    {
        compareSolve("pEqn_c1_n0", refDir, caseDir, timeDir, true);
        compareSolve("pEqn_c1_n0", refDir, caseDir, timeDir, false);
        compareSolve("rhoEqn", refDir, caseDir, timeDir, false);
    }

    std::printf("\n=== done ===\n");
    return 0;
}
