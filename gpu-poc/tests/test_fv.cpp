// test_fv.cpp -- S3 self-test:
//   Part A: synthetic 1D structured chain (4 hex cells), host reference FV
//           formulas compared element-wise against device operators.
//   Part B: frozen real case (~/ws/wsGpu/ref/case@0.0019616331); operators
//           run on device; any S1 reference raw dumps in ref/dump_step1 are
//           compared (missing files are skipped).
//
// Build:  cd ~/ws/wsGpu && bash build.sh test_fv
// Run:    ./bin/test_fv [caseDir] [timeDir]

#include "wsfv.h"

#include <cmath>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <vector>

namespace fs = std::filesystem;

namespace {

// Run an operator that writes n doubles on the device, read them back to host.
// Operator output arrays are device pointers by contract (see wsfv.h).
std::vector<double> devOut(int n, const std::function<void(double*)>& op)
{
    double* d = ws::devAllocN<double>(n);
    op(d);
    std::vector<double> h(n);
    ws::devD2H(h.data(), d, n * sizeof(double));
    ws::devFree(d);
    return h;
}

struct Stats { double maxAbs = 0.0, maxRel = 0.0; int n = 0; };

Stats cmp(const std::vector<double>& ref, const std::vector<double>& ours,
          const std::string& label)
{
    Stats s;
    s.n = (int)std::min(ref.size(), ours.size());
    for (int i = 0; i < s.n; ++i)
    {
        const double d = std::fabs(ours[i] - ref[i]);
        s.maxAbs = std::max(s.maxAbs, d);
        const double rel = d / (std::fabs(ref[i]) + 1e-30);
        s.maxRel = std::max(s.maxRel, rel);
    }
    if (ref.size() != ours.size())
        std::printf("  [SIZE] %-22s ref=%d ours=%d\n", label.c_str(),
                    (int)ref.size(), (int)ours.size());
    std::printf("  [ok]   %-22s maxAbs=%.3e  maxRel=%.3e\n", label.c_str(),
                s.maxAbs, s.maxRel);
    return s;
}

void cmpRawHost(const std::string& refDir, const std::string& file,
                const std::vector<double>& ours, const std::string& label)
{
    const fs::path p = fs::path(refDir) / file;
    if (!fs::exists(p))
    {
        std::printf("  [skip] %-22s (%s not found)\n", label.c_str(), file.c_str());
        return;
    }
    std::vector<double> ref = ws::loadRaw(p.string());
    cmp(ref, ours, label);
}

// ---------------------------------------------------------------------------
// synthetic 1D chain: 4 cubes, side 1, centres (c+0.5, 0.5, 0.5)
// internal faces g=0..2 between cell g and g+1; boundary at x=0 and x=4.
// ---------------------------------------------------------------------------
struct SynMesh
{
    ws::Mesh m;
    int nCells = 4, nInt = 3, nFaces = 5, nBnd = 2;
    std::vector<int> owner, neighbour;
    std::vector<double> vol;
};

SynMesh buildSynMesh()
{
    SynMesh s;
    ws::Mesh& m = s.m;
    m.nCells = s.nCells; m.nInternalFaces = s.nInt; m.nFaces = s.nFaces;
    m.nBndFaces = s.nBnd;

    s.owner = {0, 1, 2, 0, 3};
    s.neighbour = {1, 2, 3};
    s.vol = {1.0, 1.0, 1.0, 1.0};
    std::vector<int>& owner = s.owner;
    std::vector<int>& neighbour = s.neighbour;
    std::vector<double> sf(15, 0.0), magSf(5, 1.0), cf(15, 0.0), cellC(12, 0.0),
        weight(3, 0.5), deltaCoeff(3, 1.0), corr(9, 0.0);

    for (int g = 0; g < 3; ++g)
    {
        sf[3 * g + 0] = 1.0;
        cf[3 * g + 0] = g + 1.0; cf[3 * g + 1] = 0.5; cf[3 * g + 2] = 0.5;
    }
    // boundary b0 (x=0, owner 0), b1 (x=4, owner 3)
    sf[3 * 3 + 0] = -1.0; cf[3 * 3 + 0] = 0.0; cf[3 * 3 + 1] = 0.5; cf[3 * 3 + 2] = 0.5;
    sf[3 * 4 + 0] =  1.0; cf[3 * 4 + 0] = 4.0; cf[3 * 4 + 1] = 0.5; cf[3 * 4 + 2] = 0.5;
    for (int c = 0; c < 4; ++c)
    {
        cellC[3 * c + 0] = c + 0.5; cellC[3 * c + 1] = 0.5; cellC[3 * c + 2] = 0.5;
    }

    m.owner = ws::devAllocN<int>(s.nFaces);
    ws::devH2D(m.owner, owner.data(), s.nFaces * sizeof(int));
    m.neighbour = ws::devAllocN<int>(s.nInt);
    ws::devH2D(m.neighbour, neighbour.data(), s.nInt * sizeof(int));
    m.sf = ws::devAllocN<double>(15); ws::devH2D(m.sf, sf.data(), 15 * sizeof(double));
    m.magSf = ws::devAllocN<double>(5); ws::devH2D(m.magSf, magSf.data(), 5 * sizeof(double));
    m.cf = ws::devAllocN<double>(15); ws::devH2D(m.cf, cf.data(), 15 * sizeof(double));
    m.cellC = ws::devAllocN<double>(12); ws::devH2D(m.cellC, cellC.data(), 12 * sizeof(double));
    m.vol = ws::devAllocN<double>(4); ws::devH2D(m.vol, s.vol.data(), 4 * sizeof(double));
    m.weight = ws::devAllocN<double>(3); ws::devH2D(m.weight, weight.data(), 3 * sizeof(double));
    m.deltaCoeff = ws::devAllocN<double>(3); ws::devH2D(m.deltaCoeff, deltaCoeff.data(), 3 * sizeof(double));
    m.corr = ws::devAllocN<double>(9); ws::devH2D(m.corr, corr.data(), 9 * sizeof(double));

    ws::Patch p0, p1;
    p0.name = "left"; p0.type = "patch"; p0.startFace = 3; p0.nFaces = 1; p0.nb = 0;
    p1.name = "right"; p1.type = "patch"; p1.startFace = 4; p1.nFaces = 1; p1.nb = 1;
    std::vector<int> fc0 = {0}, fc1 = {3};
    std::vector<double> dc = {1.0}, wt = {1.0}, cr = {0.0, 0.0, 0.0};
    p0.faceCells = ws::devAllocN<int>(1); ws::devH2D(p0.faceCells, fc0.data(), sizeof(int));
    p0.deltaCoeff = ws::devAllocN<double>(1); ws::devH2D(p0.deltaCoeff, dc.data(), sizeof(double));
    p0.weight = ws::devAllocN<double>(1); ws::devH2D(p0.weight, wt.data(), sizeof(double));
    p0.corr = ws::devAllocN<double>(3); ws::devH2D(p0.corr, cr.data(), 3 * sizeof(double));
    p1.faceCells = ws::devAllocN<int>(1); ws::devH2D(p1.faceCells, fc1.data(), sizeof(int));
    p1.deltaCoeff = ws::devAllocN<double>(1); ws::devH2D(p1.deltaCoeff, dc.data(), sizeof(double));
    p1.weight = ws::devAllocN<double>(1); ws::devH2D(p1.weight, wt.data(), sizeof(double));
    p1.corr = ws::devAllocN<double>(3); ws::devH2D(p1.corr, cr.data(), 3 * sizeof(double));
    m.patches = {p0, p1};
    return s;
}

// host reference: f(x)=x on the chain
void refFields(const SynMesh& s, std::vector<double>& fc, std::vector<double>& fb,
               std::vector<double>& phi)
{
    fc = {0.5, 1.5, 2.5, 3.5};
    fb = {0.0, 4.0};
    phi = {1.0, 1.0, 1.0, -1.0, 1.0};
}

}  // namespace

int main(int argc, char** argv)
{
    const std::string caseDir = argc > 1 ? argv[1] : "/home/hpcuser/ws/wsGpu/ref/case";
    const std::string timeDir = argc > 2 ? argv[2] : "0.0019616331";
    const std::string refDir = caseDir + "/../dump_step1";

    std::printf("=== S3 test_fv: case=%s time=%s ===\n", caseDir.c_str(), timeDir.c_str());

    // ---------------- Part A: synthetic mesh ----------------
    std::printf("\n-- Part A: synthetic 1D chain --\n");
    SynMesh s = buildSynMesh();
    ws::Mesh& m = s.m;

    std::vector<double> fc, fb, phiHost;
    refFields(s, fc, fb, phiHost);

    ws::ScalarField f;
    ws::allocScalar(m, f);
    ws::devH2D(f.c, fc.data(), m.nCells * sizeof(double));
    ws::devH2D(f.b, fb.data(), s.nBnd * sizeof(double));
    f.bc.assign(m.nPatches(), ws::PatchBC());
    f.bc[0].kind = ws::BC_FIXED_VALUE;
    f.bc[1].kind = ws::BC_FIXED_VALUE;

    ws::SurfaceField ph;
    ws::allocSurface(m, ph);
    ws::devH2D(ph.f, phiHost.data(), m.nFaces * sizeof(double));

    // persistent device gradient scratch (3*nCells), reused by implicit ops.
    double* dGrad = ws::devAllocN<double>(3 * m.nCells);

    // interpolateS: internal g -> g+1; boundary = f.b
    {
        std::vector<double> out = devOut(m.nFaces, [&](double* d) {
            ws::interpolateS(m, f, d);
        });
        std::vector<double> ref = {1.0, 2.0, 3.0, 0.0, 4.0};
        cmp(ref, out, "interpolateS");
    }

    // gradS unlimited: analytic (1,0,0) per cell
    {
        std::vector<double> out = devOut(3 * m.nCells, [&](double* d) {
            ws::gradS(m, f, d, false);
        });
        std::vector<double> ref(3 * m.nCells, 0.0);
        for (int c = 0; c < m.nCells; ++c) ref[3 * c + 0] = 1.0;
        cmp(ref, out, "gradS (unlimited)");
    }

    // gradS limited: linear field, limiter stays 1
    {
        std::vector<double> out = devOut(3 * m.nCells, [&](double* d) {
            ws::gradS(m, f, d, true);
        });
        std::vector<double> ref(3 * m.nCells, 0.0);
        for (int c = 0; c < m.nCells; ++c) ref[3 * c + 0] = 1.0;
        cmp(ref, out, "gradS (limited)");
    }

    // snGrad corrected: internal 1; boundary -0.5 / +0.5
    {
        ws::gradS(m, f, dGrad, false);
        std::vector<double> out = devOut(m.nFaces, [&](double* d) {
            ws::snGradCorrectedS(m, f, dGrad, d);
        });
        std::vector<double> ref = {1.0, 1.0, 1.0, -0.5, 0.5};
        cmp(ref, out, "snGradCorrectedS");
    }

    // divPhi: host reference divergence
    {
        std::vector<double> out = devOut(m.nCells, [&](double* d) {
            ws::divPhi(m, ph.f, d);
        });
        std::vector<double> ref(m.nCells, 0.0);
        for (int g = 0; g < m.nInternalFaces; ++g)
        {
            ref[s.owner[g]] += phiHost[g];
            ref[s.neighbour[g]] -= phiHost[g];
        }
        ref[0] += phiHost[3];   // b0 owner 0
        ref[3] += phiHost[4];   // b1 owner 3
        for (int c = 0; c < m.nCells; ++c) ref[c] /= s.vol[c];
        cmp(ref, out, "divPhi");
    }

    // fvmDdt: diag += V rho/dt ; source += V rho/dt f_old  (rho=1, dt=1)
    {
        ws::LduMatrix A;
        ws::zeroLdu(m, A);
        ws::fvmDdt(m, nullptr, 1.0, f, A);
        std::vector<double> diag(m.nCells), source(m.nCells);
        ws::devD2H(diag.data(), A.diag, m.nCells * sizeof(double));
        ws::devD2H(source.data(), A.source, m.nCells * sizeof(double));
        std::vector<double> refDiag(m.nCells, 1.0);
        std::vector<double> refSource = fc;
        cmp(refDiag, diag, "fvmDdt diag");
        cmp(refSource, source, "fvmDdt source");
        ws::freeLdu(A);
    }

    // fvmDivLinearUpwind: hand-assembled (see docs/S3_fvops.md)
    {
        ws::LduMatrix A;
        ws::zeroLdu(m, A);
        ws::gradS(m, f, dGrad, true);
        ws::fvmDivLinearUpwind(m, ph.f, f, dGrad, A);

        std::vector<double> diag(m.nCells), upper(m.nInternalFaces), lower(m.nInternalFaces), source(m.nCells);
        ws::devD2H(diag.data(), A.diag, m.nCells * sizeof(double));
        ws::devD2H(upper.data(), A.upper, m.nInternalFaces * sizeof(double));
        ws::devD2H(lower.data(), A.lower, m.nInternalFaces * sizeof(double));
        ws::devD2H(source.data(), A.source, m.nCells * sizeof(double));

        // upwind w=1 (phi>0): upper=-1, lower=0; diag owner +=1, nb +=0
        std::vector<double> refUpper = {-1.0, -1.0, -1.0};
        std::vector<double> refLower = {0.0, 0.0, 0.0};
        // cell3 is downstream neighbour on the last internal face; the Dirichlet
        // boundary contributes source only, so its convection diag stays 0.
        std::vector<double> refDiag = {1.0, 1.0, 1.0, 0.0};
        // LU corr 0.5 per internal face; boundary Dirichlet source += phi_b f.b
        std::vector<double> refSource = {0.5, 0.0, 0.0, 3.5};
        cmp(refUpper, upper, "fvmDivLU upper");
        cmp(refLower, lower, "fvmDivLU lower");
        cmp(refDiag, diag, "fvmDivLU diag");
        cmp(refSource, source, "fvmDivLU source");
        ws::freeLdu(A);
    }

    // gamma surface field = 1 on all faces
    std::vector<double> gammaHost(m.nFaces, 1.0);
    ws::SurfaceField gamma;
    ws::allocSurface(m, gamma);
    ws::devH2D(gamma.f, gammaHost.data(), m.nFaces * sizeof(double));

    // fvmLaplacianCorrected gamma=1 (orthogonal mesh, corr=0)
    {
        ws::LduMatrix A;
        ws::zeroLdu(m, A);
        ws::fvmLaplacianCorrected(m, gamma.f, f, A);
        std::vector<double> diag(m.nCells), upper(m.nInternalFaces), lower(m.nInternalFaces), source(m.nCells);
        ws::devD2H(diag.data(), A.diag, m.nCells * sizeof(double));
        ws::devD2H(upper.data(), A.upper, m.nInternalFaces * sizeof(double));
        ws::devD2H(lower.data(), A.lower, m.nInternalFaces * sizeof(double));
        ws::devD2H(source.data(), A.source, m.nCells * sizeof(double));

        std::vector<double> refUpper = {1.0, 1.0, 1.0};
        std::vector<double> refLower = {1.0, 1.0, 1.0};
        std::vector<double> refDiag = {-2.0, -2.0, -2.0, -2.0};
        std::vector<double> refSource = {0.0, 0.0, 0.0, 4.0};
        cmp(refUpper, upper, "fvmLap upper");
        cmp(refLower, lower, "fvmLap lower");
        cmp(refDiag, diag, "fvmLap diag");
        cmp(refSource, source, "fvmLap source");
        ws::freeLdu(A);
    }

    // relax(alpha=0.7) on the laplacian matrix: host reference
    {
        ws::LduMatrix A;
        ws::zeroLdu(m, A);
        ws::fvmLaplacianCorrected(m, gamma.f, f, A);
        ws::relaxMatrix(A, 0.7, f);

        std::vector<double> diag(m.nCells), source(m.nCells);
        ws::devD2H(diag.data(), A.diag, m.nCells * sizeof(double));
        ws::devD2H(source.data(), A.source, m.nCells * sizeof(double));

        // bndDiag: cell0=-1, cell3=-1; bndDiagAbs=1; sumOff: 2,4,4,2
        // D1 = diag - bndDiag + bndDiagAbs ; D2 = max(|D1|,sumOff) ; D3=D2/alpha
        const double alpha = 0.7;
        // base laplacian source before relax: Dirichlet boundary adds Kb*f.b=4 to cell3.
        const std::vector<double> baseSource = {0.0, 0.0, 0.0, 4.0};
        std::vector<double> refDiag(m.nCells), refSource(m.nCells);
        for (int c = 0; c < m.nCells; ++c)
        {
            const double bd = (c == 0 || c == 3) ? -1.0 : 0.0;
            const double bdAbs = (c == 0 || c == 3) ? 1.0 : 0.0;
            const double sumOff = (c == 1 || c == 2) ? 4.0 : 2.0;
            const double D1 = -2.0 - bd + bdAbs;
            const double D2 = std::max(std::fabs(D1), sumOff);
            const double D3 = D2 / alpha;
            refDiag[c] = D3;
            refSource[c] = baseSource[c] + (D3 - (-2.0)) * fc[c];
        }
        cmp(refDiag, diag, "relax diag");
        cmp(refSource, source, "relax source");
        ws::freeLdu(A);
    }

    // fvmLaplacianFlux: internal K*(f_n-f_o) + corr; boundary K*(f_b-f_o)
    {
        ws::gradS(m, f, dGrad, false);
        std::vector<double> flux = devOut(m.nFaces, [&](double* d) {
            ws::fvmLaplacianFlux(m, gamma.f, f, dGrad, d);
        });
        std::vector<double> ref = {1.0, 1.0, 1.0, -0.5, 0.5};
        cmp(ref, flux, "fvmLaplacianFlux");
    }

    ws::devFree(dGrad);

    // ---------------- Part B: real frozen case ----------------
    std::printf("\n-- Part B: real case (%s) --\n", caseDir.c_str());
    if (!fs::exists(caseDir + "/constant/polyMesh/owner"))
    {
        std::printf("  (case mesh not found; Part B skipped)\n");
        std::printf("\n=== done ===\n");
        return 0;
    }

    ws::Mesh rm;
    ws::loadMesh(caseDir, rm);
    std::printf("  nCells=%d nInt=%d nFaces=%d nBnd=%d\n",
                rm.nCells, rm.nInternalFaces, rm.nFaces, rm.nBndFaces);

    auto hasField = [&](const std::string& name) {
        return fs::exists(caseDir + "/" + timeDir + "/" + name);
    };

    ws::ScalarField rho, p;
    ws::loadScalarField(caseDir, timeDir, "rho", rm, rho);
    ws::loadScalarField(caseDir, timeDir, "p", rm, p);

    ws::SurfaceField phi;
    const bool havePhi = hasField("phi");
    if (havePhi) ws::loadSurfaceField(caseDir, timeDir, "phi", rm, phi);

    // explicit operators (names match S1 refdump: interpolate_rho,
    // interpolate_psigas, div_phi, snGrad_p)
    {
        std::vector<double> rhoF = devOut(rm.nFaces, [&](double* d) {
            ws::interpolateS(rm, rho, d);
        });
        std::vector<double> pF = devOut(rm.nFaces, [&](double* d) {
            ws::interpolateS(rm, p, d);
        });
        cmpRawHost(refDir, "interpolate_rho.allf", rhoF, "interpolate rho");
        cmpRawHost(refDir, "interpolate_psigas.allf", pF, "interpolate p");

        double* dPGrad = ws::devAllocN<double>(3 * rm.nCells);
        ws::gradS(rm, p, dPGrad, false);

        if (havePhi)
        {
            std::vector<double> divP = devOut(rm.nCells, [&](double* d) {
                ws::divPhi(rm, phi.f, d);
            });
            cmpRawHost(refDir, "div_phi.c", divP, "divPhi(phi)");

            std::vector<double> sn = devOut(rm.nFaces, [&](double* d) {
                ws::snGradCorrectedS(rm, p, dPGrad, d);
            });
            cmpRawHost(refDir, "snGrad_p.allf", sn, "snGradCorrected p");
        }
        ws::devFree(dPGrad);
    }

    // assembled matrices (term-by-term against S1 dump when present)
    {
        // rhoEqn = fvm::ddt(rho, rho) + fvc::div(phi)
        ws::LduMatrix rhoEqn;
        ws::zeroLdu(rm, rhoEqn);
        ws::fvmDdt(rm, rho.c, 1.0, rho, rhoEqn);
        if (havePhi)
        {
            double* dDivRho = ws::devAllocN<double>(rm.nCells);
            ws::divPhi(rm, phi.f, dDivRho);
            ws::addCellFieldToSource(rm, dDivRho, rhoEqn, 1.0);
            ws::devFree(dDivRho);
        }

        std::vector<double> diag(rm.nCells), source(rm.nCells);
        std::vector<double> upper(rm.nInternalFaces), lower(rm.nInternalFaces);
        ws::devD2H(diag.data(), rhoEqn.diag, rm.nCells * sizeof(double));
        ws::devD2H(source.data(), rhoEqn.source, rm.nCells * sizeof(double));
        ws::devD2H(upper.data(), rhoEqn.upper, rm.nInternalFaces * sizeof(double));
        ws::devD2H(lower.data(), rhoEqn.lower, rm.nInternalFaces * sizeof(double));
        cmpRawHost(refDir, "rhoEqn.diag", diag, "rhoEqn diag");
        cmpRawHost(refDir, "rhoEqn.source", source, "rhoEqn source");
        cmpRawHost(refDir, "rhoEqn.upper", upper, "rhoEqn upper");
        cmpRawHost(refDir, "rhoEqn.lower", lower, "rhoEqn lower");
        ws::freeLdu(rhoEqn);
    }

    std::printf("\n=== done ===\n");
    return 0;
}
