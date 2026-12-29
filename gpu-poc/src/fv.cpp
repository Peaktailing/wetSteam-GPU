// fv.cpp -- S3 host orchestration for FV operators and implicit assembly.
// Kernels live in fv_kernels.cu; this file maps the public wsfv.h interface
// onto them, builds device patch descriptors, and manages LDU storage.
//
// Provenance and sign conventions: see docs/S3_fvops.md.
#include "wsfv.h"
#include "fv_internal.h"

namespace ws {

// Single-mesh process: cache the Mesh reference so operators whose public
// signature omits it (relaxMatrix) can still reach internal-face addressing.
namespace {
const Mesh* g_mesh = nullptr;
// Host mirror of the last-built patch descriptors. Kernels receive the device
// copy; host-side launcher loops read nFaces from this mirror (a device
// pointer must not be dereferenced on the host).
std::vector<FvPatchDev> g_hostPatches;
}

const FvPatchDev* fvHostPatches() { return g_hostPatches.data(); }

// ---------------------------------------------------------------------------
// device patch descriptor construction
// ---------------------------------------------------------------------------

void fvBuildPatches(const Mesh& m, const std::vector<PatchBC>& bc,
                    FvPatchDev*& devPatches)
{
    std::vector<FvPatchDev> host(m.nPatches());
    for (int pi = 0; pi < m.nPatches(); ++pi)
    {
        const Patch& p = m.patches[pi];
        host[pi].startFace = p.startFace;
        host[pi].nFaces = p.nFaces;
        const PatchBC& b = (pi < (int)bc.size()) ? bc[pi] : PatchBC();
        host[pi].kind = (b.kind == BC_CYCLIC) ? 2
                      : ((b.kind == BC_ZERO_GRADIENT || b.kind == BC_SYMMETRY) ? 1 : 0);
        host[pi].faceCells = p.faceCells;
        host[pi].deltaCoeff = p.deltaCoeff;
        host[pi].weight = p.weight;
        host[pi].corr = p.corr;
    }
    g_hostPatches = host;
    devPatches = devAllocN<FvPatchDev>(m.nPatches());
    devH2D(devPatches, host.data(), m.nPatches() * sizeof(FvPatchDev));
}

// ---------------------------------------------------------------------------
// LDU storage management
// ---------------------------------------------------------------------------

void zeroLdu(const Mesh& m, LduMatrix& A) { g_mesh = &m; kZeroLdu(m, A); }

void zeroLduV(const Mesh& m, LduVectorMatrix& A) { g_mesh = &m; kZeroLduV(m, A); }

void freeLdu(LduMatrix& A)
{
    devFree(A.diag); devFree(A.upper); devFree(A.lower); devFree(A.source);
    devFree(A.bndDiag); devFree(A.bndDiagAbs); devFree(A.bndOff); devFree(A.bndCoupled);
    devFree(A.bndSrc);
    A.diag = A.upper = A.lower = A.source = nullptr;
    A.bndDiag = A.bndDiagAbs = A.bndOff = A.bndCoupled = nullptr;
    A.bndSrc = nullptr;
}

void freeLduV(LduVectorMatrix& A)
{
    devFree(A.diag); devFree(A.upper); devFree(A.lower); devFree(A.source);
    devFree(A.bndDiag); devFree(A.bndDiagAbs); devFree(A.bndOff); devFree(A.bndCoupled);
    A.diag = A.upper = A.lower = A.source = nullptr;
    A.bndDiag = A.bndDiagAbs = A.bndOff = A.bndCoupled = nullptr;
}

// ---------------------------------------------------------------------------
// explicit (fvc::)
// ---------------------------------------------------------------------------

void interpolateS(const Mesh& m, const ScalarField& f, double* outFaces)
{
    FvPatchDev* dp;
    fvBuildPatches(m, f.bc, dp);
    kInterpolateS(m, dp, f, outFaces);
    devFree(dp);
}

void interpolateV(const Mesh& m, const VectorField& f, double* outFaces)
{
    FvPatchDev* dp;
    fvBuildPatches(m, f.bc, dp);
    kInterpolateV(m, dp, f, outFaces);
    devFree(dp);
}

void gradS(const Mesh& m, const ScalarField& f, double* outCells, bool limited)
{
    FvPatchDev* dp;
    fvBuildPatches(m, f.bc, dp);
    kGradS(m, dp, f, outCells, limited);
    devFree(dp);
}

void gradV(const Mesh& m, const VectorField& f, double* outTensors, bool limited)
{
    FvPatchDev* dp;
    fvBuildPatches(m, f.bc, dp);
    kGradV(m, dp, f, outTensors, limited);
    devFree(dp);
}

void divPhi(const Mesh& m, const double* phiFaces, double* outCells)
{
    FvPatchDev* dp;
    fvBuildPatches(m, std::vector<PatchBC>(), dp);
    kDivPhi(m, dp, phiFaces, outCells);
    devFree(dp);
}

void snGradCorrectedS(const Mesh& m, const ScalarField& f, const double* gradCells,
                      double* outFaces)
{
    FvPatchDev* dp;
    fvBuildPatches(m, f.bc, dp);
    kSnGradCorrectedS(m, dp, f, gradCells, outFaces);
    devFree(dp);
}

void linearUpwindFaceS(const Mesh& m, const double* phiFaces, const ScalarField& f,
                       const double* gradCells, double* outFaces)
{
    FvPatchDev* dp;
    fvBuildPatches(m, f.bc, dp);
    kLinearUpwindFaceS(m, dp, phiFaces, f, gradCells, outFaces);
    devFree(dp);
}

void divLinearUpwindS(const Mesh& m, const double* phiFaces, const ScalarField& f,
                      const double* gradCells, double* outCells)
{
    FvPatchDev* dp;
    fvBuildPatches(m, f.bc, dp);
    kDivLinearUpwindS(m, dp, phiFaces, f, gradCells, outCells);
    devFree(dp);
}

// ---------------------------------------------------------------------------
// implicit (fvm::)
// ---------------------------------------------------------------------------

void fvmDdt(const Mesh& m, const double* rhoCells, double dt,
            const ScalarField& fOld, LduMatrix& A)
{
    kFvmDdt(m, rhoCells, dt, fOld, A);
}

void fvmDdtV(const Mesh& m, const double* rhoCells, double dt,
             const VectorField& fOld, LduVectorMatrix& A)
{
    kFvmDdtV(m, rhoCells, dt, fOld, A);
}

void fvmDivLinearUpwind(const Mesh& m, const double* phiFaces, const ScalarField& f,
                        const double* gradCells, LduMatrix& A)
{
    FvPatchDev* dp;
    fvBuildPatches(m, f.bc, dp);
    kFvmDivLU(m, dp, phiFaces, f, gradCells, A);
    devFree(dp);
}

void fvmDivLinearUpwindV(const Mesh& m, const double* phiFaces, const VectorField& f,
                         const double* gradTensors, LduVectorMatrix& A)
{
    FvPatchDev* dp;
    fvBuildPatches(m, f.bc, dp);
    kFvmDivLUV(m, dp, phiFaces, f, gradTensors, A);
    devFree(dp);
}

void fvmDivLinear(const Mesh& m, const double* phiFaces, const ScalarField& f,
                  LduMatrix& A)
{
    FvPatchDev* dp;
    fvBuildPatches(m, f.bc, dp);
    kFvmDivLinear(m, dp, phiFaces, f, A);
    devFree(dp);
}

void fvmLaplacianCorrected(const Mesh& m, const double* gammaFaces, const ScalarField& f,
                           LduMatrix& A)
{
    FvPatchDev* dp;
    fvBuildPatches(m, f.bc, dp);
    kFvmLaplacianCorrected(m, dp, gammaFaces, f, A);
    devFree(dp);
}

// fvm::laplacian(gamma, f) face flux for pEqn.flux(): owner->neighbour positive.
void fvmLaplacianFlux(const Mesh& m, const double* gammaFaces, const ScalarField& f,
                      const double* gradCells, double* outFlux)
{
    FvPatchDev* dp;
    fvBuildPatches(m, f.bc, dp);
    kFvmLaplacianFlux(m, dp, gammaFaces, f, gradCells, outFlux);
    devFree(dp);
}

// fvm::div(phi, f) face flux for pEqn.flux() (transonic div(phid,p) term).
void fvmDivLinearFlux(const Mesh& m, const double* phiFaces, const ScalarField& f,
                      double* outFlux)
{
    FvPatchDev* dp;
    fvBuildPatches(m, f.bc, dp);
    kFvmDivLinearFlux(m, dp, phiFaces, f, outFlux);
    devFree(dp);
}

void relaxMatrix(LduMatrix& A, double alpha, const ScalarField& f)
{
    kRelaxMatrix(*g_mesh, A, alpha, f);
}

void relaxMatrixV(LduVectorMatrix& A, double alpha, const VectorField& f)
{
    kRelaxMatrixV(*g_mesh, A, alpha, f);
}

void addCellFieldToSource(const Mesh& m, const double* cellField, LduMatrix& A, double sign)
{
    kAddCellFieldSource(m, cellField, A, sign);
}

void addCellFieldToSourceV(const Mesh& m, const double* cellField3, LduVectorMatrix& A, double sign)
{
    kAddCellFieldSourceV(m, cellField3, A, sign);
}

}  // namespace ws
