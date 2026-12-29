// fv_internal.h -- S3 internal device descriptors + kernel launcher declarations
// (shared between src/fv.cpp and src/fv_kernels.cu; not part of the public
// wsfv.h interface).
//
// LDU coefficient convention (wsfv.h / S4):
//   (A psi)_i = diag_i psi_i + sum_{owner=i} upper_f psi_nb
//             + sum_{neighbour=i} lower_f psi_own
// Solve A psi = source. bndDiag[c] = sum of boundary internalCoeffs (kept
// separate; folded diag already includes it).
#ifndef WSFV_FV_INTERNAL_H
#define WSFV_FV_INTERNAL_H

#include "wsfv.h"

namespace ws {

// Device mirror of one boundary patch (scalar/vector fields share layout).
// kind: 0 = Dirichlet (face value = field.b), 1 = zeroGradient/symmetry.
struct FvPatchDev
{
    int    startFace;
    int    nFaces;
    int    kind;
    const int*    faceCells;
    const double* deltaCoeff;
    const double* weight;
    const double* corr;   // 3*nFaces non-orthogonal correction vectors
};

// ---------------------------------------------------------------------------
// host-side helpers (fv.cpp)
// ---------------------------------------------------------------------------

// Build a device array of FvPatchDev from Mesh + field BC kinds.
// Caller frees with devFree(*devPatches).
void fvBuildPatches(const Mesh& m, const std::vector<PatchBC>& bc,
                    FvPatchDev*& devPatches);

// Host mirror of the last-built patch descriptors (for host-side launch
// grid sizing; do not dereference the device copy on the host).
const FvPatchDev* fvHostPatches();

// ---------------------------------------------------------------------------
// kernel launchers (fv_kernels.cu)
// ---------------------------------------------------------------------------

// ---- explicit (fvc::) ----

void kInterpolateS(const Mesh& m, const FvPatchDev* dp, const ScalarField& f,
                   double* outFaces);
void kInterpolateV(const Mesh& m, const FvPatchDev* dp, const VectorField& f,
                   double* outFaces);

// Gauss gradient. limited: cellLimited Gauss linear 1 (minmod).
void kGradS(const Mesh& m, const FvPatchDev* dp, const ScalarField& f,
            double* outCells, bool limited);
void kGradV(const Mesh& m, const FvPatchDev* dp, const VectorField& f,
            double* outTensors, bool limited);

// fvc::div(phi): out[c] = (sum out phi)/V
void kDivPhi(const Mesh& m, const FvPatchDev* dp, const double* phiFaces, double* outCells);

// corrected snGrad on all faces.
void kSnGradCorrectedS(const Mesh& m, const FvPatchDev* dp, const ScalarField& f,
                       const double* gradCells, double* outFaces);

// linearUpwind face values on all faces.
void kLinearUpwindFaceS(const Mesh& m, const FvPatchDev* dp,
                        const double* phiFaces, const ScalarField& f,
                        const double* gradCells, double* outFaces);
// div(phi * linearUpwind face)/V
void kDivLinearUpwindS(const Mesh& m, const FvPatchDev* dp,
                       const double* phiFaces, const ScalarField& f,
                       const double* gradCells, double* outCells);

// ---- implicit (fvm::) ----

void kZeroLdu(const Mesh& m, LduMatrix& A);
void kZeroLduV(const Mesh& m, LduVectorMatrix& A);

// fvm::ddt(rho, f) Euler. rho may be nullptr (rho=1).
void kFvmDdt(const Mesh& m, const double* rhoCells, double dt,
             const ScalarField& fOld, LduMatrix& A);
void kFvmDdtV(const Mesh& m, const double* rhoCells, double dt,
               const VectorField& fOld, LduVectorMatrix& A);

// fvm::div(phi, f) Gauss linearUpwind (implicit upwind + explicit LU correction)
void kFvmDivLU(const Mesh& m, const FvPatchDev* dp, const double* phiFaces,
               const ScalarField& f, const double* gradCells, LduMatrix& A);
void kFvmDivLUV(const Mesh& m, const FvPatchDev* dp, const double* phiFaces,
                const VectorField& f, const double* gradTensors, LduVectorMatrix& A);

// fvm::div(phi, f) Gauss linear (central weights)
void kFvmDivLinear(const Mesh& m, const FvPatchDev* dp, const double* phiFaces,
                   const ScalarField& f, LduMatrix& A);

// fvm::laplacian(gammaFaces, f) Gauss linear corrected (matrix + explicit corr)
void kFvmLaplacianCorrected(const Mesh& m, const FvPatchDev* dp,
                            const double* gammaFaces, const ScalarField& f, LduMatrix& A);

// fvm::laplacian(gamma, f) face flux (owner->neighbour positive), pEqn.flux()
void kFvmLaplacianFlux(const Mesh& m, const FvPatchDev* dp,
                       const double* gammaFaces, const ScalarField& f,
                       const double* gradCells, double* outFlux);
// fvm::div(phi, f) Gauss-linear face flux (transonic pEqn.flux())
void kFvmDivLinearFlux(const Mesh& m, const FvPatchDev* dp, const double* phiFaces,
                       const ScalarField& f, double* outFlux);

// fvMatrix::relax(alpha)
void kRelaxMatrix(const Mesh& m, LduMatrix& A, double alpha, const ScalarField& f);
void kRelaxMatrixV(const Mesh& m, LduVectorMatrix& A, double alpha, const VectorField& f);

// source += sign*V*cellField
void kAddCellFieldSource(const Mesh& m, const double* cellField, LduMatrix& A,
                         double sign);
void kAddCellFieldSourceV(const Mesh& m, const double* cellField3, LduVectorMatrix& A,
                          double sign);

}  // namespace ws

#endif  // WSFV_FV_INTERNAL_H
