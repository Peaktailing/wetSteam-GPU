// wsfv.h -- 独立单卡 GPU 离散热力学(FV) PoC 的公共数据模型与模块接口
// wetSteamFoam GPU 移植 M0/M1（~/ws/wsGpu）。所有物理量一律 double。
//
// 约定（与 OpenFOAM-7 lduMatrix / fvMatrix 一致）：
//   * 面序：全局面号 0..nInternalFaces-1 为内部面，其后按 patch 顺序连续排布；
//     patch p 占 [p.startFace, p.startFace + p.nFaces)，对应 boundary face 索引
//     bi = globalFace - nInternalFaces。
//   * LduMatrix 的 diag/upper/lower/source 为“未除体积”的原始系数（OF lduMatrix 口径）：
//       (A psi)_i = diag_i*psi_i + sum_{owner=i} upper_f*psi_nb + sum_{neighbour=i} lower_f*psi_own
//       solve: A psi = source
//     OF 的 UEqn.A() = diag/V，UEqn.H() = (source - offdiag*psi)/V。
//   * 向量场：内部存储交错 xyz：arr[3*i+k]，k=0,1,2。
//   * 张量场（gradV 输出）：arr[9*i + 3*r + c] = d(U_r)/d(x_c)（行=分量 r，列=坐标 c）。
//
// 文件归属（并行开发，勿改别人拥有的文件）：
//   include/wsfv.h, include/wsthermo.h, src/gpu_util.cu, src/poc.cu, build.sh   -> 主 agent
//   src/meshio.cpp, tests/test_mesh.cpp                                        -> S2
//   src/fv.cpp, src/fv_kernels.cu, tests/test_fv.cpp                           -> S3
//   src/ldu.cpp, src/ldu_kernels.cu, tests/test_ldu.cpp, tests/bench_spmv.cu   -> S4
//   src/thermo.cu, tests/test_thermo.cpp                                       -> S5
//   refdump/ (OF 探针树)                                                       -> S1
#ifndef WSFV_H
#define WSFV_H

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>
#include <vector>

namespace ws {

#define WS_CHECK(cond, ...)                                                    \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "WS_CHECK failed at %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                                 \
            std::fprintf(stderr, "\n");                                        \
            std::fflush(stderr);                                               \
            std::_Exit(1);                                                     \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// device memory / timing helpers  (src/gpu_util.cu, owner: main)
// ---------------------------------------------------------------------------
void*  devAlloc(size_t nbytes);                 // cudaMalloc + zero-fill
void   devFree(void* p);
void   devH2D(void* dev, const void* host, size_t nbytes);
void   devD2H(void* host, const void* dev, size_t nbytes);
void   devSync();
double devNowMs();                              // wall clock, ms (monotonic)

template <class T>
T* devAllocN(size_t n) { return reinterpret_cast<T*>(devAlloc(n * sizeof(T))); }

// ---------------------------------------------------------------------------
// Mesh (single domain; device-resident SoA)                     (filled by S2)
// ---------------------------------------------------------------------------
struct Patch {
    std::string name;
    std::string type;          // OF patch type string: patch / wall / cyclic / symmetryPlane / empty ...
    int startFace = 0;         // global face id of first face
    int nFaces = 0;
    int nb = 0;                // boundary index (0-based, == index in Mesh::patches)
    // ---- device arrays, length nFaces ----
    int*    faceCells  = nullptr;   // owner cell of each patch face
    double* deltaCoeff = nullptr;   // OF boundary deltaCoeffs
    double* weight     = nullptr;   // OF linear interpolation weight (owner side)
    double* corr       = nullptr;   // 3*nFaces: OF boundary non-orthogonal correction vector
};

// Host-side raw mesh topology for wallDist (OF7 cellDistFuncs::correctBoundary*Cells).
// Kept OUT of Mesh because several CUDA kernels take `const Mesh m` by value; adding
// large std::vector members there makes every kernel launch deep-copy the topology.
const std::vector<double>& meshHostPts();
const std::vector<std::vector<int>>& meshHostFaces();

struct Mesh {
    int nCells = 0, nInternalFaces = 0, nFaces = 0, nPoints = 0, nBndFaces = 0;
    // ---- device arrays ----
    int*    owner      = nullptr;   // [nFaces]
    int*    neighbour  = nullptr;   // [nInternalFaces]
    double* sf         = nullptr;   // [3*nFaces]  face area vectors
    double* magSf      = nullptr;   // [nFaces]
    double* cf         = nullptr;   // [3*nFaces]  face centres
    double* cellC      = nullptr;   // [3*nCells]  cell centres
    double* vol        = nullptr;   // [nCells]    cell volumes
    double* weight     = nullptr;   // [nInternalFaces] owner linear-interp weight
    double* deltaCoeff = nullptr;   // [nInternalFaces] orthogonal 1/|Cn-Co|
    double* nonOrthDeltaCoeff = nullptr; // [nInternalFaces] OF corrected deltaCoeffs = 1/max(delta & n, 0.05*|delta|)
    double* corr       = nullptr;   // [3*nInternalFaces] non-orthogonal correction vectors
    std::vector<Patch> patches;
    int nPatches() const { return (int)patches.size(); }
    int patchId(const std::string& name) const;                     // -1 if absent
    int patchIdByType(const std::string& type, int nth = 0) const;  // nth match, -1 if absent
};

// boundary face index bi (0..nBndFaces-1) == global face (nInternalFaces + bi)

// ---------------------------------------------------------------------------
// Field BC metadata (parsed by S2 from the field file, used by BC code)
// ---------------------------------------------------------------------------
enum BCKind {
    BC_FIXED_VALUE = 0,
    BC_ZERO_GRADIENT = 1,
    BC_SYMMETRY = 2,                       // symmetryPlane / symmetry
    BC_CYCLIC = 3,
    BC_NOSLIP = 4,
    BC_INLET_OUTLET = 5,
    BC_PRESSURE_INLET_OUTLET_VELOCITY = 6,
    BC_PRESSURE_INLET_VELOCITY = 7,
    BC_TOTAL_PRESSURE = 8,
    BC_CALCULATED = 9,
    BC_KQR_WALL_FUNCTION = 10,
    BC_OMEGA_WALL_FUNCTION = 11,
    BC_NUTK_WALL_FUNCTION = 12,
    BC_ALPHAT_WALL_FUNCTION = 13,
    BC_UNKNOWN = 99
};

struct PatchBC {
    int kind = BC_UNKNOWN;
    double v[3] = {0.0, 0.0, 0.0};   // fixedValue / inletValue (inletOutlet) / etc.
    double p0 = 0.0;                 // totalPressure p0
    double gamma = 1.0;              // totalPressure gamma
    std::string typeName;            // raw OF patchField type string
    std::string otherPatch;          // cyclic: neighbourPatch name
};

struct ScalarField {                 // volScalarField, device-resident
    int nCells = 0, nBnd = 0;
    double* c = nullptr;             // [nCells]
    double* b = nullptr;             // [nBndFaces]  evaluated boundary face value (OF boundaryField)
    double* bn = nullptr;            // optional [nBndFaces] coupled patchNeighbourField for matrix boundary source (cyclic transformed component); null => use b
    std::vector<PatchBC> bc;         // host, size nPatches
};

struct VectorField {                 // volVectorField, device-resident (interleaved xyz)
    int nCells = 0, nBnd = 0;
    double* c = nullptr;             // [3*nCells]
    double* b = nullptr;             // [3*nBndFaces] evaluated boundary face value (OF boundaryField)
    double* bn = nullptr;            // optional [3*nBndFaces] coupled patchNeighbourField for cyclic matrix boundary source (full R(2a)U)
    std::vector<PatchBC> bc;
};

struct SurfaceField {                // surfaceScalarField on all faces
    int nInt = 0, nFaces = 0;
    double* f = nullptr;             // [nFaces]
};

// ---------------------------------------------------------------------------
// LDU matrix (OpenFOAM lduMatrix semantics: raw coefficients, see header)
// ---------------------------------------------------------------------------
// NOTE (organizer, 12-16 13:05): matrices are BC-FOLDED: diag/source already contain
// the boundary internalCoeffs/boundaryCoeffs contributions (diag = diag_raw + boundaryDiag,
// source = source_raw + boundarySource).  bndDiag keeps the boundaryDiag part only
// (sum of internalCoeffs per cell) so that fvMatrix::H()/A()/relax() can be reproduced:
//   A()    = diag / V
//   H()    = (source - offdiag(psi)) / V - bndDiag * psi / V
//   relax  : D0 = diag - bndDiag ;  source += bndDiag * psi
struct LduMatrix {
    int nCells = 0, nFaces = 0;
    double* diag   = nullptr;        // [nCells]            (folded)
    double* upper  = nullptr;        // [nInternalFaces]
    double* lower  = nullptr;        // [nInternalFaces]
    double* source = nullptr;        // [nCells]            (folded)
    double* bndDiag = nullptr;       // [nCells]  OF boundaryDiag (signed sum of internalCoeffs)
    double* bndDiagAbs = nullptr;    // [nCells]  sum of max_c |internalCoeffs_c| (OF relax() first loop)
    double* bndOff = nullptr;        // [nCells]  coupled |boundaryCoeffs| sum (OF relax sumOff boundary part)
    double* bndCoupled = nullptr;    // [nCells]  coupled signed internalCoeffs sum
    double* bndSrc = nullptr;        // [nCells]  boundarySource folded into source (boundaryCoeffs*boundaryValue); non-orth corr excluded
};

struct LduVectorMatrix {             // fvVectorMatrix: scalar ldu + vector source
    int nCells = 0, nFaces = 0;
    double* diag   = nullptr;        // folded
    double* upper  = nullptr;
    double* lower  = nullptr;
    double* source = nullptr;        // [3*nCells], interleaved xyz
    double* bndDiag = nullptr;       // [nCells]  signed sum of internalCoeffs
    double* bndDiagAbs = nullptr;    // [nCells]  sum of max_c |internalCoeffs_c|
    double* bndOff = nullptr;        // [nCells]  coupled |boundaryCoeffs| sum
    double* bndCoupled = nullptr;    // [nCells]  coupled signed internalCoeffs sum
};

struct SolveCtrl {
    double tol = 1e-9;               // OF: tolerance
    double relTol = 0.0;             // OF: relTol
    int    maxIter = 100;
    int    nSweeps = 2;              // smoothSolver: nSweeps
};
struct SolveInfo {
    int    iters = 0;
    double initRes = 0.0, finalRes = 0.0;
};

// ---------------------------------------------------------------------------
// S2: mesh / field I/O + geometry            (src/meshio.cpp, tests/test_mesh.cpp)
// ---------------------------------------------------------------------------
// Reads <caseDir>/constant/polyMesh (ascii), computes ALL geometry (OpenFOAM
// formulas) and uploads to device. Also fills patches/nBndFaces.
void loadMesh(const std::string& caseDir, Mesh& m);

// Reads <caseDir>/<timeDir>/<name> volScalarField / volVectorField (ascii) into
// device-resident field (allocates c/b). Fills .bc from boundaryField entries.
void loadScalarField(const std::string& caseDir, const std::string& timeDir,
                     const std::string& name, const Mesh& m, ScalarField& f);
void loadVectorField(const std::string& caseDir, const std::string& timeDir,
                     const std::string& name, const Mesh& m, VectorField& f);
// surfaceScalarField (e.g. phi): reads internalField + boundaryField -> [nFaces]
void loadSurfaceField(const std::string& caseDir, const std::string& timeDir,
                      const std::string& name, const Mesh& m, SurfaceField& f);

void allocScalar(const Mesh& m, ScalarField& f);
void allocVector(const Mesh& m, VectorField& f);
void allocSurface(const Mesh& m, SurfaceField& f);

// host readback / write helpers (cell part)
std::vector<double> getScalarCell(const ScalarField& f);
std::vector<double> getScalarBnd(const ScalarField& f);
std::vector<double> getVectorCell(const VectorField& f);
std::vector<double> getVectorBnd(const VectorField& f);
std::vector<double> getSurface(const SurfaceField& f);

// raw device dump / compare helpers (float64, no header)
void dumpRaw(const std::string& path, const double* dev, size_t n);
std::vector<double> loadRaw(const std::string& path);

// ---------------------------------------------------------------------------
// S3: FV operators + implicit assembly      (src/fv*.cu, tests/test_fv.cpp)
// All functions act on device arrays. "faces" arrays are [nFaces] (or [3*nFaces]
// for vector face values), patch faces last, global face order.
// ---------------------------------------------------------------------------

// ---- explicit (fvc::) ----
// linear interpolation to all faces: f_face = w*f_own + (1-w)*f_oth  (OF linear)
void interpolateS(const Mesh& m, const ScalarField& f, double* outFaces);
void interpolateV(const Mesh& m, const VectorField& f, double* outFaces);

// Gauss gradient of scalar -> [3*nCells]; limited=true: 'cellLimited Gauss linear 1'
void gradS(const Mesh& m, const ScalarField& f, double* outCells, bool limited);
// Gauss gradient of vector -> [9*nCells] (3*r+c = d(U_r)/d(x_c)); limited same as above
void gradV(const Mesh& m, const VectorField& f, double* outTensors, bool limited);

// fvc::div(phi): out[i] = (sum_out phi)/V   (per-volume like GeometricField)
void divPhi(const Mesh& m, const double* phiFaces, double* outCells);

// corrected snGrad on all faces: out[f] = (f_opp - f_own)*deltaCoeff + corr & grad(own)
// (OF snGradScheme 'corrected'; for internal faces & boundary faces)
void snGradCorrectedS(const Mesh& m, const ScalarField& f, const double* gradCells, double* outFaces);

// linearUpwind face values on ALL faces (internal: f_up + grad_up & (cf - C_up); boundary: f.b)
// gradCells from gradS(f, limited=true). phiFaces decides upwind direction.
void linearUpwindFaceS(const Mesh& m, const double* phiFaces, const ScalarField& f,
                       const double* gradCells, double* outFaces);
// its divergence form: out[c] = div(phi * faceValues)/V  (convenience, = fvc::div(phi,f) with linearUpwind)
void divLinearUpwindS(const Mesh& m, const double* phiFaces, const ScalarField& f,
                      const double* gradCells, double* outCells);

// ---- implicit (fvm::) : accumulate into zero-initialised matrix, A*psi = source ----
void zeroLdu(const Mesh& m, LduMatrix& A);        // allocates and zeroes
void zeroLduV(const Mesh& m, LduVectorMatrix& A);
void freeLdu(LduMatrix& A);
void freeLduV(LduVectorMatrix& A);

// fvm::ddt(rho, f) Euler: diag += V*rho/dt ; source += V*rho/dt * f_old   (rho may be null => rho=1)
void fvmDdt(const Mesh& m, const double* rhoCells, double dt, const ScalarField& fOld, LduMatrix& A);
void fvmDdtV(const Mesh& m, const double* rhoCells, double dt, const VectorField& fOld, LduVectorMatrix& A);

// fvm::div(phi, f) with 'Gauss linearUpwind' (implicit upwind part + explicit linearUpwind correction)
void fvmDivLinearUpwind(const Mesh& m, const double* phiFaces, const ScalarField& f,
                        const double* gradCells, LduMatrix& A);
void fvmDivLinearUpwindV(const Mesh& m, const double* phiFaces, const VectorField& f,
                         const double* gradTensors, LduVectorMatrix& A);

// fvm::div(phi, f) with 'Gauss linear' (implicit linear interpolation weights)
void fvmDivLinear(const Mesh& m, const double* phiFaces, const ScalarField& f, LduMatrix& A);

// fvm::laplacian(gammaFaces, f) with 'Gauss linear corrected' (gamma on all faces [nFaces]).
// Adds implicit orthogonal part (diag/upper/lower) AND explicit non-orth part into source.
void fvmLaplacianCorrected(const Mesh& m, const double* gammaFaces, const ScalarField& f, LduMatrix& A);

// fvm::laplacian(gamma, f) face flux for pEqn.flux(): owner->neighbour positive.
// internal: gamma*|Sf|*deltaCoeff*(f_n - f_o) + gamma*|Sf|*(corr & grad_f);
// Dirichlet boundary: gamma*|Sf|*deltaCoeff*(f.b - f_o); zeroGradient: 0.
void fvmLaplacianFlux(const Mesh& m, const double* gammaFaces, const ScalarField& f,
                      const double* gradCells, double* outFlux);

// fvm::div(phi, f) face flux (Gauss linear) for pEqn.flux() in transonic mode:
// internal: phi*(w*f_o+(1-w)*f_n); zeroGradient: phi*f_c; cyclic: phi*(w*f_c+(1-w)*f.b); Dirichlet: phi*f.b.
void fvmDivLinearFlux(const Mesh& m, const double* phiFaces, const ScalarField& f,
                      double* outFlux);

// OpenFOAM fvMatrix::relax(alpha) on the assembled matrix (see fvMatrix.C relax)
void relaxMatrix(LduMatrix& A, double alpha, const ScalarField& f);
void relaxMatrixV(LduVectorMatrix& A, double alpha, const VectorField& f);

// convenience: add cosntant (per-volume) value into source: source += V*c   (for fvc:: terms if needed)
void addCellFieldToSource(const Mesh& m, const double* cellField, LduMatrix& A, double sign);
void addCellFieldToSourceV(const Mesh& m, const double* cellField3, LduVectorMatrix& A, double sign);

// ---------------------------------------------------------------------------
// S4: linear solvers + SpMV   (src/ldu*.cu, tests/test_ldu.cpp, bench_spmv.cu)
// ---------------------------------------------------------------------------
// OF smoothSolver + symGaussSeidel (nSweeps per call), on scalar field psi (in/out)
void solveSmoothSymGS(const Mesh& m, const LduMatrix& A, double* psiCell, double* psiBnd,
                      int nCells, int nBnd, const SolveCtrl& ctrl, SolveInfo& info);
// OF PBiCGStab + DILU (as fvSolution p/pFinal)
void solvePBiCGStabDILU(const Mesh& m, const LduMatrix& A, double* psiCell, double* psiBnd,
                        int nCells, int nBnd, const SolveCtrl& ctrl, SolveInfo& info);
// vector variant (smoothSolver symGS on 3 components; PBiCGStab per component if needed)
void solveSmoothSymGSV(const Mesh& m, const LduVectorMatrix& A, double* psiCell3, double* psiBnd3,
                       const SolveCtrl& ctrl, SolveInfo& info);

// SpMV: y = A*x (diag/upper/lower only, no boundary); x,y device [nCells]
void spmvLdu(const Mesh& m, const LduMatrix& A, const double* x, double* y);

// CSR mirror of the LDU sparsity for cuSPARSE bench (built by S4):
// rowPtr [nCells+1], colIdx [nnz], vals [nnz] device pointers
void lduToCsr(const Mesh& m, const LduMatrix& A, int** rowPtr, int** colIdx, double** vals, int* nnz);

}  // namespace ws

#endif  // WSFV_H