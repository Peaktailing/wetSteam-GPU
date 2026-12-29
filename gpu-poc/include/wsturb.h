// wsturb.h -- S6 湍流模块：OF7 compressible kOmegaSST（kOmegaSSTBase 口径）GPU 移植接口
//
// 对应源码口径（已核对服务器 ~/OpenFOAM/OpenFOAM-7）：
//   src/TurbulenceModels/turbulenceModels/Base/kOmegaSST/kOmegaSSTBase.{H,C}
//   src/TurbulenceModels/turbulenceModels/RAS/kOmegaSST/kOmegaSST.{H,C}
//   src/TurbulenceModels/turbulenceModels/linearViscousStress/linearViscousStress.C
//   src/TurbulenceModels/compressible/EddyDiffusivity/EddyDiffusivity.{H,C}
//   壁面函数: omegaWallFunction / kqRWallFunction(=zeroGradient) / nutkWallFunction /
//             compressible alphatWallFunction
//
// 算例冻结核对（ref/case constant/turbulenceProperties）：RAS kOmegaSST, Prt 0.85；
// fvSchemes: grad default Gauss linear; div(phi,k/omega) Gauss linearUpwind limitedGauss;
//            laplacian Gauss linear corrected; wallDist method meshWave;
// fvSolution: k/omega smoothSolver symGaussSeidel tol 1e-9 relTol 0.05 nSweeps 2;
//             kFinal/omegaFinal tol 1e-8 relTol 0.05 nSweeps 2;
// relaxationFactors.equations 无 k/omega 条目 -> relax 为 no-op（系数 1）。
//
// 约定：所有场为 device-resident，double；LduMatrix 为未除体积原始系数（OF 口径）。
#ifndef WSTURB_H
#define WSTURB_H

#include "wsfv.h"

namespace ws {

// ---------------------------------------------------------------------------
// 模型系数（OF7 kOmegaSSTBase 默认值；算例无 kOmegaSSTCoeffs 子字典覆盖）
// ---------------------------------------------------------------------------
struct TurbCoeffs
{
    // k-omega 内层（1）/ k-epsilon 外层（2）混合系数
    double alphaK1     = 0.85;
    double alphaK2     = 1.0;
    double alphaOmega1 = 0.5;
    double alphaOmega2 = 0.856;
    double gamma1      = 5.0 / 9.0;
    double gamma2      = 0.44;
    double beta1       = 0.075;
    double beta2       = 0.0828;
    double betaStar    = 0.09;
    double Clim        = 0.875;   // kOmegaWilcox06 omegaBar limiter

    // 涡粘系数
    double a1 = 0.31;
    double b1 = 1.0;
    double c1 = 10.0;

    // F3 粗糙壁面修正（OF7 默认 false）
    bool   F3 = false;

    // 湍流普朗特数（EddyDiffusivity::correctNut: alphat = rho*nut/Prt）
    double Prt = 0.85;

    // 场下限（RASModel kMin_/omegaMin_ 默认 small）
    double kMin     = 1e-10;
    double omegaMin = 1e-10;

    // ---- 壁面函数常量（nutWallFunction 基类默认）----
    double wfCmu   = 0.09;
    double wfKappa = 0.41;
    double wfE     = 9.8;
    // omegaWallFunction 自身 beta1（viscous omega 系数）
    double omegaBeta1 = 0.075;
    // alphatWallFunction 壁面 Prt（compressible::alphatWallFunction 默认 0.85）
    double alphatPrt = 0.85;
};

// 模块内单例系数（默认值即上面的默认构造）
const TurbCoeffs& turbCoeffs();
void               turbSetCoeffs(const TurbCoeffs& c);

// ---------------------------------------------------------------------------
// 壁面距离（wallDist::New(mesh).y()，meshWave patchDistMethod）
//   yCell [nCells]：单元到最近壁面的距离（m）
//   yBnd  [nBnd] ：边界面距离（可传 nullptr）。壁面 patch 为 meshWave 初值 ~small；
//                   非壁面 patch 取邻接单元值（zeroGradient 近似，口径偏差见 docs）。
// 壁面 patch 由 Patch::type == "wall" 识别。
// ---------------------------------------------------------------------------
void wallDistY(const Mesh& m, double* yCell, double* yBnd, double* yWallBnd = nullptr);  // yCell/yBnd/yWallBnd: device 指针；yWallBnd 逐 wall face 的 nearWallDist ypatch

// ---------------------------------------------------------------------------
// 中间量（device kernel，供分层验证与主流程复用）
//   S2    = 2*|symm(grad U)|^2                       [nCells]
//   GbyNu = dev(2 symm(grad U)) : grad U             [nCells]
// ---------------------------------------------------------------------------
void turbS2GbyNu(const Mesh& m, const VectorField& U, double* S2, double* GbyNu);

// 逐单元派生量：nu = mu/rho；nuEff = nu + nut（kinematic）。输出可为 nullptr。
void turbNuEff(const Mesh& m, const ScalarField& rho, const ScalarField& mu,
               const ScalarField& nut, double* nu, double* nuEff);

// F1 / F23 混合函数（kOmegaSSTBase::F1/F23）。
// 输入: yCell, k, omega, S2, mu(laminar dynamic), rho, CDkOmega [nCells]
// 输出: F1, F23 [nCells]（可为 nullptr）。
void turbBlendFunctions(const Mesh& m, const double* yCell, const ScalarField& k,
                        const ScalarField& omega, const double* S2,
                        const ScalarField& mu, const ScalarField& rho,
                        const double* CDkOmega, double* F1, double* F23);

// 应变率生成项：G = nut * GbyNu（[nCells]）。
void turbProductionG(const Mesh& m, const ScalarField& nut, const double* GbyNu,
                     double* G);

// ---------------------------------------------------------------------------
// 动量方程湍流应力：turbulence->divDevRhoReff(U)
//   = - fvc::div((rho*nuEff) * dev2(T(grad U))) - fvm::laplacian(rho*nuEff, U)
// 其中 nuEff = mu/rho + nut；alpha = oneField（=1）。装配进已清零的 UEqn。
// ---------------------------------------------------------------------------
void addDivDevRhoReff(const Mesh& m, const ScalarField& rho, const ScalarField& mu,
                      const ScalarField& nut, const VectorField& U,
                      LduVectorMatrix& UEqn);

// ---------------------------------------------------------------------------
// 热扩散：alphaEff = alpha(laminar) + alphat（单元与边界面）。
// ---------------------------------------------------------------------------
void turbAlphaEff(const Mesh& m, const ScalarField& alpha, const ScalarField& alphat,
                  ScalarField& alphaEff);

// 湍流热扩散率 alphat = rho*nut/Prt；壁面调用 alphatWallFunction 口径
// （rhow*nutw/alphatPrt）。nut 边界面先按 nutkWallFunction 口径更新。
void turbAlphat(const Mesh& m, const ScalarField& rho, const ScalarField& nut,
                ScalarField& alphat);

// correctNut：nut = a1*k / max(a1*omega, b1*F23*sqrt(S2))；
// 随后按 nutkWallFunction 更新壁面 nut 边界面。
void turbCorrectNut(const Mesh& m, const ScalarField& k, const ScalarField& omega,
                    const double* S2, const double* F23, const ScalarField& rho,
                    const ScalarField& mu, ScalarField& nut);
void turbWilcoxNut(const Mesh& m, const ScalarField& k, const ScalarField& omega,
                   const VectorField& U, double Clim, double betaStar, ScalarField& nut);

// ---------------------------------------------------------------------------
// 一次性 turbulence->correct() 等价流程（kOmegaSSTBase::correct 全链路）
// ---------------------------------------------------------------------------
struct TurbInputs
{
    const ScalarField*   rho   = nullptr;  // 密度
    const ScalarField*   rhoOld= nullptr;  // 上一时间步密度（fvm::ddt(rho,psi) 的 old 项）
    const ScalarField*   mu    = nullptr;  // 层流动力粘度 [Pa s]
    const ScalarField*   alpha = nullptr;  // 层流热扩散率（kg/m/s，alphahe 口径）
    const VectorField*   U     = nullptr;
    const SurfaceField*  phi   = nullptr;  // alphaRhoPhi（oneField alpha 时即 phi）
    double               dt    = 1e-7;     // 时间步长（Euler ddt）
    const double*        yCell  = nullptr;  // wallDistY 输出（nCells）
    SolveCtrl            ctrlOmega;         // omega 方程求解控制
    SolveCtrl            ctrlK;            // k 方程求解控制
};

struct TurbIO
{
    ScalarField* k      = nullptr;
    ScalarField* omega  = nullptr;
    ScalarField* nut    = nullptr;
    ScalarField* alphat = nullptr;
};

// 不透明上下文（持有内部工作场与算子缓存）。
struct TurbContext;

TurbContext* turbCreateContext(const Mesh& m);
void         turbFreeContext(TurbContext* ctx);

// 全流程：gradU -> S2/GbyNu -> 壁面 omega 更新 -> CDkOmega/F1/F23 ->
//         omega 方程（装配/relax/边界约束/求解/bound）-> k 方程 -> correctNut -> alphat。
void turbCorrect(TurbContext* ctx, const TurbInputs& in, TurbIO& io);

// 分段计时（ms/次），最近一次 turbCorrect 填充。
struct TurbTiming
{
    double gradU        = 0.0;
    double wallOmega    = 0.0;
    double blend        = 0.0;
    double omegaAssemble= 0.0;
    double omegaSolve   = 0.0;
    double kAssemble    = 0.0;
    double kSolve       = 0.0;
    double nut          = 0.0;
    double alphat       = 0.0;
};
const TurbTiming& turbTiming(const TurbContext* ctx);

}  // namespace ws

#endif  // WSTURB_H
