if (!pimple.simpleRho())
{
    rho = steam.rho();
}

// Thermodynamic density needs to be updated by psi*d(p) after the
// pressure solution
const volScalarField psip0(psi*p);

volScalarField rAU(1.0/UEqn.A());
surfaceScalarField rhorAUf("rhorAUf", fvc::interpolate(rho*rAU));

tmp<volScalarField> tAdiag(UEqn.A());
const volScalarField& Adiag = tAdiag();
if (0) Info<< "DBG A " << gMin(Adiag) << " " << gMax(Adiag)
    << " rAU " << gMin(rAU) << " " << gMax(rAU)
    << " rho " << gMin(rho) << " " << gMax(rho)
    << " rhorAUf " << gMin(rhorAUf) << " " << gMax(rhorAUf)
    << " p " << gMin(p) << " " << gMax(p)
    << " T " << gMin(thermo.T()) << " " << gMax(thermo.T())
    << " he " << gMin(thermo.he()) << " " << gMax(thermo.he())
    << " |phi|sum " << gSumMag(phi) << nl;
volVectorField HbyA(constrainHbyA(rAU*UEqn.H(), U, p));

#if WM_PROJECT_VERSION==6
if (pimple.nCorrPISO() <= 1)
{
    tUEqn.clear();
}
#else
if (pimple.nCorrPiso() <= 1)
{
    tUEqn.clear();
}
#endif

surfaceScalarField phiHbyA
(
    "phiHbyA",
    fvc::interpolate(rho)*fvc::flux(HbyA)
  // disabled: ddtCorr with stale rhoUf
);

fvc::makeRelative(phiHbyA, rho, U);
MRF.makeRelative(fvc::interpolate(rho), phiHbyA);

const std::string pTag = "pEqn_c" + std::to_string(rd::rdPCorr);
rd::dumpS(pTag + "_rAU", rAU);
rd::dumpS(pTag + "_UEqn_A", Adiag);
rd::dumpV(pTag + "_HbyA", HbyA);
rd::dumpFaceS(pTag + "_rhorAUf", rhorAUf);
rd::dumpFaceS(pTag + "_phiHbyA", phiHbyA);

// Update the pressure BCs to ensure flux consistency
constrainPressure(p, rho, U, phiHbyA, rhorAUf, MRF);

if (pimple.transonic())
{
    surfaceScalarField phid
    (
        "phid",
        (fvc::interpolate(psi)/fvc::interpolate(rho))*phiHbyA
    );

    phiHbyA -= fvc::interpolate(psi*p)*phiHbyA/fvc::interpolate(rho);

    fvScalarMatrix pDDtEqn
    (
        fvc::ddt(rho) + psi*correction(fvm::ddt(p))
      + fvc::div(phiHbyA) + fvm::div(phid, p)
     ==
        fvOptions(psi, p, rho.name())
    );

    rd::rdNOrth = 0;
    while (pimple.correctNonOrthogonal())
    {
        const std::string nTag = pTag + "_n" + std::to_string(rd::rdNOrth);
        fvScalarMatrix pEqn(pDDtEqn - fvm::laplacian(rhorAUf, p));
        if (0) Info<< "DBG pdiag " << gMin(pEqn.D()) << " " << gMax(pEqn.D()) << " src " << gSum(pEqn.source()) << nl;

        // Relax the pressure equation to ensure diagonal-dominance
        pEqn.relax();
        rd::dumpScalarMatrix(nTag, pEqn);

        pEqn.solve();
        rd::dumpS(nTag + "_p", p);
        rd::dumpFaceS(nTag + "_phid", phid);

        if (pimple.finalNonOrthogonalIter())
        {
            phi = phiHbyA + pEqn.flux();
            rd::dumpFaceS(nTag + "_phi", phi);
            rd::dumpV(nTag + "_U", U);
            rd::dumpS(nTag + "_rho", rho);
        }
        rd::rdNOrth++;
    }
}
else
{
    fvScalarMatrix pDDtEqn
    (
        fvc::ddt(rho) + psi*correction(fvm::ddt(p))
      + fvc::div(phiHbyA)
     ==
        fvOptions(psi, p, rho.name())
    );

    while (pimple.correctNonOrthogonal())
    {
        fvScalarMatrix pEqn(pDDtEqn - fvm::laplacian(rhorAUf, p));
        if (0) Info<< "DBG pdiag " << gMin(pEqn.D()) << " " << gMax(pEqn.D()) << " src " << gSum(pEqn.source()) << nl;

        pEqn.solve();

        if (pimple.finalNonOrthogonalIter())
        {
            phi = phiHbyA + pEqn.flux();
        }
    }
}

// Explicitly relax pressure for momentum corrector
p.relax();

U = HbyA - rAU*fvc::grad(p);
U.correctBoundaryConditions();
fvOptions.correct(U);
K = 0.5*magSqr(U);

if (pressureControl.limit(p)) 
{     
    p.correctBoundaryConditions(); 
}

// Thermodynamic density update
thermo.correctRho(psi*p - psip0);

if (!pimple.simpleRho())
{
    #include "rhoEqn.H"
}
rd::dumpS("rho_after_corrRho", rho);

#include "compressibleContinuityErrs.H"

if (pimple.simpleRho())
{
    rho = steam.rho();
}

// Correct rhoUf if the mesh is moving
fvc::correctRhoUf(rhoUf, rho, U, phi);

if (thermo.dpdt())
{
    dpdt = fvc::ddt(p);

    if (mesh.moving())
    {
        dpdt -= fvc::div(fvc::meshPhi(rho, U), p);
    }
}
