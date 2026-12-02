/*---------------------------------------------------------------------------*\
  condensationHEM : homogeneous-equilibrium (HEM) closure for the wet-steam
  system.  The wetness is not integrated in time; it is evaluated as a state
  function of the local (p, he) pair, so the closure is timestep independent
  and has no nucleating source term (hence no stiffness).

      w = clamp( ( Hs(p,Tsat) - he ) / L(p), 0, wMax )

  Hs(p,Tsat) is the saturated-vapour sensible enthalpy, he the solver's
  vapour-referenced enthalpy field (he = h_gas - w*L).

  Dictionary entries (thermophysicalProperties):
      wRelax  relaxation factor (default 1)
      wMax    hard upper bound on w (default 1, protects 1/(1-w))
      debug   print per-step diagnostics (default true)
\*---------------------------------------------------------------------------*/

#include "condensationHEM.H"
#include "addToRunTimeSelectionTable.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{
namespace WetSteam
{

defineTypeNameAndDebug(condensationHEM, 0);
addToRunTimeSelectionTable(condensationModel, condensationHEM, params);


// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

condensationHEM::condensationHEM
(
    const volScalarField& rho,
    const volVectorField& U,
    const surfaceScalarField& phi,
    wetSteamSystem& steam
)
:
    condensationModel(rho, U, phi, steam),

    wRelax_(steam.gas().lookupOrDefault<scalar>("wRelax", 1.0)),
    wMax_(steam.gas().lookupOrDefault<scalar>("wMax", 1.0)),
    debug_(steam.gas().lookupOrDefault<bool>("debug", true))
{
    Info<< "HEM closure: wRelax = " << wRelax_ << "  wMax = " << wMax_
        << nl << endl;
}


// * * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * //

void condensationHEM::correct()
{
    volScalarField& w = steam().w();
    volScalarField& he = steam().he();

    const volScalarField& p = steam().p();
    const volScalarField T = steam().T();
    const volScalarField Ts = steam().TSat();
    volScalarField L = steam().L();

    const gasProperties& gp = steam().gasProps();

    label iMaxW = 0;
    label iMinP = 0;
    label nHigh = 0;

    forAll(w, i)
    {
        const scalar hs = gp.Hs(p[i], Ts[i]);
        const scalar weq = (hs - he[i])/L[i];

        w[i] = w[i] + wRelax_*(min(max(weq, scalar(0)), wMax_) - w[i]);

        if (w[i] > w[iMaxW]) iMaxW = i;
        if (p[i] < p[iMinP]) iMinP = i;
        if (w[i] > 0.5) nHigh++;
    }

    w.correctBoundaryConditions();

    if (debug_)
    {
        const vector& cMax = mesh().C()[iMaxW];
        const vector& cMin = mesh().C()[iMinP];
        label iMaxU = 0;
        forAll(U_, i) { if (mag(U_[i]) > mag(U_[iMaxU])) iMaxU = i; }

        Info<< "HEMdbg nHigh>0.5 = " << nHigh
            << "  wMax@" << cMax.x() << " p " << p[iMaxW]
            << " T " << T[iMaxW] << " Ts " << Ts[iMaxW]
            << " he " << he[iMaxW] << " w " << w[iMaxW]
            << " | pMin@" << cMin.x() << " p " << p[iMinP]
            << " | Umax " << mag(U_[iMaxU]) << " @" << mesh().C()[iMaxU].x()
            << endl;
    }

    Info<< "HEM: w " << min(w).value() << " .. " << max(w).value()
        << "   T " << min(T).value() << " .. " << max(T).value()
        << endl;
}


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace WetSteam
} // End namespace Foam

// ************************************************************************* //
