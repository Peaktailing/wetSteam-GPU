/*---------------------------------------------------------------------------*\
  condensationHEM : homogeneous-equilibrium (HEM) closure with a finite
  relaxation time (HRM-style).

  w_eq is the equilibrium wetness evaluated from the local (p, he) state:
      weq = clamp( ( Hs(p,Tsat) - he ) / L(p), 0, wMax )

  w is relaxed towards weq over wTau instead of being assigned instantly:
      dw/dt = (weq - w)/wTau
      w <- (w + a*weq)/(1 + a),   a = deltaT/wTau   (implicit, bounded)

  The update is monotone and cannot overshoot, and it vanishes as
  deltaT -> 0, so a collapsed time step can no longer inject a full
  latent-heat jump into a single cell.

  he is NOT touched here: it stays the conserved mixture enthalpy that
  EEqn solves, and the latent heat only enters through h_gas = he + w*L
  in wetSteamSystem::correct().

  Dictionary entries (thermophysicalProperties):
      wMax      hard upper bound on w          (default 1)
      wTau      relaxation time [s]            (default 1e-5, <=0 = instant)
      wRateMax  extra bound on |dw| per call   (default 1e6, i.e. off)
      debug     print per-step diagnostics     (default true)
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

    wMax_(steam.gas().lookupOrDefault<scalar>("wMax", 1.0)),
    wTau_(steam.gas().lookupOrDefault<scalar>("wTau", 1e-5)),
    wRateMax_(steam.gas().lookupOrDefault<scalar>("wRateMax", 1e6)),
    debug_(steam.gas().lookupOrDefault<bool>("debug", true))
{
    Info<< "HEM closure (finite-rate): wMax = " << wMax_
        << "  wTau = " << wTau_ << " s"
        << "  wRateMax = " << wRateMax_ << nl << endl;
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

    // implicit relaxation factor for this (PIMPLE sub-)step
    const scalar dt = mesh().time().deltaT().value();
    const scalar a = (wTau_ > SMALL ? dt/wTau_ : 1e6);

    label iMaxW = 0;
    label iMinP = 0;
    label nHigh = 0;
    scalar dwMax = 0;

    forAll(w, i)
    {
        const scalar Li = L[i];

        if (Li > SMALL)
        {
            const scalar hs = gp.Hs(p[i], Ts[i]);
            const scalar weq = min(max((hs - he[i])/Li, scalar(0)), wMax_);

            // backward Euler on dw/dt = (weq - w)/wTau : monotone, bounded
            const scalar wn = (w[i] + a*weq)/(1.0 + a);

            scalar dw = wn - w[i];
            dw = min(max(dw, -wRateMax_), wRateMax_);
            w[i] += dw;

            if (mag(dw) > dwMax) dwMax = mag(dw);
        }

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
            << "  dwMax = " << dwMax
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
