/*---------------------------------------------------------------------------*\
Class
    Foam::WetSteam::condensationHEM

Description
    Homogeneous-equilibrium (HEM) wetness closure with a FINITE relaxation
    time (HRM-style).

    The equilibrium wetness is still a state function of the local (p, he)
    pair,

        weq = clamp( ( Hs(p,Tsat) - he ) / L , 0, wMax )

    but it is no longer assigned instantaneously.  Instead w follows the
    linear relaxation ODE

        dw/dt = (weq - w) / wTau

    which is integrated with an implicit (backward Euler) step per call:

        w <- ( w + a*weq ) / ( 1 + a ),      a = deltaT / wTau

    Properties of this update:
      * unconditionally bounded:  w_new always lies between the old w and weq,
        so a single-cell pressure excursion can no longer release the full
        latent heat in one call;
      * consistent as deltaT -> 0, i.e. when adjustTimeStep collapses the
        step the closure freezes instead of firing at full amplitude (this
        is what made the old instantaneous form regenerate the outlet
        collapse at every retry);
      * no algebraic remapping of he:  he remains the conserved mixture
        enthalpy solved by EEqn, the latent heat enters only through
        h_gas = he + w*L inside wetSteamSystem::correct().

    Dictionary entries (thermophysicalProperties):
        wMax      hard upper bound on w (default 1)
        wTau      relaxation time in seconds (default 1e-5); <= 0 falls back
                  to the old instantaneous assignment
        wRateMax  extra hard bound on |dw| per call (default 1e6, off)
        debug     print per-step diagnostics (default true)

SourceFiles
    condensationHEM.C

\*---------------------------------------------------------------------------*/

#ifndef condensationHEM_H
#define condensationHEM_H

#include "condensationModel.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{
namespace WetSteam
{

class condensationHEM
:
    public condensationModel
{
private:
    // Private data

    //- Hard upper bound on the wetness (protects 1/(1-w))
    const scalar wMax_;

    //- Wetness relaxation time [s]; <= 0 = instantaneous (old behaviour)
    const scalar wTau_;

    //- Max |dw| per correct() call, safety net (default off)
    const scalar wRateMax_;

    //- Print per-step diagnostics
    const bool debug_;

    //- Disallow default bitwise copy construct
    condensationHEM(const condensationHEM&) = delete;

    //- Disallow default bitwise assignment
    void operator=(const condensationHEM&) = delete;


public:

    TypeName("HEM");

    // Constructors

    condensationHEM(
            const volScalarField& rho,
            const volVectorField& U,
            const surfaceScalarField& phi,
            wetSteamSystem& steam
    );

    //- Destructor
    virtual ~condensationHEM() {};


    // Member Functions

    //- Main update/correction routine
    virtual void correct();
};


// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace WetSteam
} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
