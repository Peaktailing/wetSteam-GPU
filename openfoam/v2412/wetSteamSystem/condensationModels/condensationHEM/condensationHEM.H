/*---------------------------------------------------------------------------*\
Class
    Foam::WetSteam::condensationHEM

Description
    Homogeneous-equilibrium (HEM) wetness closure.  The wetness is evaluated
    as a state function of the local (p, he) pair instead of being integrated
    in time, so there is no nucleating source term and no stiffness.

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

    //- Relaxation of the equilibrium wetness (1 = full equilibrium)
    const scalar wRelax_;

    //- Hard upper bound on the wetness (protects 1/(1-w))
    const scalar wMax_;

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
