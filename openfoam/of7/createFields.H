#include "createRDeltaT.H"

Info<< "Reading thermophysical properties\n" << endl;

WetSteam::wetSteamSystem steam(mesh);

fluidThermo& thermo = steam.gas();
thermo.validate(args.executable(), "h");


volScalarField& p = steam.p();


volScalarField rho
(
    IOobject
    (
        "rho",
        runTime.timeName(),
        mesh,
        IOobject::READ_IF_PRESENT,
        IOobject::AUTO_WRITE
    ),
    steam.rho()
);


Info<< "Reading field U\n" << endl;
volVectorField U
(
    IOobject
    (
        "U",
        runTime.timeName(),
        mesh,
        IOobject::MUST_READ,
        IOobject::AUTO_WRITE
    ),
    mesh
);


#include "compressibleCreatePhi.H"


if (0) Info<< "DBG0 p " << gMin(p) << " " << gMax(p)
    << " T " << gMin(thermo.T()) << " " << gMax(thermo.T())
    << " he " << gMin(thermo.he()) << " " << gMax(thermo.he())
    << " psi " << gMin(thermo.psi()) << " " << gMax(thermo.psi())
    << " rho " << gMin(rho) << " " << gMax(rho) << nl;
pressureControl pressureControl(p, rho, pimple.dict(), false);

mesh.setFluxRequired(p.name());


Info<< "Creating turbulence model\n" << endl;
autoPtr<WetSteam::turbulenceModel> turbulence
(
    WetSteam::turbulenceModel::New
    (
        rho,
        U,
        phi,
        steam
    )
);


Info<< "Creating condensation model\n" << endl;
autoPtr<WetSteam::condensationModel> condensation
(
    WetSteam::condensationModel::New(rho, U, phi, steam)
);


Info<< "Creating field dpdt\n" << endl;
volScalarField dpdt
(
    IOobject
    (
        "dpdt",
        runTime.timeName(),
        mesh
    ),
    mesh,
    dimensionedScalar("dpdt", p.dimensions()/dimTime, 0)
);

Info<< "Creating field kinetic energy K\n" << endl;
volScalarField K("K", 0.5*magSqr(U));

#include "createMRF.H"
#include "createFvOptions.H"


// temporary reference outputs for GPU validation
Info<< "Creating reference output fields muRef/alphaRef" << endl;
volScalarField muRef
(
    IOobject("muRef", runTime.timeName(), mesh, IOobject::NO_READ, IOobject::AUTO_WRITE),
    steam.mu()
);
volScalarField alphaRef
(
    IOobject("alphaRef", runTime.timeName(), mesh, IOobject::NO_READ, IOobject::AUTO_WRITE),
    steam.alpha()
);
Info<< "Creating gas-phase reference muGasRef/alphaGasRef" << endl;
volScalarField muGasRef
(
    IOobject("muGasRef", runTime.timeName(), mesh, IOobject::NO_READ, IOobject::AUTO_WRITE),
    steam.gas().mu()
);
volScalarField alphaGasRef
(
    IOobject("alphaGasRef", runTime.timeName(), mesh, IOobject::NO_READ, IOobject::AUTO_WRITE),
    steam.gas().alpha()
);
