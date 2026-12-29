/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     | Website:  https://openfoam.org
    \\  /    A nd           | Copyright (C) 2019 OpenFOAM Foundation
     \\/     M anipulation  |
-------------------------------------------------------------------------------
License
    This file is part of OpenFOAM.

    OpenFOAM is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    OpenFOAM is distributed in the hope that it will be useful, but WITHOUT
    ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
    FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
    for more details.

    You should have received a copy of the GNU General Public License
    along with OpenFOAM.  If not, see <http://www.gnu.org/licenses/>.

Application
    wetSteamFoam

Description

\*---------------------------------------------------------------------------*/

#include "fvCFD.H"
#include "dynamicFvMesh.H"
#include "bound.H"
#include "pimpleControl.H"
#include "pressureControl.H"
#include "CorrectPhi.H"
#include "fvOptions.H"
#include "localEulerDdtScheme.H"
#include "fvcSmooth.H"
#include "wetSteamSystem.H"
#include "turbulentWetSteamModel.H"
#include "condensationModel.H"
#include "refdump.H"

// FURST: Compatibility with ESI version
#if (OPENFOAM >= 1912)
#define firstPimpleIter firstIter
#define simpleRho SIMPLErho
#define nCorrPiso nCorrPISO
#endif

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

int main(int argc, char *argv[])
{
    #include "postProcess.H"

    #include "setRootCase.H"
    #include "createTime.H"
    #include "createDynamicFvMesh.H"
    #include "createDyMControls.H"
    #include "initContinuityErrs.H"
    #include "createFields.H"
    #include "createFieldRefs.H"
    #include "createRhoUfIfPresent.H"

    turbulence->validate();

    if (!LTS)
    {
        #include "compressibleCourantNo.H"
        #include "setInitialDeltaT.H"
    }

    // ---- S1 refdump: 几何 + 初态 + 算子（第一个外迭代之前）----
    rd::dumpGeometry(mesh);
    {
        const volScalarField& yw = wallDist::New(mesh).y();
        rd::dumpS("y", yw);
    }
    rd::dumpS("p", p);
    rd::dumpS("T", steam.T());
    rd::dumpS("rho", rho);
    rd::dumpS("w", steam.w());
    rd::dumpV("U", U);
    rd::dumpS("k", mesh.lookupObject<volScalarField>("k"));
    rd::dumpS("omega", mesh.lookupObject<volScalarField>("omega"));
    rd::dumpS("nut", turbulence->nut());
    rd::dumpS("alphat", turbulence->alphat());
    rd::dumpFaceS("phi", phi);
    rd::dumpS("he", steam.he());
    rd::dumpS("heGas", steam.gas().he());
    rd::dumpS("psi_gas", steam.gas().psi());
    rd::dumpS("psi_wet", steam.psi());
    rd::dumpS("mu", steam.mu());
    rd::dumpS("alpha", steam.alpha());
    rd::dumpS("alphaEff", turbulence->alphaEff());
    rd::dumpS("muEff", turbulence->muEff());

    // 算子（初态）
    {
        tmp<volVectorField> tGradP(fvc::grad(p));
        rd::dumpV("grad_p", tGradP());
    }
    {
        tmp<surfaceScalarField> tIntRho(fvc::interpolate(rho));
        rd::dumpFaceS("interpolate_rho", tIntRho());
    }
    {
        tmp<surfaceVectorField> tIntU(fvc::interpolate(U));
        rd::dumpFaceV("interpolate_U", tIntU());
    }
    {
        tmp<surfaceScalarField> tIntPsi(fvc::interpolate(steam.gas().psi()));
        rd::dumpFaceS("interpolate_psigas", tIntPsi());
    }
    {
        tmp<volScalarField> tDivPhi(fvc::div(phi));
        rd::dumpS("div_phi", tDivPhi());
    }
    {
        tmp<surfaceScalarField> tSnP(fvc::snGrad(p));
        rd::dumpFaceS("snGrad_p", tSnP());
    }

    // * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //
    
    Info<< "\nStarting time loop\n" << endl;
    
    while (runTime.run())
    {
        #include "readDyMControls.H"
        
        // Store divrhoU from the previous mesh so that it can be mapped
        // and used in correctPhi to ensure the corrected phi has the
        // same divergence
        autoPtr<volScalarField> divrhoU;
        if (correctPhi)
        {
            divrhoU.reset
            (
                new volScalarField
                (
                    "divrhoU",
                    fvc::div(fvc::absolute(phi, rho, U))
                )
            );
        }
        
        if (LTS)
        {
            #include "setRDeltaT.H"
        }
        else
        {
            #include "compressibleCourantNo.H"
            #include "setDeltaT.H"
        }

        runTime++;

        Info<< "Time = " << runTime.timeName() << nl << endl;

        // --- Pressure-velocity PIMPLE corrector loop
        while (pimple.loop())
        {
            if (pimple.firstPimpleIter() || moveMeshOuterCorrectors)
            {
                // Store momentum to set rhoUf for introduced faces.
                autoPtr<volVectorField> rhoU;
                if (rhoUf.valid())
                {
                    rhoU.reset(new volVectorField("rhoU", rho*U));
                }
                
                               // Do any mesh changes
                mesh.update();

                if (mesh.changing())
                {
                    MRF.update();

                    if (correctPhi)
                    {
                        // Calculate absolute flux
                        // from the mapped surface velocity
                        phi = mesh.Sf() & rhoUf();

                        #include "correctPhi.H"

                        // Make the fluxes relative to the mesh-motion
                        fvc::makeRelative(phi, rho, U);
                    }

                    if (checkMeshCourantNo)
                    {
                        #include "meshCourantNo.H"
                    }
                }
            }
            
            rd::rdOuter++;

            if (pimple.firstPimpleIter() && !pimple.simpleRho())
            {
                #include "rhoEqn.H"
            }

            #include "UEqn.H"
            #include "EEqn.H"

            condensation->correct();
            rd::dumpS("w_after_cond", steam.w());
            steam.correct();
            rd::dumpS("T_after_steam", steam.T());
            rd::dumpS("psi_wet_after_steam", steam.psi());
            rd::dumpS("rho_after_steam", rho);
            rd::dumpS("mu_after_steam", steam.mu());
            rd::dumpS("alpha_after_steam", steam.alpha());

            // --- Pressure corrector loop
            while (pimple.correct())
            {
                rd::rdPCorr++;
                if (pimple.consistent())
                {
                    #include "pcEqn.H"
                }
                else
                {
                    #include "pEqn.H"
                }
            }

            if (pimple.turbCorr())
            {
                turbulence->correct();
                rd::dumpS("k_after_turb", mesh.lookupObject<volScalarField>("k"));
                rd::dumpS("omega_after_turb", mesh.lookupObject<volScalarField>("omega"));
                rd::dumpS("nut_after_turb", turbulence->nut());
                rd::dumpS("alphat_after_turb", turbulence->alphat());
                const volScalarField& ywPost = wallDist::New(mesh).y();
                rd::dumpS("y_after_turb", ywPost);
            }

        }
        
        runTime.write();

        if (runTime.outputTime())
        {
            steam.S()().write();
            steam.L()().write();
            steam.TSat()().write();
            steam.gas().Cp()().write();
        }
        
        Info<< nl << "ExecutionTime = " << runTime.elapsedCpuTime() << " s"
            << "  ClockTime = " << runTime.elapsedClockTime() << " s"
            << nl << endl;
    }

    Info<< "End\n" << endl;

    return 0;
}


// ************************************************************************* //
