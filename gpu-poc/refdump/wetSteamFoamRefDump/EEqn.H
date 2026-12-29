{
    volScalarField& he = steam.he();

    surfaceScalarField mshPhi(
        IOobject("meshPhi", mesh.time().timeName(), mesh),
        mesh, dimensionedScalar("0", dimVolume/dimTime, 0.0));

    MRF.makeAbsolute(mshPhi);

    fvScalarMatrix EEqn
    (
        fvm::ddt(rho, he) + fvm::div(phi, he)
        + fvc::ddt(rho, K) + fvc::div(phi, K)
        + (
            he.name() == "e"
            ? fvc::div
            (
                fvc::absolute(phi/fvc::interpolate(rho), U),
                p,
                "div(phiv,p)"
            )
            : -dpdt
        )
      + fvc::div(mshPhi,p)
      - fvm::laplacian(turbulence->alphaEff(), he)
     ==
      - fvc::div(turbulence->devRhoReff() & U)
      + fvOptions(rho, he)
    );

    {
        tmp<volScalarField> tAe(turbulence->alphaEff());
        if (0) Info<< "DBG1 alphaEff " << gMin(tAe()) << " " << gMax(tAe())
            << " he0 " << gMin(he) << " " << gMax(he) << nl;
    }
    EEqn.relax();

    fvOptions.constrain(EEqn);
    rd::dumpScalarMatrix("EEqn", EEqn);

    EEqn.solve();

    fvOptions.correct(he);
    rd::dumpS("he_after_EEqn", he);
    {
        tmp<surfaceScalarField> tAeF(fvc::interpolate(turbulence->alphaEff()));
        rd::dumpFaceS("alphaEff_f", tAeF());
    }

    if (0) Info<< "DBG2 he1 " << gMin(he) << " " << gMax(he) << " T " << gMin(thermo.T()) << " " << gMax(thermo.T()) << nl;
    steam.correct();
}

