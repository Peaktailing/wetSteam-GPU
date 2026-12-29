/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     | Website:  https://openfoam.org
    \\  /    A nd           | Copyright (C) 2011-2018 OpenFOAM Foundation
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

Global
    rhoEqn

Description
    Solve the continuity for density.

\*---------------------------------------------------------------------------*/

{
    fvScalarMatrix rhoEqn
    (
        fvm::ddt(rho)
      + fvc::div(phi)
      ==
        fvOptions(rho)
    );

    fvOptions.constrain(rhoEqn);
    rd::dumpScalarMatrix("rhoEqn", rhoEqn);

    rhoEqn.solve();

    fvOptions.correct(rho);

    // [1216 guard] positive density floor to keep IF97 evaluation in range
    const scalar rhoMin = 1.e-3;
    const scalar rhoMax = 1.e4;
    scalarField& rhoI = rho.primitiveFieldRef();
    forAll(rhoI, i)
    {
        if (!(rhoI[i] >= rhoMin)) rhoI[i] = rhoMin;
        if (!(rhoI[i] <= rhoMax)) rhoI[i] = rhoMax;
    }

    rd::dumpS("rho_after_rhoEqn", rho);
}

// ************************************************************************* //
