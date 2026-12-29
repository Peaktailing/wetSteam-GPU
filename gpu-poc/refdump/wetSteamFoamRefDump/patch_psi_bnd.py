import io, sys, os

P = os.path.expanduser('~/ws/wetSteamFoam/wetSteamSystem/wetSteamSystem.C')
src = io.open(P, encoding='utf-8').read()

old = """            psiI[i] =
            (
                (psiNum > VSMALL) ? psiNum : psiG[i]/(1.0 - wI[i])
            );
        }

        if (mesh_.time().timeIndex() % 100 == 0)"""

new = """            psiI[i] =
            (
                (psiNum > VSMALL) ? psiNum : psiG[i]/(1.0 - wI[i])
            );
        }

        // Same FD along the equilibrium path on patch faces, otherwise the
        // boundary fluxes keep the gas-only compressibility and the global
        // mass imbalance stays at the condensation-rate level.
        forAll(psi_.boundaryField(), patchi)
        {
            const scalarField& pP  = p.boundaryField()[patchi];
            const scalarField& wP  = w_.boundaryField()[patchi];
            const scalarField& heP = he_.boundaryField()[patchi];
            const scalarField& psiGP = gas().psi().boundaryField()[patchi];
            scalarField& psiP = psi_.boundaryFieldRef()[patchi];

            forAll(psiP, f)
            {
                const scalar p1  = max(pP[f], 1e4);
                const scalar hf  = heP[f];
                const scalar dpf = 1e-3*p1;

                auto rhoEqP = [&](scalar pp) -> scalar
                {
                    const scalar Tsp   = saturation_->Ts(pp);
                    const scalar rhogp = gasProps_->rho(pp, Tsp);
                    const scalar Hsp   = gasProps_->Hs(pp, Tsp);
                    const scalar Lsp   = saturation_->dpsdT(Tsp)*Tsp/rhogp;
                    scalar wqp = (Hsp - hf)/Lsp;
                    wqp = min(max(wqp, scalar(0.0)), scalar(0.95));
                    return rhogp/(1.0 - wqp);
                };

                scalar psiNumP = -1.0;
                if (wP[f] > 1e-3)
                {
                    psiNumP = (rhoEqP(p1 + dpf) - rhoEqP(p1))/dpf;
                }

                psiP[f] = (psiNumP > VSMALL) ? psiNumP : psiGP[f]/(1.0 - wP[f]);
            }
        }

        if (mesh_.time().timeIndex() % 100 == 0)"""

if old not in src:
    print('PATTERN NOT FOUND')
    sys.exit(1)

src = src.replace(old, new, 1)

with io.open(P, 'w', encoding='utf-8', newline='\n') as fh:
    fh.write(src)

print('PATCHED OK')
