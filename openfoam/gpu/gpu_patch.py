import re, sys

P = '/home/fuyangshifan/ws/wetSteamFoamGPU/wetSteamSystem/wetSteamSystem.C'
s = open(P).read()

if 'WSGPU_USE' in s:
    print('already patched, skip')
    sys.exit(0)

inc = '#include "wetSteamSystem.H"'
assert inc in s
s = s.replace(inc, inc + '\n\n#ifdef WSGPU_USE\n#include "wsgpu.h"\n#include <cstdlib>\n#include <vector>\n#endif', 1)

helper = '''
#ifdef WSGPU_USE
static bool wsGpuOn()
{
    const char* e = getenv("WSGPU");
    return (e && atoi(e) == 1);
}

static void wsCorrectGas(fluidThermo& th)
{
    const label n = th.p().primitiveField().size();
    if (n > 0)
    {
        const scalarField& pI  = th.p().primitiveField();
        const scalarField& heI = th.he().primitiveField();
        scalarField& TI  = const_cast<scalarField&>(th.T().primitiveField());
        scalarField& psI = const_cast<scalarField&>(th.psi().primitiveField());
        scalarField& muI = const_cast<scalarField&>(th.mu().primitiveField());
        scalarField& alI = const_cast<scalarField&>(th.alpha().primitiveField());

        wsgpu_calc(int(n), pI.begin(), heI.begin(), TI.begin(),
                   psI.begin(), muI.begin(), alI.begin());
    }

    forAll(th.T().boundaryField(), patchi)
    {
        const fvPatchScalarField& pP  = th.p().boundaryField()[patchi];
        fvPatchScalarField& pT  = const_cast<fvPatchScalarField&>(th.T().boundaryField()[patchi]);
        fvPatchScalarField& phe = th.he().boundaryFieldRef()[patchi];
        fvPatchScalarField& psP = const_cast<fvPatchScalarField&>(th.psi().boundaryField()[patchi]);
        fvPatchScalarField& muP = const_cast<fvPatchScalarField&>(th.mu().boundaryField()[patchi]);
        fvPatchScalarField& alP = const_cast<fvPatchScalarField&>(th.alpha().boundaryField()[patchi]);

        const label nf = pT.size();
        if (nf <= 0) continue;

        std::vector<double> bp(nf), bt(nf), bh(nf), bps(nf), bmu(nf), bal(nf);
        for (label i=0; i<nf; i++)
        {
            bp[i] = pP[i];
            bt[i] = pT[i];
            bh[i] = phe[i];
        }

        wsgpu_patch(int(nf), bp.data(), bt.data(), bh.data(),
                    pT.fixesValue() ? 1 : 0,
                    bps.data(), bmu.data(), bal.data());

        for (label i=0; i<nf; i++)
        {
            pT[i]  = bt[i];
            phe[i] = bh[i];
            psP[i] = bps[i];
            muP[i] = bmu[i];
            alP[i] = bal[i];
        }
    }
}
#endif
'''

anchor = 'void wetSteamSystem::correct()'
assert anchor in s
s = s.replace(anchor, helper + '\n' + anchor, 1)

old = '    gas().correct();'
new = '''#ifdef WSGPU_USE
    if (wsGpuOn())
    {
        const_cast<volScalarField&>(gas().psi()).oldTime();
        wsCorrectGas(gas());
    }
    else
#endif
    {
        gas().correct();
    }'''
assert old in s
s = s.replace(old, new, 1)

open(P, 'w').write(s)
print('patched ok')
