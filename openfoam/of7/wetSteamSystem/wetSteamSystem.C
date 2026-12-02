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

\*---------------------------------------------------------------------------*/

#include "wetSteamSystem.H"

#ifdef WSGPU_USE
#include "wsgpu.h"
#include <cstdlib>
#include <cstring>
#include <vector>
#include "Pstream.H"
#include <cstdio>

static void wsTrace(const char* msg)
{
    if (!std::getenv("WSGPU_TRACE")) { return; }
    char fn[80];
    std::sprintf(fn, "/tmp/v2trace.%d", int(Foam::Pstream::myProcNo()));
    FILE* f = std::fopen(fn, "a");
    if (f) { std::fprintf(f, "%s\n", msg); std::fclose(f); }
}
#endif

namespace Foam
{
namespace WetSteam
{



// * * * * * * * * * * * * * Private Member Functions  * * * * * * * * * * * //



// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

wetSteamSystem::wetSteamSystem
(
    const fvMesh& mesh,
    const word& phaseName
)
    :
    
    mesh_(mesh),
    
    gas_(fluidThermo::New(mesh)),

    gasProps_(gasProperties::New(gas_())),
    
    liquid_(*this, gas_()),
    
    w_(
        IOobject
        (
            "w",
            mesh.time().timeName(),
            mesh,
            IOobject::MUST_READ,
            IOobject::AUTO_WRITE
        ),
        mesh
    ),
    
    he_(
        IOobject
        (
            "h",
            mesh.time().timeName(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE
        ),
        mesh,
        dimEnergy/dimMass,
        replaceFixedEnergyTypes(gas_->he().boundaryField().types())
    ),
   
    psi_(
	"psi_s",
        gas_->psi()/(1-w_)
    ),

    saturation_(saturationCurve::New(gas_()))
{
    volScalarField Q = w_*L();
    setField(he_, gas().he() - Q);
}


tmp<volScalarField> wetSteamSystem::rho() const
{
    return gas().rho()/(1.0 - w_); 
}

tmp<scalarField> wetSteamSystem::rho(label patchi) const
{
    const scalarField& wp = w().boundaryField()[patchi];
    return gas().rho(patchi)/(1.0 - wp); 
}

tmp<volScalarField> wetSteamSystem::mu() const
{
    tmp<volScalarField> mug = gas().mu();
    if (mug()[0] > 0)
    {
        return (1 - w())*mug + w()*liquid().mu();
    }
    else
    {
        return mug;
    }
}

tmp<scalarField> wetSteamSystem::mu(const label patchi) const
{
    tmp<scalarField> mug = gas().mu(patchi)().clone();
    if (mug().size() > 0 && mug()[0] > 0)
    {
        const scalarField& pp = p().boundaryField()[patchi];
        const scalarField& Tp = T().boundaryField()[patchi];
        const scalarField& wp = w().boundaryField()[patchi];
        scalarField& mup = mug.ref(); 
        forAll(mup, i)
        {
            mup[i] = (1 - wp[i])*mup[i] + wp[i]*liquid().properties().mu(pp[i],Tp[i]);
        }
        return mug;
    }
    else
    {
        return mug;
    }
}


tmp<volScalarField> wetSteamSystem::nu() const
{
    return mu()/rho();
}

tmp<scalarField> wetSteamSystem::nu(label patchi) const
{
    return mu(patchi)/rho(patchi);
}


tmp<volScalarField> wetSteamSystem::alpha() const
{
    tmp<volScalarField> alphag = gas().alpha();
    if (alphag()[0] > 0)
    {
        return (1 - w())*alphag + w()*liquid().alpha();
    }
    else
    {
        return alphag;
    }
}

tmp<scalarField> wetSteamSystem::alpha(const label patchi) const
{
    tmp<scalarField> alphag = gas().alpha(patchi).clone();
    if (alphag()[0] > 0)
    {
        const scalarField& pp = p().boundaryField()[patchi];
        const scalarField& Tp = T().boundaryField()[patchi];
        const scalarField& wp = w().boundaryField()[patchi];
        scalarField& alphap = alphag.ref();
        forAll(alphap, i)
        {
            alphap[i] = (1 - wp[i])*alphap[i] + wp[i]*liquid().properties().alphah(pp[i],Tp[i]);
        }
        return alphag;
    }
    else
    {
        return alphag;
    }
}


tmp<volScalarField> wetSteamSystem::alphahe() const
{
    return alpha();
}


tmp<scalarField> wetSteamSystem::alphahe(const label patchi) const
{
    return alpha(patchi);
}


tmp<volScalarField> wetSteamSystem::alphaEff(const volScalarField& alphat) const
{
    return alpha() + alphat;
}

tmp<scalarField> wetSteamSystem::alphaEff(const scalarField& alphat, const label patchi) const
{
    return alpha(patchi) + alphat;
}

// TODO
tmp<volScalarField> wetSteamSystem::kappa() const
{
    notImplemented(__FUNCTION__);
    return gas().kappa();
}

tmp<scalarField> wetSteamSystem::kappa(const label patchi) const
{
    notImplemented(__FUNCTION__);
    return gas().kappa(patchi);
}

tmp<volScalarField> wetSteamSystem::kappaEff(const volScalarField& alphat) const
{
    notImplemented(__FUNCTION__);
    return kappa();
}

tmp<scalarField> wetSteamSystem::kappaEff(const scalarField& alphat, const label patchi) const
{
    notImplemented(__FUNCTION__);
    return kappa(patchi);
}

// L = hg(p,T) - hl(p,Ts) = hg(p,T) - hg(p,Ts) + hg(p,Ts) - hl(p,Ts) = 
//   ~ hg(p,T) - hg(p,Ts) + 1/rhog(p,Ts)*dps/dt ~ Cp*(T - Ts) + 1/rhog*dpsdt
//
#define L_FROM_SATCURVE
tmp<volScalarField> wetSteamSystem::L() const
{
#ifdef L_FROM_SATCURVE
    volScalarField Ts = TSat();

    const std::function<scalar(scalar,scalar)> f = [&](scalar pp, scalar TT)
        {return gasProps_->rho(pp,TT);};
    volScalarField rhos = applyFunction2(f, gas().p(), Ts, "rhos", dimDensity);

    return tmp<volScalarField>
        (
	    //new volScalarField("L", saturation_->dpsdT(Ts)*Ts/rhos)
            new volScalarField("L", gas().Cp()*(T() - Ts) + saturation_->dpsdT(Ts)*Ts/rhos)
        );
#else
    const std::function<scalar(scalar)> f = [&](scalar TT)
        {return 461.52*(-2.7246e-2*sqr(TT) + 2*1.6853e-5*pow(TT,3) + 2.4576*TT + 6094.4642);};

    return applyFunction1(f, T(), "L", dimEnergy/dimMass);
#endif
}

tmp<volScalarField> wetSteamSystem::S() const
{
    volScalarField Ts = TSat();
    volScalarField Ls = L();

    const std::function<scalar(scalar,scalar)> s = [&](scalar pp, scalar TT)
        {return gasProps_->S(pp,TT);};
    volScalarField Sg =
        applyFunction2(s, gas().p(), gas().T(), "Sg", dimEnergy/dimMass/dimTemperature);

    return tmp<volScalarField>
        (
            new volScalarField("S", Sg - w_*Ls/Ts)
        );
}


#ifdef WSGPU_USE
static bool wsSaid = false;

// WSGPU: unset|0 = CPU, 1 = per-rank GPU, 2 = master-gather GPU,
//        auto   = pick GPU only when the local cell count is big enough
static int wsGpuMode(const label nLocal)
{
    const char* e = std::getenv("WSGPU");
    if (!e) { return 0; }
    if (!std::strcmp(e, "auto") || !std::strcmp(e, "AUTO"))
    {
        label minCells = 5000;
        const char* mc = std::getenv("WSGPU_MINCELLS");
        if (mc) { minCells = label(std::atol(mc)); }
        return (nLocal >= minCells) ? 1 : 0;
    }
    return std::atoi(e);
}

static void wsCorrectGas(fluidThermo& th)
{
    const label n = th.p().primitiveField().size();
    const volScalarField& psF = th.psi();
    const volScalarField& muF = th.mu()();
    const volScalarField& alF = th.alpha();

    if (n > 0)
    {
        const scalarField& pI  = th.p().primitiveField();
        const scalarField& heI = th.he().primitiveField();
        scalarField& TI  = const_cast<scalarField&>(th.T().primitiveField());
        scalarField& psI = const_cast<scalarField&>(psF.primitiveField());
        scalarField& muI = const_cast<scalarField&>(muF.primitiveField());
        scalarField& alI = const_cast<scalarField&>(alF.primitiveField());

        wsgpu_calc(int(n), pI.begin(), heI.begin(), TI.begin(),
                   psI.begin(), muI.begin(), alI.begin());
    }

    forAll(th.T().boundaryField(), patchi)
    {
        const fvPatchScalarField& pP  = th.p().boundaryField()[patchi];
        fvPatchScalarField& pT  = const_cast<fvPatchScalarField&>(th.T().boundaryField()[patchi]);
        fvPatchScalarField& phe = th.he().boundaryFieldRef()[patchi];
        fvPatchScalarField& psP = const_cast<fvPatchScalarField&>(psF.boundaryField()[patchi]);
        fvPatchScalarField& muP = const_cast<fvPatchScalarField&>(muF.boundaryField()[patchi]);
        fvPatchScalarField& alP = const_cast<fvPatchScalarField&>(alF.boundaryField()[patchi]);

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


// v2: one rank (master) drives the GPU for the whole mesh; results are
// gathered/scattered over Pstream. Removes per-rank CUDA context switches.
// raw byte-level gather/scatter helpers (no ASCII parsing, no tag surprises)
static void wsSendBytes(const label to, const char* buf, const label nbytes, const int tag)
{
    UPstream::commsTypes cmpt = UPstream::commsTypes::scheduled;
    OPstream::write(cmpt, to, buf, nbytes, tag, UPstream::worldComm);
}

static void wsRecvBytes(const label from, char* buf, const label nbytes, const int tag)
{
    UPstream::commsTypes cmpt = UPstream::commsTypes::scheduled;
    UIPstream::read(cmpt, from, buf, nbytes, tag, UPstream::worldComm);
}

static void wsGatherPack
(
    const scalarField& mine,
    List<scalarField>& all,
    const int tagCnt,
    const int tagDat
)
{
    const label nProcs = Pstream::nProcs();
    if (Pstream::master())
    {
        all[0] = mine;
        for (label i = 1; i < nProcs; i++)
        {
            label cnt = 0;
            wsRecvBytes(i, reinterpret_cast<char*>(&cnt), sizeof(label), tagCnt);
            all[i].setSize(cnt);
            if (cnt > 0)
            {
                wsRecvBytes(i, reinterpret_cast<char*>(all[i].begin()),
                            cnt*label(sizeof(scalar)), tagDat);
            }
        }
    }
    else
    {
        label cnt = mine.size();
        wsSendBytes(0, reinterpret_cast<const char*>(&cnt), sizeof(label), tagCnt);
        if (cnt > 0)
        {
            wsSendBytes(0, reinterpret_cast<const char*>(mine.begin()),
                        cnt*label(sizeof(scalar)), tagDat);
        }
    }
}

static void wsScatterPack
(
    const scalarField& mineRes,
    scalarField& got,
    const int tagCnt,
    const int tagDat
)
{
    const label nProcs = Pstream::nProcs();
    (void)mineRes;
    if (Pstream::master())
    {
        got = mineRes;
    }
    else
    {
        label cnt = 0;
        wsRecvBytes(0, reinterpret_cast<char*>(&cnt), sizeof(label), tagCnt);
        got.setSize(cnt);
        if (cnt > 0)
        {
            wsRecvBytes(0, reinterpret_cast<char*>(got.begin()),
                        cnt*label(sizeof(scalar)), tagDat);
        }
    }
}

static void wsCorrectGas2(fluidThermo& th)
{
    const label nProcs = Pstream::nProcs();
    const label n = th.p().primitiveField().size();

    const volScalarField& psFld = th.psi();
    tmp<volScalarField> muTmp = th.mu();
    tmp<volScalarField> alTmp = th.alpha();
    const volScalarField& muFld = muTmp();
    const volScalarField& alFld = alTmp();

    scalarField& TI  = const_cast<scalarField&>(th.T().primitiveField());
    scalarField& psI = const_cast<scalarField&>(psFld.primitiveField());
    scalarField& muI = const_cast<scalarField&>(muFld.primitiveField());
    scalarField& alI = const_cast<scalarField&>(alFld.primitiveField());

    // ---------- internal cells ----------
    scalarField mine;
    if (n > 0)
    {
        mine.setSize(2*n);
        const scalarField& pF = th.p().primitiveField();
        const scalarField& hF = th.he().primitiveField();
        for (label i = 0; i < n; i++) { mine[i] = pF[i]; mine[n + i] = hF[i]; }
    }

    List<scalarField> all(nProcs);
    wsGatherPack(mine, all, 7101, 7102);
    wsTrace("A_gather_internal");

    scalarField outMine;

    if (Pstream::master())
    {
        label N = 0;
        forAll(all, i) { N += all[i].size()/2; }

        scalarField pG(N), hG(N), tG(N), sG(N), mG(N), aG(N);
        label k = 0;
        forAll(all, i)
        {
            const scalarField& a = all[i];
            const label m = a.size()/2;
            for (label j = 0; j < m; j++) { pG[k + j] = a[j]; hG[k + j] = a[m + j]; }
            k += m;
        }
        if (N > 0)
        {
            wsgpu_calc(int(N), pG.begin(), hG.begin(), tG.begin(),
                       sG.begin(), mG.begin(), aG.begin());
        }

        k = 0;
        forAll(all, i)
        {
            const label m = all[i].size()/2;
            scalarField pack(4*m);
            for (label j = 0; j < m; j++)
            {
                pack[j]       = tG[k + j];
                pack[m + j]   = sG[k + j];
                pack[2*m + j] = mG[k + j];
                pack[3*m + j] = aG[k + j];
            }
            if (i == 0) { outMine = pack; }
            else
            {
                label cnt = 4*m;
                wsSendBytes(i, reinterpret_cast<const char*>(&cnt), sizeof(label), 7201);
                if (cnt > 0)
                {
                    wsSendBytes(i, reinterpret_cast<const char*>(pack.begin()),
                                cnt*label(sizeof(scalar)), 7202);
                }
            }
            k += m;
        }
    }
    else
    {
        label cnt = 0;
        wsRecvBytes(0, reinterpret_cast<char*>(&cnt), sizeof(label), 7201);
        outMine.setSize(cnt);
        if (cnt > 0)
        {
            wsRecvBytes(0, reinterpret_cast<char*>(outMine.begin()),
                        cnt*label(sizeof(scalar)), 7202);
        }
    }
    wsTrace("B_scatter_internal");

    if (n > 0)
    {
        for (label j = 0; j < n; j++)
        {
            TI[j]  = outMine[j];
            psI[j] = outMine[n + j];
            muI[j] = outMine[2*n + j];
            alI[j] = outMine[3*n + j];
        }
    }
    wsTrace("C_internal_done");

    // ---------- boundary patches ----------
    forAll(th.T().boundaryField(), patchi)
    {
        // processor patches exist only on the ranks that own the interface and
        // are refreshed by halo exchange; must be skipped to keep the patch
        // sequence identical on every rank
        const word& pType = th.T().mesh().boundary()[patchi].type();
        if (pType == "processor" || pType == "processorCyclic")
        {
            continue;
        }

        const fvPatchScalarField& pP = th.p().boundaryField()[patchi];
        fvPatchScalarField& pT = const_cast<fvPatchScalarField&>(th.T().boundaryField()[patchi]);
        fvPatchScalarField& phe = th.he().boundaryFieldRef()[patchi];
        fvPatchScalarField& psP = const_cast<fvPatchScalarField&>(psFld.boundaryField()[patchi]);
        fvPatchScalarField& muP = const_cast<fvPatchScalarField&>(muFld.boundaryField()[patchi]);
        fvPatchScalarField& alP = const_cast<fvPatchScalarField&>(alFld.boundaryField()[patchi]);

        const label nf = pT.size();

        scalarField mineP;
        if (nf > 0)
        {
            mineP.setSize(3*nf + 1);
            for (label i = 0; i < nf; i++)
            {
                mineP[i] = pP[i]; mineP[nf + i] = pT[i]; mineP[2*nf + i] = phe[i];
            }
            mineP[3*nf] = scalar(pT.fixesValue() ? 1 : 0);
        }

        const int tc = 7300 + 2*patchi;
        const int td = tc + 1;

        List<scalarField> pall(nProcs);
        wsGatherPack(mineP, pall, tc, td);

        scalarField myResP;

        if (Pstream::master())
        {
            forAll(pall, i)
            {
                const scalarField& a = pall[i];
                const label m = (a.size() - 1)/3;
                scalarField pack;
                if (m > 0)
                {
                    scalarField pF(m), tF(m), hF(m), sF(m), mF(m), aF(m);
                    for (label j = 0; j < m; j++)
                    {
                        pF[j] = a[j]; tF[j] = a[m + j]; hF[j] = a[2*m + j];
                    }
                    wsgpu_patch(int(m), pF.begin(), tF.begin(), hF.begin(),
                                int(a[3*m]), sF.begin(), mF.begin(), aF.begin());
                    pack.setSize(5*m);
                    for (label j = 0; j < m; j++)
                    {
                        pack[j]       = tF[j];
                        pack[m + j]   = hF[j];
                        pack[2*m + j] = sF[j];
                        pack[3*m + j] = mF[j];
                        pack[4*m + j] = aF[j];
                    }
                }
                else
                {
                    pack.setSize(0);
                }
                if (i == 0) { myResP = pack; }
                else
                {
                    label cnt = pack.size();
                    wsSendBytes(i, reinterpret_cast<const char*>(&cnt), sizeof(label), tc + 100);
                    if (cnt > 0)
                    {
                        wsSendBytes(i, reinterpret_cast<const char*>(pack.begin()),
                                    cnt*label(sizeof(scalar)), td + 100);
                    }
                }
            }
        }
        else
        {
            label cnt = 0;
            wsRecvBytes(0, reinterpret_cast<char*>(&cnt), sizeof(label), tc + 100);
            myResP.setSize(cnt);
            if (cnt > 0)
            {
                wsRecvBytes(0, reinterpret_cast<char*>(myResP.begin()),
                            cnt*label(sizeof(scalar)), td + 100);
            }
        }

        if (nf > 0)
        {
            for (label i = 0; i < nf; i++)
            {
                pT[i]  = myResP[i];
                phe[i] = myResP[nf + i];
                psP[i] = myResP[2*nf + i];
                muP[i] = myResP[3*nf + i];
                alP[i] = myResP[4*nf + i];
            }
        }
    }
    wsTrace("D_patch_done");
}


void wetSteamSystem::correct()
{
    volScalarField Q = w_*L();
    
    setField(gas().he(), he_ + Q);
    gas().he().correctBoundaryConditions();
#ifdef WSGPU_USE
    const label wsN = gas().p().primitiveField().size();
    const int wsMode = wsGpuMode(wsN);

    if (!wsSaid)
    {
        wsSaid = true;
        const char* e = std::getenv("WSGPU");
        Info<< "wetSteamSystem: WSGPU=" << (e ? e : "unset")
            << " -> " << (wsMode == 0 ? "CPU" : (wsMode == 2 ? "GPU(master)" : "GPU(per-rank)"))
            << "  (" << wsN << " cells/rank)" << endl;
    }

    if (wsMode > 0)
    {
        const_cast<volScalarField&>(gas().psi()).oldTime();
        if (wsMode == 2) { wsCorrectGas2(gas()); } else { wsCorrectGas(gas()); }
    }
    else
#endif
    {
        gas().correct();
    }
    setField(he_, gas().he() - Q);
    // psi = drho/dp|_h evaluated along the equilibrium wet-steam path.
    // The gas-only value psi_g/(1-w) omits the phase-change contribution
    // dw/dp, which dominates the equilibrium (HEM) compressibility.
    {
        const volScalarField& p = gas().p();
        const scalarField& wI = w_.primitiveField();
        const scalarField& heI = he_.primitiveField();
        const scalarField& psiG = gas().psi().primitiveField();
        scalarField& psiI = psi_.primitiveFieldRef();

        forAll(psiI, i)
        {
            const scalar p1 = max(p[i], 1e4);
            const scalar h = heI[i];
            const scalar dp = 1e-3*p1;
            const scalar p2 = p1 + dp;

            auto rhoEq = [&](scalar pp) -> scalar
            {
                const scalar Ts = saturation_->Ts(pp);
                const scalar rhog = gasProps_->rho(pp, Ts);
                const scalar Hs = gasProps_->Hs(pp, Ts);
                const scalar Ls = saturation_->dpsdT(Ts)*Ts/rhog;
                scalar wq = (Hs - h)/Ls;
                wq = min(max(wq, scalar(0.0)), scalar(0.95));
                return rhog/(1.0 - wq);
            };

            scalar psiNum = -1.0;
            if (wI[i] > 1e-3)
            {
                psiNum = (rhoEq(p2) - rhoEq(p1))/dp;
            }

            psiI[i] =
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

        if (mesh_.time().timeIndex() % 100 == 0)
        {
            const volScalarField psiGas
            (
                "psiGas", gas().psi()/(1.0 - w_)
            );
            if (0) Info<< "psi: " << gMin(psi_) << " .. " << gMax(psi_)
                << "  (gas-only " << gMin(psiGas) << " .. "
                << gMax(psiGas) << ")" << nl;
        }
    }
}


void wetSteamSystem::setField(volScalarField& dest, const volScalarField& src)
{
    dest = src;
    forAll(dest.boundaryField(), patchi)
    {
        scalarField& dp = dest.boundaryFieldRef()[patchi];
        const scalarField& sp = src.boundaryField()[patchi];
        forAll(dp, f)
        {
            dp[f] = sp[f];
        }
    }
}

wordList wetSteamSystem::replaceFixedEnergyTypes(const wordList& bcTypes) const
{
    wordList result;
    for (const auto& bcType : bcTypes)
    {
        result.append( (bcType=="fixedEnergy" ? "fixedValue" : bcType) );
    }
    return result;
}

// ************************************************************************* //

wetSteamSystem::liquidThermo::liquidThermo(const wetSteamSystem& steam, const dictionary& dict)
    :
    steam_(steam),
    liquidProps_(
        liquidProperties::New(dict.lookupOrDefault<word>("liquidProperties", "H2O"))
    )
{
}

const liquidProperties& wetSteamSystem::liquidThermo::properties() const
{
    return liquidProps_();
}

tmp<volScalarField> wetSteamSystem::liquidThermo::rho() const
{
    return rho(steam_.p(), steam_.T());
}

tmp<volScalarField> wetSteamSystem::liquidThermo::rho(
    const volScalarField& p, const volScalarField& T
) const
{
    const std::function<scalar(scalar,scalar)> f = [&](scalar pp, scalar TT)
        {return liquidProps_->rho(pp,TT);};
    return applyFunction2(f, p, T, "rho_l", dimDensity);
}


tmp<volScalarField> wetSteamSystem::liquidThermo::sigma() const
{
    return sigma(steam_.p(), steam_.T());
}

tmp<volScalarField> wetSteamSystem::liquidThermo::sigma(
    const volScalarField& p, const volScalarField& T
) const
{
    const std::function<scalar(scalar,scalar)> f = [&](scalar pp, scalar TT)
        {return liquidProps_->sigma(pp,TT);};
    return applyFunction2(f, p, T, "sigma", dimForce/dimLength);
}


tmp<volScalarField> wetSteamSystem::liquidThermo::mu() const
{
    const std::function<scalar(scalar,scalar)> f = [&](scalar pp, scalar TT)
        {return liquidProps_->mu(pp,TT);};
    return applyFunction2(f, steam_.p(), steam_.T(), "mu", dimPressure*dimTime);
}

tmp<volScalarField> wetSteamSystem::liquidThermo::alpha() const
{
    const std::function<scalar(scalar,scalar)> f = [&](scalar pp, scalar TT)
        {return liquidProps_->alphah(pp,TT);};
    return applyFunction2(f, steam_.p(), steam_.T(), "alpha", dimPressure*dimTime);
}


// ************************************************************************* //

tmp<volScalarField> applyFunction1
(
    const std::function<scalar(scalar)> f,
    const volScalarField& src,
    const word name,
    const dimensionSet dim
) 
{
    const fvMesh& mesh = src.mesh();
    tmp<volScalarField> tres
        (
            new volScalarField
            (
                IOobject
                (
                    name,
                    mesh.time().timeName(),
                    mesh,
                    IOobject::NO_READ,
                    IOobject::NO_WRITE,
                    false
                ),
                mesh,
                dim
            )
        );
    volScalarField& r = tres.ref();

    forAll(r, celli)
    {
        r[celli] = f(src[celli]);
    }
    
    forAll(src.boundaryField(), patchi)
    {
        scalarField& rp = r.boundaryFieldRef()[patchi];
        const scalarField& sp = src.boundaryField()[patchi];
        forAll(rp, facei)
        {
            rp[facei] = f(sp[facei]);
        }
    }
    
    
    return tres;
}


tmp<volScalarField> applyFunction2
(
    const std::function<scalar(scalar,scalar)> f,
    const volScalarField& src1,
    const volScalarField& src2,
    const word name,
    const dimensionSet dim
) 
{
    const fvMesh& mesh = src1.mesh();
    tmp<volScalarField> tres
        (
            new volScalarField
            (
                IOobject
                (
                    name,
                    mesh.time().timeName(),
                    mesh,
                    IOobject::NO_READ,
                    IOobject::NO_WRITE,
                    false
                ),
                mesh,
                dim
            )
        );
    volScalarField& r = tres.ref();

    forAll(r, celli)
    {
        r[celli] = f(src1[celli], src2[celli]);
    }
    
    forAll(src1.boundaryField(), patchi)
    {
        scalarField& rp = r.boundaryFieldRef()[patchi];
        const scalarField& s1p = src1.boundaryField()[patchi];
        const scalarField& s2p = src2.boundaryField()[patchi];
        forAll(rp, facei)
        {
            rp[facei] = f(s1p[facei], s2p[facei]);
        }
    }
    
    
    return tres;
}

// ************************************************************************* //

}
}
