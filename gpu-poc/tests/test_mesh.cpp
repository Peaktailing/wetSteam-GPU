// test_mesh.cpp -- S2 self-test: load frozen-case mesh + golden fields, sanity
// checks against checkMesh.log, and (if present) element-wise compare against
// S1 reference geometry dumps in ref/dump_step1/.
//
// Build:  cd ~/ws/wsGpu && bash build.sh test_mesh
// Run:    ./bin/test_mesh [caseDir] [timeDir]

#include "wsfv.h"

#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>

namespace fs = std::filesystem;

namespace {

struct MinMax { double mn = +std::numeric_limits<double>::max();
                double mx = -std::numeric_limits<double>::max(); };

MinMax stats(const std::vector<double>& v)
{
    MinMax r;
    for (double x : v)
    {
        if (std::isnan(x)) continue;
        r.mn = std::min(r.mn, x);
        r.mx = std::max(r.mx, x);
    }
    return r;
}

bool hasNaN(const std::vector<double>& v)
{
    for (double x : v) if (std::isnan(x)) return true;
    return false;
}

// compare a host array against a S1 raw dump; report max abs / rel diff.
void cmpRawHost(const std::string& refDir, const std::string& file,
                const std::vector<double>& ours, const std::string& label)
{
    const fs::path p = fs::path(refDir) / file;
    if (!fs::exists(p))
    {
        std::printf("  [skip] %-18s (%s not found)\n", label.c_str(), file.c_str());
        return;
    }
    std::vector<double> ref = ws::loadRaw(p.string());
    if ((int)ref.size() != (int)ours.size())
    {
        std::printf("  [MISMATCH SIZE] %-18s ref=%d ours=%d\n", label.c_str(),
                     (int)ref.size(), (int)ours.size());
        return;
    }
    double maxAbs = 0.0, maxRel = 0.0;
    for (int i = 0; i < (int)ours.size(); ++i)
    {
        const double d = std::fabs(ours[i] - ref[i]);
        maxAbs = std::max(maxAbs, d);
        const double rel = d / (std::fabs(ref[i]) + 1e-30);
        maxRel = std::max(maxRel, rel);
    }
    std::printf("  [ok]   %-18s maxAbs=%.3e  maxRel=%.3e\n", label.c_str(), maxAbs, maxRel);
}

// device-array wrapper: read back to host, then compare.
void cmpRaw(const std::string& refDir, const std::string& file,
            const double* dev, int n, const std::string& label)
{
    std::vector<double> ours(n);
    if (n) ws::devD2H(ours.data(), dev, n * sizeof(double));
    cmpRawHost(refDir, file, ours, label);
}

// concatenate per-patch device arrays into one host boundary array
std::vector<double> concatPatch(const ws::Mesh& m, double* ws::Patch::* field,
                                int stride)
{
    std::vector<double> out;
    for (const auto& p : m.patches)
    {
        const int n = stride * p.nFaces;
        std::vector<double> h(n);
        if (n) ws::devD2H(h.data(), p.*field, n * sizeof(double));
        out.insert(out.end(), h.begin(), h.end());
    }
    return out;
}

}  // namespace

int main(int argc, char** argv)
{
    const std::string caseDir = argc > 1 ? argv[1] : "/home/hpcuser/ws/wsGpu/ref/case";
    const std::string timeDir = argc > 2 ? argv[2] : "0.0019616331";
    const std::string refDir = caseDir + "/../dump_step1";

    std::printf("=== S2 test_mesh: case=%s time=%s ===\n", caseDir.c_str(), timeDir.c_str());

    ws::Mesh m;
    ws::loadMesh(caseDir, m);

    std::printf("\n-- mesh stats --\n");
    std::printf("  nCells        = %d\n", m.nCells);
    std::printf("  nIntFaces     = %d\n", m.nInternalFaces);
    std::printf("  nFaces        = %d\n", m.nFaces);
    std::printf("  nPoints       = %d\n", m.nPoints);
    std::printf("  nBndFaces     = %d\n", m.nBndFaces);
    std::printf("  nPatches      = %d\n", m.nPatches());

    std::printf("\n-- patches --\n");
    for (int i = 0; i < m.nPatches(); ++i)
    {
        const ws::Patch& p = m.patches[i];
        std::printf("  %2d  %-16s  type=%-14s nFaces=%6d startFace=%d\n",
                    i, p.name.c_str(), p.type.c_str(), p.nFaces, p.startFace);
    }

    // ---- geometry sanity ----
    {
        std::vector<double> v(m.nCells);
        ws::devD2H(v.data(), m.vol, m.nCells * sizeof(double));
        double sumV = 0.0, vmin = +1e30, vmax = -1e30;
        for (double x : v) { sumV += x; vmin = std::min(vmin, x); vmax = std::max(vmax, x); }
        const double refV = 6.6318437e-05;
        std::printf("\n-- volume --\n");
        std::printf("  sum V        = %.7e  (checkMesh %.7e)  relErr=%.3e\n",
                    sumV, refV, std::fabs(sumV - refV) / refV);
        std::printf("  min V        = %.7e\n", vmin);
        std::printf("  max V        = %.7e\n", vmax);
    }

    // cell centre range
    {
        std::vector<double> C(3 * m.nCells);
        ws::devD2H(C.data(), m.cellC, 3 * m.nCells * sizeof(double));
        double cmin[3] = {1e30, 1e30, 1e30}, cmax[3] = {-1e30, -1e30, -1e30};
        for (int i = 0; i < m.nCells; ++i)
            for (int k = 0; k < 3; ++k)
            {
                cmin[k] = std::min(cmin[k], C[3 * i + k]);
                cmax[k] = std::max(cmax[k], C[3 * i + k]);
            }
        std::printf("\n-- cell centre range --\n");
        for (int k = 0; k < 3; ++k)
            std::printf("  C[%d]  min=%.6f  max=%.6f\n", k, cmin[k], cmax[k]);
    }

    // host copies of owner/neighbour for mesh-level sanity checks
    std::vector<int> ownH(m.nFaces), neiH(m.nInternalFaces);
    ws::devD2H(ownH.data(), m.owner, m.nFaces * sizeof(int));
    ws::devD2H(neiH.data(), m.neighbour, m.nInternalFaces * sizeof(int));

    // Sf closure: boundary faces only (checkMesh "Boundary openness"口径)
    {
        std::vector<double> Sf(3 * m.nFaces);
        ws::devD2H(Sf.data(), m.sf, 3 * m.nFaces * sizeof(double));
        double s[3] = {0.0, 0.0, 0.0};
        for (int f = m.nInternalFaces; f < m.nFaces; ++f)
            for (int k = 0; k < 3; ++k) s[k] += Sf[3 * f + k];
        std::printf("\n-- face area vector closure (boundary faces) --\n");
        std::printf("  sum Sf = (%.3e, %.3e, %.3e)  max|.|=%.3e\n",
                    s[0], s[1], s[2],
                    std::max(std::fabs(s[0]), std::max(std::fabs(s[1]), std::fabs(s[2]))));
    }

    // non-orthogonality (internal faces), compare to checkMesh log
    {
        std::vector<double> Sf(3 * m.nFaces), magSf(m.nFaces), C(3 * m.nCells);
        ws::devD2H(Sf.data(), m.sf, 3 * m.nFaces * sizeof(double));
        ws::devD2H(magSf.data(), m.magSf, m.nFaces * sizeof(double));
        ws::devD2H(C.data(), m.cellC, 3 * m.nCells * sizeof(double));
        double maxAng = 0.0, sumAng = 0.0;
        for (int f = 0; f < m.nInternalFaces; ++f)
        {
            const int own = ownH[f], nb = neiH[f];
            double d[3];
            for (int k = 0; k < 3; ++k) d[k] = C[3 * nb + k] - C[3 * own + k];
            const double magD = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            double dot = 0.0;
            for (int k = 0; k < 3; ++k) dot += Sf[3 * f + k] * d[k];
            double cosT = std::fabs(dot) / (magSf[f] * magD);
            cosT = std::min(1.0, std::max(-1.0, cosT));
            const double ang = std::acos(cosT) * 180.0 / M_PI;
            maxAng = std::max(maxAng, ang);
            sumAng += ang;
        }
        std::printf("\n-- non-orthogonality (internal faces) --\n");
        std::printf("  max = %.6f   avg = %.6f   (checkMesh 64.216991 / 4.6066132)\n",
                    maxAng, sumAng / m.nInternalFaces);
    }

    // ---- fields ----
    std::printf("\n-- fields --\n");
    struct Fld { const char* name; bool isVec; };
    const Fld scalarFlds[] = {
        {"p", false}, {"T", false}, {"rho", false}, {"w", false},
        {"k", false}, {"omega", false}, {"nut", false}, {"alphat", false}};
    const Fld vectorFlds[] = {{"U", true}};
    const Fld surfFlds[] = {{"phi", false}};

    for (const auto& f : scalarFlds)
    {
        ws::ScalarField sf;
        ws::loadScalarField(caseDir, timeDir, f.name, m, sf);
        std::vector<double> c = ws::getScalarCell(sf);
        std::vector<double> b = ws::getScalarBnd(sf);
        MinMax mm = stats(c);
        for (double x : b) { mm.mn = std::min(mm.mn, x); mm.mx = std::max(mm.mx, x); }
        std::printf("  %-8s min=%.6e  max=%.6e  NaN=%d\n", f.name, mm.mn, mm.mx,
                    hasNaN(c) || hasNaN(b));
    }
    for (const auto& f : vectorFlds)
    {
        ws::VectorField vf;
        ws::loadVectorField(caseDir, timeDir, f.name, m, vf);
        std::vector<double> c = ws::getVectorCell(vf);
        std::vector<double> b = ws::getVectorBnd(vf);
        double mn = +1e30, mx = -1e30;
        for (size_t i = 0; i < c.size() / 3; ++i)
        {
            const double u = std::sqrt(c[3*i]*c[3*i] + c[3*i+1]*c[3*i+1] + c[3*i+2]*c[3*i+2]);
            mn = std::min(mn, u); mx = std::max(mx, u);
        }
        for (size_t i = 0; i < b.size() / 3; ++i)
        {
            const double u = std::sqrt(b[3*i]*b[3*i] + b[3*i+1]*b[3*i+1] + b[3*i+2]*b[3*i+2]);
            mn = std::min(mn, u); mx = std::max(mx, u);
        }
        std::printf("  %-8s |U| min=%.6e  max=%.6e  NaN=%d\n", f.name, mn, mx,
                    hasNaN(c) || hasNaN(b));
    }
    for (const auto& f : surfFlds)
    {
        ws::SurfaceField ff;
        ws::loadSurfaceField(caseDir, timeDir, f.name, m, ff);
        std::vector<double> v = ws::getSurface(ff);
        MinMax mm = stats(v);
        std::printf("  %-8s min=%.6e  max=%.6e  NaN=%d\n", f.name, mm.mn, mm.mx, hasNaN(v));
    }

    // ---- BC metadata dump ----
    std::printf("\n-- BC kinds --\n");
    {
        ws::ScalarField sf;
        ws::loadScalarField(caseDir, timeDir, "p", m, sf);
        for (int i = 0; i < m.nPatches(); ++i)
        {
            const ws::PatchBC& bc = sf.bc[i];
            std::printf("  %-16s kind=%-2d type=%-22s v=(%.3g %.3g %.3g) p0=%.3g gamma=%.3g other=%s\n",
                        m.patches[i].name.c_str(), bc.kind, bc.typeName.c_str(),
                        bc.v[0], bc.v[1], bc.v[2], bc.p0, bc.gamma,
                        bc.otherPatch.c_str());
        }
    }

    // ---- S1 reference dump comparison ----
    std::printf("\n-- S1 geometry dump compare (%s) --\n", refDir.c_str());
    if (!fs::exists(refDir))
    {
        std::printf("  (ref dir not present; skipped. S1 dump expected later.)\n");
    }
    else
    {
        cmpRaw(refDir, "cellC.c",     m.cellC,   3 * m.nCells, "cellC.c");
        cmpRaw(refDir, "vol.c",       m.vol,     m.nCells,     "vol.c");
        cmpRaw(refDir, "cf.allf",     m.cf,      3 * m.nFaces,  "cf.allf");
        cmpRaw(refDir, "sf.allf",     m.sf,      3 * m.nFaces,  "sf.allf");
        cmpRaw(refDir, "magSf.allf",  m.magSf,   m.nFaces,     "magSf.allf");
        cmpRaw(refDir, "weight.f",     m.weight,  m.nInternalFaces, "weight.f");
        cmpRaw(refDir, "deltaCoeff.f", m.deltaCoeff, m.nInternalFaces, "deltaCoeff.f");
        cmpRaw(refDir, "corr.f",      m.corr,    3 * m.nInternalFaces, "corr.f");

        // boundary arrays: concatenate per-patch host copies
        std::vector<double> wB  = concatPatch(m, &ws::Patch::weight, 1);
        std::vector<double> dcB = concatPatch(m, &ws::Patch::deltaCoeff, 1);
        std::vector<double> crB  = concatPatch(m, &ws::Patch::corr, 3);
        cmpRawHost(refDir, "weight.b",     wB,  "weight.b");
        cmpRawHost(refDir, "deltaCoeff.b", dcB, "deltaCoeff.b");
        cmpRawHost(refDir, "corr.b",       crB, "corr.b");
    }

    std::printf("\n=== done ===\n");
    return 0;
}
