// meshio.cpp -- S2: OpenFOAM ascii polyMesh / field loading + geometry precompute.
// Formulas follow OpenFOAM-7 sources on the server (read, not from memory):
//   primitiveMeshFaceCentresAndAreas.C  (Cf, Sf, magSf)
//   primitiveMeshCellCentresAndVols.C   (cell centre, volume)
//   surfaceInterpolation.C              (makeWeights / makeDeltaCoeffs /
//                                        makeNonOrthDeltaCoeffs /
//                                        makeNonOrthCorrectionVectors)
//   fvPatch.C / coupledFvPatch.C / cyclicFvPatch.C (boundary delta, weights)
// All physical quantities are double. Host-side parse + precompute, then H2D.

#include "wsfv.h"

#include <fstream>
#include <sstream>
#include <sys/stat.h>

namespace ws {
namespace {

// ---------------------------------------------------------------------------
// tokenizer: strip // comments, split on whitespace; keep ( ) { } ; as tokens
// ---------------------------------------------------------------------------
std::vector<std::string> readTokens(const std::string& path)
{
    std::ifstream f(path.c_str(), std::ios::binary);
    WS_CHECK(f.is_open(), "cannot open %s", path.c_str());
    std::ostringstream ss;
    ss << f.rdbuf();
    std::string s = ss.str();

    std::vector<std::string> t;
    for (size_t i = 0; i < s.size();)
    {
        char c = s[i];
        if (c == '/' && i + 1 < s.size() && s[i + 1] == '/')
        {
            while (i < s.size() && s[i] != '\n') ++i;
            continue;
        }
        if (std::isspace((unsigned char)c)) { ++i; continue; }
        if (c == '(' || c == ')' || c == '{' || c == '}' || c == ';')
        {
            t.push_back(std::string(1, c));
            ++i;
            continue;
        }
        size_t j = i;
        while (j < s.size() && !std::isspace((unsigned char)s[j]) &&
               s[j] != '(' && s[j] != ')' && s[j] != '{' && s[j] != '}' &&
               s[j] != ';')
        {
            ++j;
        }
        t.push_back(s.substr(i, j - i));
        i = j;
    }
    return t;
}

inline double tokD(const std::string& s) { return std::strtod(s.c_str(), nullptr); }
inline int    tokI(const std::string& s) { return std::atoi(s.c_str()); }

inline std::string stripQuotes(const std::string& s)
{
    if (s.size() >= 2 && s.front() == '"' && s.back() == '"')
        return s.substr(1, s.size() - 2);
    return s;
}

// tolerant scalar reader: optional `uniform` prefix; `$macro` reference -> 0
inline double readTolScalar(const std::vector<std::string>& t, size_t& i)
{
    if (i >= t.size()) return 0.0;
    if (t[i] == "uniform") ++i;
    if (i >= t.size() || t[i].empty() || t[i][0] == '$') { if (i < t.size()) ++i; return 0.0; }
    return tokD(t[i++]);
}

size_t findTok(const std::vector<std::string>& t, const std::string& key,
               size_t from = 0)
{
    for (size_t i = from; i < t.size(); ++i)
        if (t[i] == key) return i;
    return t.size();
}

// skip an unknown entry value up to ';', balancing () and {}
void skipToSemi(const std::vector<std::string>& t, size_t& i)
{
    int par = 0, bra = 0;
    while (i < t.size())
    {
        const std::string tk = t[i++];
        if (tk == "(") ++par;
        else if (tk == ")") --par;
        else if (tk == "{") ++bra;
        else if (tk == "}") --bra;
        else if (tk == ";" && par == 0 && bra == 0) return;
    }
}

// parsed scalar/vector value (v: 1 for scalar, 3 for vector)
struct Value
{
    bool uniform = false;
    std::vector<double> v;
};

// parse a field value after a key: `uniform <v>` or `nonuniform List<...> N (...)`
Value parseValue(const std::vector<std::string>& t, size_t& i, bool isVec = false)
{
    Value val;
    WS_CHECK(i < t.size(), "missing value token");
    if (t[i] == "uniform")
    {
        ++i;
        val.uniform = true;
        if (isVec)
        {
            WS_CHECK(t[i++] == "(", "expected '(' in uniform vector");
            for (int c = 0; c < 3; ++c) val.v.push_back(tokD(t[i++]));
            WS_CHECK(t[i++] == ")", "expected ')' in uniform vector");
        }
        else
        {
            val.v.push_back(tokD(t[i++]));
        }
        return val;
    }
    // bare scalar/vector: OF accepts `value <v>` / `value (x y z)` without the
    // uniform keyword (some serialized cases write it this way). A leading `$`
    // is a field reference (e.g. $internalField): leave value empty.
    if (t[i] != "nonuniform")
    {
        if (t[i][0] == '$') { ++i; return val; }
        if (isVec)
        {
            WS_CHECK(t[i++] == "(", "expected '(' in bare vector");
            for (int c = 0; c < 3; ++c) val.v.push_back(tokD(t[i++]));
            WS_CHECK(t[i++] == ")", "expected ')' in bare vector");
        }
        else
        {
            val.v.push_back(tokD(t[i++]));
        }
        return val;
    }
    ++i;                                            // nonuniform
    const std::string listTok = t[i++];             // List<scalar> / List<vector>
    const bool isVecTok = listTok.find("vector") != std::string::npos;
    const int N = tokI(t[i++]);
    WS_CHECK(t[i++] == "(", "expected '(' in nonuniform list");
    val.v.reserve(isVecTok ? 3 * N : N);
    for (int k = 0; k < N; ++k)
    {
        if (isVecTok)
        {
            WS_CHECK(t[i++] == "(", "expected '(' in vector entry");
            for (int c = 0; c < 3; ++c) val.v.push_back(tokD(t[i++]));
            WS_CHECK(t[i++] == ")", "expected ')' in vector entry");
        }
        else
        {
            val.v.push_back(tokD(t[i++]));
        }
    }
    WS_CHECK(t[i++] == ")", "expected ')' closing nonuniform list");
    return val;
}

BCKind mapKind(const std::string& s)
{
    if (s == "fixedValue")                       return BC_FIXED_VALUE;
    if (s == "zeroGradient")                      return BC_ZERO_GRADIENT;
    if (s == "symmetryPlane" || s == "symmetry")  return BC_SYMMETRY;
    if (s == "cyclic")                            return BC_CYCLIC;
    if (s == "noSlip")                            return BC_NOSLIP;
    if (s == "inletOutlet")                       return BC_INLET_OUTLET;
    if (s == "pressureInletOutletVelocity")       return BC_PRESSURE_INLET_OUTLET_VELOCITY;
    if (s == "pressureInletVelocity")              return BC_PRESSURE_INLET_VELOCITY;
    if (s == "totalPressure")                     return BC_TOTAL_PRESSURE;
    if (s == "calculated")                         return BC_CALCULATED;
    if (s == "kqRWallFunction")                    return BC_KQR_WALL_FUNCTION;
    if (s == "omegaWallFunction")                  return BC_OMEGA_WALL_FUNCTION;
    if (s == "nutkWallFunction")                  return BC_NUTK_WALL_FUNCTION;
    if (s == "compressible::alphatWallFunction")  return BC_ALPHAT_WALL_FUNCTION;
    return BC_UNKNOWN;
}

// ---------------------------------------------------------------------------
// host-side mesh
// ---------------------------------------------------------------------------
struct HPatch
{
    std::string name, type, otherPatch;
    int startFace = 0, nFaces = 0;
    std::vector<int> faceCells;
    std::vector<double> deltaCoeff, weight, corr;   // corr: 3*nFaces
};

struct HMesh
{
    int nCells = 0, nInt = 0, nFaces = 0, nPoints = 0;
    std::vector<int> owner, neighbour;
    std::vector<double> pts;                        // 3*nPoints
    std::vector<std::vector<int>> faces;
    std::vector<double> sf, magSf, cf, cellC, vol;
    std::vector<double> weight, deltaCoeff, nonOrthDeltaCoeff, corr;   // internal-face arrays
    std::vector<HPatch> patches;
};

// ---- 3D vector helpers ----
inline void vcross(const double* a, const double* b, double* o)
{
    o[0] = a[1] * b[2] - a[2] * b[1];
    o[1] = a[2] * b[0] - a[0] * b[2];
    o[2] = a[0] * b[1] - a[1] * b[0];
}
inline double vdot(const double* a, const double* b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
inline double vmag(const double* a) { return std::sqrt(vdot(a, a)); }

static const double vGreat = 1e30;   // OF7 dimensionless vGreat

// ---- polyMesh parsing ----
HMesh readMesh(const std::string& caseDir)
{
    HMesh h;
    const std::string mesh = caseDir + "/constant/polyMesh/";

    // points
    {
        std::vector<std::string> t = readTokens(mesh + "points");
        size_t i = 0;
        while (i < t.size() && t[i] != "(") ++i;
        WS_CHECK(i < t.size(), "points: list '(' not found");
        h.nPoints = tokI(t[i - 1]);
        ++i;
        h.pts.resize(3 * h.nPoints);
        for (int k = 0; k < h.nPoints; ++k)
        {
            WS_CHECK(t[i++] == "(", "expected '(' in point entry");
            for (int c = 0; c < 3; ++c) h.pts[3 * k + c] = tokD(t[i++]);
            WS_CHECK(t[i++] == ")", "expected ')' in point entry");
        }
    }

    // faces
    {
        std::vector<std::string> t = readTokens(mesh + "faces");
        size_t i = 0;
        while (i < t.size() && t[i] != "(") ++i;
        WS_CHECK(i < t.size(), "faces: list '(' not found");
        ++i;
        // count faces by scanning: entries are N ( i0 ... iN-1 )
        while (i < t.size() && t[i] != ")")
        {
            const int np = tokI(t[i++]);
            WS_CHECK(t[i++] == "(", "expected '(' in face entry");
            std::vector<int> f(np);
            for (int k = 0; k < np; ++k) f[k] = tokI(t[i++]);
            WS_CHECK(t[i++] == ")", "expected ')' in face entry");
            h.faces.push_back(std::move(f));
        }
        h.nFaces = (int)h.faces.size();
    }

    // owner
    {
        std::vector<std::string> t = readTokens(mesh + "owner");
        size_t i = 0;
        while (i < t.size() && t[i] != "(") ++i;
        ++i;
        while (i < t.size() && t[i] != ")") h.owner.push_back(tokI(t[i++]));
        WS_CHECK((int)h.owner.size() == h.nFaces, "owner size mismatch");
    }

    // neighbour (internal faces only)
    {
        std::vector<std::string> t = readTokens(mesh + "neighbour");
        size_t i = 0;
        while (i < t.size() && t[i] != "(") ++i;
        ++i;
        while (i < t.size() && t[i] != ")") h.neighbour.push_back(tokI(t[i++]));
        h.nInt = (int)h.neighbour.size();
    }

    // boundary
    {
        std::vector<std::string> t = readTokens(mesh + "boundary");
        size_t i = findTok(t, "boundary");
        WS_CHECK(i != t.size(), "boundary: token not found");
        // OpenFOAM boundary dictionary is:  N ( name { ... } ... )
        i = findTok(t, "(", i);
        WS_CHECK(i != t.size(), "boundary: '(' not found");
        ++i;
        // ascii polyBoundaryMesh writes:  N ( name { ... } name { ... } ... )
        if (i < t.size() && t[i] != "{" && t[i] != "(" && t[i] != ")")
        {
            bool isNum = true;
            for (char ch : t[i]) if (!std::isdigit((unsigned char)ch)) { isNum = false; break; }
            if (isNum)
            {
                ++i;
                WS_CHECK(i < t.size() && t[i] == "(", "boundary: '(' after count not found");
                ++i;
            }
        }
        while (i < t.size() && t[i] != ")")
        {
            HPatch p;
            p.name = stripQuotes(t[i++]);
            WS_CHECK(i < t.size() && t[i] == "{", "expected '{' in patch %s (got %s)", p.name.c_str(), i < t.size() ? t[i].c_str() : "<eof>");
            ++i;
            while (i < t.size() && t[i] != "}")
            {
                if (t[i] == ";") { ++i; continue; }
                const std::string key = t[i++];
                if (key == "type")            p.type = t[i++];
                else if (key == "nFaces")     p.nFaces = tokI(t[i++]);
                else if (key == "startFace")  p.startFace = tokI(t[i++]);
                else if (key == "neighbourPatch") p.otherPatch = t[i++];
                else skipToSemi(t, i);
                if (i < t.size() && t[i] == ";") ++i;
            }
            ++i;  // '}'
            h.patches.push_back(std::move(p));
        }
    }

    // derive nCells from owner max
    for (int c : h.owner) h.nCells = std::max(h.nCells, c + 1);
    return h;
}

// ---- geometry precompute, OF7 formulas ----
void computeGeometry(HMesh& h)
{
    const int nF = h.nFaces, nC = h.nCells;
    h.sf.assign(3 * nF, 0.0);
    h.magSf.assign(nF, 0.0);
    h.cf.assign(3 * nF, 0.0);
    h.cellC.assign(3 * nC, 0.0);
    h.vol.assign(nC, 0.0);

    // face centres + area vectors (primitiveMeshFaceCentresAndAreas.C)
    for (int f = 0; f < nF; ++f)
    {
        const std::vector<int>& fv = h.faces[f];
        const int np = (int)fv.size();
        double* Cf = &h.cf[3 * f];
        double* Sf = &h.sf[3 * f];

        if (np == 3)
        {
            const double* p0 = &h.pts[3 * fv[0]];
            const double* p1 = &h.pts[3 * fv[1]];
            const double* p2 = &h.pts[3 * fv[2]];
            for (int c = 0; c < 3; ++c) Cf[c] = (p0[c] + p1[c] + p2[c]) / 3.0;
            double e1[3], e2[3];
            for (int c = 0; c < 3; ++c) { e1[c] = p1[c] - p0[c]; e2[c] = p2[c] - p0[c]; }
            vcross(e1, e2, Sf);
            for (int c = 0; c < 3; ++c) Sf[c] *= 0.5;
        }
        else
        {
            double fCentre[3] = {0.0, 0.0, 0.0};
            for (int pi = 0; pi < np; ++pi)
            {
                const double* pp = &h.pts[3 * fv[pi]];
                for (int c = 0; c < 3; ++c) fCentre[c] += pp[c];
            }
            for (int c = 0; c < 3; ++c) fCentre[c] /= np;

            double sumN[3] = {0.0, 0.0, 0.0};
            double sumA = 0.0;
            double sumAc[3] = {0.0, 0.0, 0.0};
            for (int pi = 0; pi < np; ++pi)
            {
                const double* pPi = &h.pts[3 * fv[pi]];
                const double* pNx = &h.pts[3 * fv[(pi + 1) % np]];
                double edge[3], rad[3], n[3], c[3];
                for (int c2 = 0; c2 < 3; ++c2)
                {
                    edge[c2] = pNx[c2] - pPi[c2];
                    rad[c2] = fCentre[c2] - pPi[c2];
                    c[c2] = pPi[c2] + pNx[c2] + fCentre[c2];
                }
                vcross(edge, rad, n);
                const double a = vmag(n);
                for (int c2 = 0; c2 < 3; ++c2)
                {
                    sumN[c2] += n[c2];
                    sumAc[c2] += a * c[c2];
                }
                sumA += a;
            }
            if (sumA < 1e-30)   // rootVSmall: zero-area face safeguard
            {
                for (int c2 = 0; c2 < 3; ++c2) Cf[c2] = fCentre[c2];
                for (int c2 = 0; c2 < 3; ++c2) Sf[c2] = 0.0;
            }
            else
            {
                for (int c2 = 0; c2 < 3; ++c2)
                {
                    Cf[c2] = sumAc[c2] / (3.0 * sumA);
                    Sf[c2] = 0.5 * sumN[c2];
                }
            }
        }
        h.magSf[f] = vmag(Sf);
    }

    // cell centres + volumes (primitiveMeshCellCentresAndVols.C)
    std::vector<double> cEst(3 * nC, 0.0);
    std::vector<int> nFaceC(nC, 0);
    for (int f = 0; f < nF; ++f)
    {
        const int own = h.owner[f];
        for (int c = 0; c < 3; ++c) cEst[3 * own + c] += h.cf[3 * f + c];
        ++nFaceC[own];
    }
    for (int f = 0; f < h.nInt; ++f)
    {
        const int nb = h.neighbour[f];
        for (int c = 0; c < 3; ++c) cEst[3 * nb + c] += h.cf[3 * f + c];
        ++nFaceC[nb];
    }
    for (int c = 0; c < nC; ++c)
        for (int k = 0; k < 3; ++k) cEst[3 * c + k] /= nFaceC[c];

    for (int f = 0; f < nF; ++f)
    {
        const int own = h.owner[f];
        const double* Sf = &h.sf[3 * f];
        const double* Cf = &h.cf[3 * f];
        double d[3];
        for (int c = 0; c < 3; ++c) d[c] = Cf[c] - cEst[3 * own + c];
        const double pyr3 = vdot(Sf, d);
        double pc[3];
        for (int c = 0; c < 3; ++c)
            pc[c] = 0.75 * Cf[c] + 0.25 * cEst[3 * own + c];
        for (int c = 0; c < 3; ++c) h.cellC[3 * own + c] += pyr3 * pc[c];
        h.vol[own] += pyr3;
    }
    for (int f = 0; f < h.nInt; ++f)
    {
        const int nb = h.neighbour[f];
        const double* Sf = &h.sf[3 * f];
        const double* Cf = &h.cf[3 * f];
        double d[3];
        for (int c = 0; c < 3; ++c) d[c] = cEst[3 * nb + c] - Cf[c];
        const double pyr3 = vdot(Sf, d);
        double pc[3];
        for (int c = 0; c < 3; ++c)
            pc[c] = 0.75 * Cf[c] + 0.25 * cEst[3 * nb + c];
        for (int c = 0; c < 3; ++c) h.cellC[3 * nb + c] += pyr3 * pc[c];
        h.vol[nb] += pyr3;
    }
    for (int c = 0; c < nC; ++c)
    {
        if (std::fabs(h.vol[c]) > 1e-30)
            for (int k = 0; k < 3; ++k) h.cellC[3 * c + k] /= h.vol[c];
        else
            for (int k = 0; k < 3; ++k) h.cellC[3 * c + k] = cEst[3 * c + k];
        h.vol[c] /= 3.0;
    }

    // internal-face weights / deltaCoeffs / non-orth correction vectors
    h.weight.assign(h.nInt, 0.0);
    h.deltaCoeff.assign(h.nInt, 0.0);
    h.nonOrthDeltaCoeff.assign(h.nInt, 0.0);
    h.corr.assign(3 * h.nInt, 0.0);

    for (int f = 0; f < h.nInt; ++f)
    {
        const int own = h.owner[f], nb = h.neighbour[f];
        const double* Sf = &h.sf[3 * f];
        const double* Cf = &h.cf[3 * f];
        const double* Co = &h.cellC[3 * own];
        const double* Cn = &h.cellC[3 * nb];

        double dOwn[3], dNei[3], delta[3];
        for (int c = 0; c < 3; ++c)
        {
            dOwn[c] = Cf[c] - Co[c];
            dNei[c] = Cn[c] - Cf[c];
            delta[c] = Cn[c] - Co[c];
        }
        const double SfdOwn = std::fabs(vdot(Sf, dOwn));
        const double SfdNei = std::fabs(vdot(Sf, dNei));
        const double Sfd = SfdOwn + SfdNei;

        if (SfdNei / vGreat < Sfd)
        {
            h.weight[f] = SfdNei / Sfd;
        }
        else
        {
            const double doD = vmag(dOwn), dnD = vmag(dNei);
            h.weight[f] = dnD / (doD + dnD);
        }

        const double magDelta = vmag(delta);
        h.deltaCoeff[f] = 1.0 / magDelta;

        double uA[3];
        for (int c = 0; c < 3; ++c) uA[c] = Sf[c] / h.magSf[f];
        const double nrdc = 1.0 / std::max(vdot(uA, delta), 0.05 * magDelta);
        h.nonOrthDeltaCoeff[f] = nrdc;   // OF7 surfaceInterpolation::nonOrthDeltaCoeffs
        for (int c = 0; c < 3; ++c) h.corr[3 * f + c] = uA[c] - delta[c] * nrdc;
    }

    // boundary patches (fvPatch.C / coupledFvPatch.C)
    for (size_t pi = 0; pi < h.patches.size(); ++pi)
    {
        HPatch& p = h.patches[pi];
        p.faceCells.assign(p.nFaces, 0);
        p.deltaCoeff.assign(p.nFaces, 0.0);
        p.weight.assign(p.nFaces, 1.0);
        p.corr.assign(3 * p.nFaces, 0.0);

        const bool coupled = (p.type == "cyclic");
        for (int k = 0; k < p.nFaces; ++k)
        {
            const int face = p.startFace + k;
            p.faceCells[k] = h.owner[face];
            const double* Sf = &h.sf[3 * face];
            const double* Cf = &h.cf[3 * face];
            const double* Cn = &h.cellC[3 * h.owner[face]];

            double nHat[3];
            for (int c = 0; c < 3; ++c) nHat[c] = Sf[c] / h.magSf[face];

            double delta[3], dn[3];
            for (int c = 0; c < 3; ++c) dn[c] = Cf[c] - Cn[c];
            const double nd = vdot(nHat, dn);
            for (int c = 0; c < 3; ++c) delta[c] = nHat[c] * nd;

            const double d = vmag(delta);
            p.deltaCoeff[k] = 1.0 / d;

            // non-coupled patches: corr = Zero (surfaceInterpolation.C).
            // coupled (cyclic) patches use the paired-side delta; matching
            // addressed against S1 reference dump in test_mesh.
            if (coupled)
            {
                const double nrdc = 1.0 / std::max(nd, 0.05 * d);
                for (int c = 0; c < 3; ++c)
                    p.corr[3 * k + c] = nHat[c] - delta[c] * nrdc;
            }
        }
    }
}

// ---- field parsing helpers ----
// trait dispatch (scalar vs vector)
template <class T> struct IsVecField : std::false_type {};
template <> struct IsVecField<VectorField> : std::true_type {};
template <class T> constexpr bool isVectorField() { return IsVecField<T>::value; }

// parse internalField; returns host values (scalar: nCells; vector: 3*nCells)
std::vector<double> parseInternal(const std::vector<std::string>& t, bool isVec)
{
    size_t i = findTok(t, "internalField");
    WS_CHECK(i != t.size(), "internalField not found");
    ++i;
    Value val = parseValue(t, i, isVec);
    if (isVec)
    {
        WS_CHECK(val.v.size() % 3 == 0, "vector internalField size");
    }
    return val.v;
}

// parse boundaryField: fills host b (scalar: nBnd; vector: 3*nBnd) and bc.
template <class FieldT>
void parseBoundary(const std::vector<std::string>& t, const Mesh& m,
                   std::vector<double>& b, std::vector<PatchBC>& bc)
{
    const int nBnd = m.nBndFaces;
    b.assign(isVectorField<FieldT>() ? 3 * nBnd : nBnd, 0.0);
    bc.assign(m.nPatches(), PatchBC());

    size_t i = findTok(t, "boundaryField");
    if (i == t.size()) return;   // no boundaryField block (e.g. pure surface)
    i = findTok(t, "{", i);
    ++i;

    for (int pid = 0; pid < m.nPatches(); ++pid)
    {
        if (i >= t.size() || t[i] == "}") break;   // file lists fewer patches than mesh
        const std::string name = stripQuotes(t[i++]);
        WS_CHECK(t[i++] == "{", "boundary: expected '{'");
        PatchBC& bcp = bc[pid];
        bcp.typeName = name;

        while (i < t.size() && t[i] != "}")
        {
            if (t[i] == ";") { ++i; continue; }
            const std::string key = t[i++];
            if (key == "type")
            {
                bcp.typeName = t[i++];
                bcp.kind = mapKind(bcp.typeName);
            }
            else if (key == "value")
            {
                Value val = parseValue(t, i, isVectorField<FieldT>());
                if (!val.v.empty())
                {
                    if (isVectorField<FieldT>())
                    {
                        const int nf = m.patches[pid].nFaces;
                        if ((int)val.v.size() == 3)
                        {
                            for (int k = 0; k < nf; ++k)
                                for (int c = 0; c < 3; ++c)
                                    b[3 * (m.patches[pid].startFace - m.nInternalFaces + k) + c] = val.v[c];
                        }
                        else
                        {
                            WS_CHECK((int)val.v.size() == 3 * nf,
                                     "vector boundary value size mismatch on %s", name.c_str());
                            for (int k = 0; k < nf; ++k)
                                for (int c = 0; c < 3; ++c)
                                    b[3 * (m.patches[pid].startFace - m.nInternalFaces + k) + c] = val.v[3 * k + c];
                        }
                        for (int c = 0; c < 3; ++c) bcp.v[c] = val.v[c];
                    }
                    else
                    {
                        const int nf = m.patches[pid].nFaces;
                        if ((int)val.v.size() == 1)
                        {
                            for (int k = 0; k < nf; ++k)
                                b[m.patches[pid].startFace - m.nInternalFaces + k] = val.v[0];
                        }
                        else
                        {
                            WS_CHECK((int)val.v.size() == nf,
                                     "scalar boundary value size mismatch on %s", name.c_str());
                            for (int k = 0; k < nf; ++k)
                                b[m.patches[pid].startFace - m.nInternalFaces + k] = val.v[k];
                        }
                        bcp.v[0] = val.v[0];
                    }
                }
            }
            else if (key == "inletValue")
            {
                Value val = parseValue(t, i, isVectorField<FieldT>());
                for (int c = 0; c < 3 && c < (int)val.v.size(); ++c) bcp.v[c] = val.v[c];
            }
            else if (key == "p0")   bcp.p0 = readTolScalar(t, i);
            else if (key == "gamma") bcp.gamma = readTolScalar(t, i);
            else if (key == "neighbourPatch") bcp.otherPatch = stripQuotes(t[i++]);
            else skipToSemi(t, i);
            if (i < t.size() && t[i] == ";") ++i;
        }
        ++i;  // '}'
    }
}

}  // namespace

// ===========================================================================
// public interface (wsfv.h "S2" section)
// ===========================================================================

static std::vector<double> gHostPts;
static std::vector<std::vector<int>> gHostFaces;
const std::vector<double>& meshHostPts() { return gHostPts; }
const std::vector<std::vector<int>>& meshHostFaces() { return gHostFaces; }

void loadMesh(const std::string& caseDir, Mesh& m)
{
    HMesh h = readMesh(caseDir);
    computeGeometry(h);

    m.nCells = h.nCells;
    m.nInternalFaces = h.nInt;
    m.nFaces = h.nFaces;
    m.nPoints = h.nPoints;
    m.nBndFaces = h.nFaces - h.nInt;
    gHostPts = h.pts;
    gHostFaces = h.faces;

    m.owner = devAllocN<int>(h.nFaces);
    devH2D(m.owner, h.owner.data(), h.nFaces * sizeof(int));
    m.neighbour = devAllocN<int>(h.nInt);
    devH2D(m.neighbour, h.neighbour.data(), h.nInt * sizeof(int));

    m.sf = devAllocN<double>(3 * h.nFaces);
    devH2D(m.sf, h.sf.data(), 3 * h.nFaces * sizeof(double));
    m.magSf = devAllocN<double>(h.nFaces);
    devH2D(m.magSf, h.magSf.data(), h.nFaces * sizeof(double));
    m.cf = devAllocN<double>(3 * h.nFaces);
    devH2D(m.cf, h.cf.data(), 3 * h.nFaces * sizeof(double));
    m.cellC = devAllocN<double>(3 * h.nCells);
    devH2D(m.cellC, h.cellC.data(), 3 * h.nCells * sizeof(double));
    m.vol = devAllocN<double>(h.nCells);
    devH2D(m.vol, h.vol.data(), h.nCells * sizeof(double));

    m.weight = devAllocN<double>(h.nInt);
    devH2D(m.weight, h.weight.data(), h.nInt * sizeof(double));
    m.deltaCoeff = devAllocN<double>(h.nInt);
    devH2D(m.deltaCoeff, h.deltaCoeff.data(), h.nInt * sizeof(double));
    m.nonOrthDeltaCoeff = devAllocN<double>(h.nInt);
    devH2D(m.nonOrthDeltaCoeff, h.nonOrthDeltaCoeff.data(), h.nInt * sizeof(double));
    m.corr = devAllocN<double>(3 * h.nInt);
    devH2D(m.corr, h.corr.data(), 3 * h.nInt * sizeof(double));

    m.patches.resize(h.patches.size());
    for (size_t pi = 0; pi < h.patches.size(); ++pi)
    {
        HPatch& hp = h.patches[pi];
        Patch& p = m.patches[pi];
        p.name = hp.name;
        p.type = hp.type;
        p.startFace = hp.startFace;
        p.nFaces = hp.nFaces;
        p.nb = (int)pi;
        p.faceCells = devAllocN<int>(hp.nFaces);
        devH2D(p.faceCells, hp.faceCells.data(), hp.nFaces * sizeof(int));
        p.deltaCoeff = devAllocN<double>(hp.nFaces);
        devH2D(p.deltaCoeff, hp.deltaCoeff.data(), hp.nFaces * sizeof(double));
        p.weight = devAllocN<double>(hp.nFaces);
        devH2D(p.weight, hp.weight.data(), hp.nFaces * sizeof(double));
        p.corr = devAllocN<double>(3 * hp.nFaces);
        devH2D(p.corr, hp.corr.data(), 3 * hp.nFaces * sizeof(double));
    }
}

void allocScalar(const Mesh& m, ScalarField& f)
{
    f.nCells = m.nCells;
    f.nBnd = m.nBndFaces;
    f.c = devAllocN<double>(m.nCells);
    f.b = devAllocN<double>(m.nBndFaces);
    f.bn = nullptr;
    f.bc.assign(m.nPatches(), PatchBC());
}

void allocVector(const Mesh& m, VectorField& f)
{
    f.nCells = m.nCells;
    f.nBnd = m.nBndFaces;
    f.c = devAllocN<double>(3 * m.nCells);
    f.b = devAllocN<double>(3 * m.nBndFaces);
    f.bn = nullptr;
    f.bc.assign(m.nPatches(), PatchBC());
}

void allocSurface(const Mesh& m, SurfaceField& f)
{
    f.nInt = m.nInternalFaces;
    f.nFaces = m.nFaces;
    f.f = devAllocN<double>(m.nFaces);
}

void loadScalarField(const std::string& caseDir, const std::string& timeDir,
                     const std::string& name, const Mesh& m, ScalarField& f)
{
    allocScalar(m, f);
    const std::string path = caseDir + "/" + timeDir + "/" + name;
    std::vector<std::string> t = readTokens(path);

    std::vector<double> iv = parseInternal(t, false);
    WS_CHECK((int)iv.size() == 1 || (int)iv.size() == m.nCells,
             "scalar internalField size mismatch: %d vs %d", (int)iv.size(), m.nCells);
    std::vector<double> host(m.nCells, 0.0);
    if ((int)iv.size() == 1) { for (int k = 0; k < m.nCells; ++k) host[k] = iv[0]; }
    else { for (int k = 0; k < m.nCells; ++k) host[k] = iv[k]; }
    devH2D(f.c, host.data(), m.nCells * sizeof(double));

    std::vector<double> b;
    parseBoundary<ScalarField>(t, m, b, f.bc);
    devH2D(f.b, b.data(), m.nBndFaces * sizeof(double));
}

void loadVectorField(const std::string& caseDir, const std::string& timeDir,
                     const std::string& name, const Mesh& m, VectorField& f)
{
    allocVector(m, f);
    const std::string path = caseDir + "/" + timeDir + "/" + name;
    std::vector<std::string> t = readTokens(path);

    std::vector<double> iv = parseInternal(t, true);
    WS_CHECK((int)iv.size() == 3 || (int)iv.size() == 3 * m.nCells,
             "vector internalField size mismatch: %d vs %d", (int)iv.size(), 3 * m.nCells);
    std::vector<double> host(3 * m.nCells, 0.0);
    if ((int)iv.size() == 3) { for (int k = 0; k < m.nCells; ++k) for (int c = 0; c < 3; ++c) host[3*k+c] = iv[c]; }
    else { for (int k = 0; k < 3 * m.nCells; ++k) host[k] = iv[k]; }
    devH2D(f.c, host.data(), 3 * m.nCells * sizeof(double));

    std::vector<double> b;
    parseBoundary<VectorField>(t, m, b, f.bc);
    devH2D(f.b, b.data(), 3 * m.nBndFaces * sizeof(double));
}

void loadSurfaceField(const std::string& caseDir, const std::string& timeDir,
                      const std::string& name, const Mesh& m, SurfaceField& f)
{
    allocSurface(m, f);
    const std::string path = caseDir + "/" + timeDir + "/" + name;
    std::vector<std::string> t = readTokens(path);

    std::vector<double> iv = parseInternal(t, false);
    WS_CHECK((int)iv.size() == 1 || (int)iv.size() == m.nInternalFaces,
             "phi internalField size mismatch: %d vs %d", (int)iv.size(), m.nInternalFaces);

    std::vector<double> host(m.nFaces, 0.0);
    if ((int)iv.size() == 1) { for (int k = 0; k < m.nInternalFaces; ++k) host[k] = iv[0]; }
    else { for (int k = 0; k < m.nInternalFaces; ++k) host[k] = iv[k]; }

    // boundary patches: reuse scalar parser into a dummy bc, read back b
    std::vector<double> b;
    std::vector<PatchBC> dummyBc;
    parseBoundary<ScalarField>(t, m, b, dummyBc);
    for (int bi = 0; bi < m.nBndFaces; ++bi) host[m.nInternalFaces + bi] = b[bi];

    devH2D(f.f, host.data(), m.nFaces * sizeof(double));
}

std::vector<double> getScalarCell(const ScalarField& f)
{
    std::vector<double> r(f.nCells);
    if (f.nCells) devD2H(r.data(), f.c, f.nCells * sizeof(double));
    return r;
}

std::vector<double> getScalarBnd(const ScalarField& f)
{
    std::vector<double> r(f.nBnd);
    if (f.nBnd) devD2H(r.data(), f.b, f.nBnd * sizeof(double));
    return r;
}

std::vector<double> getVectorCell(const VectorField& f)
{
    std::vector<double> r(3 * f.nCells);
    if (f.nCells) devD2H(r.data(), f.c, 3 * f.nCells * sizeof(double));
    return r;
}

std::vector<double> getVectorBnd(const VectorField& f)
{
    std::vector<double> r(3 * f.nBnd);
    if (f.nBnd) devD2H(r.data(), f.b, 3 * f.nBnd * sizeof(double));
    return r;
}

std::vector<double> getSurface(const SurfaceField& f)
{
    std::vector<double> r(f.nFaces);
    if (f.nFaces) devD2H(r.data(), f.f, f.nFaces * sizeof(double));
    return r;
}

void dumpRaw(const std::string& path, const double* dev, size_t n)
{
    std::vector<double> h(n);
    if (n) devD2H(h.data(), dev, n * sizeof(double));
    std::ofstream f(path.c_str(), std::ios::binary | std::ios::trunc);
    WS_CHECK(f.is_open(), "dumpRaw: cannot open %s", path.c_str());
    if (n) f.write(reinterpret_cast<const char*>(h.data()), n * sizeof(double));
}

std::vector<double> loadRaw(const std::string& path)
{
    std::ifstream f(path.c_str(), std::ios::binary | std::ios::ate);
    WS_CHECK(f.is_open(), "loadRaw: cannot open %s", path.c_str());
    std::streamsize n = f.tellg() / sizeof(double);
    f.seekg(0);
    std::vector<double> r((size_t)n);
    if (n) f.read(reinterpret_cast<char*>(r.data()), n * sizeof(double));
    return r;
}

}  // namespace ws
