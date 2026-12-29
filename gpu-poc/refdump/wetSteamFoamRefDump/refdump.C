// refdump.C -- 探针实现（见 refdump.H）。
#include "refdump.H"
#include <vector>

namespace rd
{
    int rdOuter = 0;
    int rdPCorr = 0;
    int rdNOrth = 0;

    const std::string& dir()
    {
        static std::string d;
        if (d.empty())
        {
            const char* e = std::getenv("REFDUMP_DIR");
            if (e && *e)
            {
                d = e;
            }
            else
            {
                const char* h = std::getenv("HOME");
                d = std::string(h ? h : ".") + "/ws/wsGpu/ref/dump_step1";
            }
        }
        return d;
    }

    void ensureDir()
    {
        const std::string cmd = std::string("mkdir -p '") + dir() + "'";
        std::system(cmd.c_str());
    }

    std::string full(const std::string& name)
    {
        return dir() + "/" + name;
    }

    void writeRaw(const std::string& path, const char* data, std::size_t nbytes)
    {
        std::ofstream os(path.c_str(), std::ios::binary | std::ios::trunc);
        os.write(data, (std::streamsize)nbytes);
        os.close();
    }

    void dumpS(const std::string& name, const volScalarField& f)
    {
        ensureDir();
        const scalarField& ci = f.primitiveField();
        writeRaw(full(name + ".c"), reinterpret_cast<const char*>(ci.begin()),
                 ci.size()*sizeof(scalar));

        const auto& bf = f.boundaryField();
        std::ofstream os(full(name + ".b"), std::ios::binary | std::ios::trunc);
        forAll(bf, pi)
        {
            const scalarField& pf = bf[pi];
            os.write(reinterpret_cast<const char*>(pf.begin()),
                     pf.size()*sizeof(scalar));
        }
        os.close();
    }

    void dumpV(const std::string& name, const volVectorField& f)
    {
        ensureDir();
        const vectorField& ci = f.primitiveField();
        std::vector<double> buf(3*ci.size());
        forAll(ci, i)
        {
            buf[3*i+0] = ci[i].x();
            buf[3*i+1] = ci[i].y();
            buf[3*i+2] = ci[i].z();
        }
        writeRaw(full(name + ".c"), reinterpret_cast<const char*>(buf.data()),
                 buf.size()*sizeof(double));

        const auto& bf = f.boundaryField();
        std::ofstream os(full(name + ".b"), std::ios::binary | std::ios::trunc);
        forAll(bf, pi)
        {
            const vectorField& pf = bf[pi];
            forAll(pf, j)
            {
                double v[3] = {pf[j].x(), pf[j].y(), pf[j].z()};
                os.write(reinterpret_cast<const char*>(v), sizeof(v));
            }
        }
        os.close();
    }

    void dumpFaceS(const std::string& name, const surfaceScalarField& f)
    {
        ensureDir();
        const scalarField& ci = f.primitiveField();
        const auto& bf = f.boundaryField();
        std::ofstream os(full(name + ".allf"), std::ios::binary | std::ios::trunc);
        os.write(reinterpret_cast<const char*>(ci.begin()),
                 ci.size()*sizeof(scalar));
        forAll(bf, pi)
        {
            const scalarField& pf = bf[pi];
            os.write(reinterpret_cast<const char*>(pf.begin()),
                     pf.size()*sizeof(scalar));
        }
        os.close();
    }

    void dumpFaceV(const std::string& name, const surfaceVectorField& f)
    {
        ensureDir();
        const vectorField& ci = f.primitiveField();
        const auto& bf = f.boundaryField();
        std::ofstream os(full(name + ".allf"), std::ios::binary | std::ios::trunc);
        forAll(ci, i)
        {
            double v[3] = {ci[i].x(), ci[i].y(), ci[i].z()};
            os.write(reinterpret_cast<const char*>(v), sizeof(v));
        }
        forAll(bf, pi)
        {
            const vectorField& pf = bf[pi];
            forAll(pf, j)
            {
                double v[3] = {pf[j].x(), pf[j].y(), pf[j].z()};
                os.write(reinterpret_cast<const char*>(v), sizeof(v));
            }
        }
        os.close();
    }

    void dumpScalarMatrix(const std::string& tag, const fvScalarMatrix& M)
    {
        ensureDir();
        writeRaw(full(tag + ".diag"), reinterpret_cast<const char*>(M.diag().begin()),
                 M.diag().size()*sizeof(scalar));
        if (M.hasUpper())
        {
            writeRaw(full(tag + ".upper"), reinterpret_cast<const char*>(M.upper().begin()),
                     M.upper().size()*sizeof(scalar));
        }
        else
        {
            std::ofstream(full(tag + ".upper"), std::ios::trunc).close();
        }
        if (M.hasLower())
        {
            writeRaw(full(tag + ".lower"), reinterpret_cast<const char*>(M.lower().begin()),
                     M.lower().size()*sizeof(scalar));
        }
        else
        {
            std::ofstream(full(tag + ".lower"), std::ios::trunc).close();
        }
        writeRaw(full(tag + ".source"), reinterpret_cast<const char*>(M.source().begin()),
                 M.source().size()*sizeof(scalar));
    }

    void dumpVectorMatrix(const std::string& tag, const fvVectorMatrix& M)
    {
        ensureDir();
        writeRaw(full(tag + ".diag"), reinterpret_cast<const char*>(M.diag().begin()),
                 M.diag().size()*sizeof(scalar));
        if (M.hasUpper())
        {
            writeRaw(full(tag + ".upper"), reinterpret_cast<const char*>(M.upper().begin()),
                     M.upper().size()*sizeof(scalar));
        }
        else
        {
            std::ofstream(full(tag + ".upper"), std::ios::trunc).close();
        }
        if (M.hasLower())
        {
            writeRaw(full(tag + ".lower"), reinterpret_cast<const char*>(M.lower().begin()),
                     M.lower().size()*sizeof(scalar));
        }
        else
        {
            std::ofstream(full(tag + ".lower"), std::ios::trunc).close();
        }

        const Field<vector>& src = M.source();
        std::vector<double> buf(3*src.size());
        forAll(src, i)
        {
            buf[3*i+0] = src[i].x();
            buf[3*i+1] = src[i].y();
            buf[3*i+2] = src[i].z();
        }
        writeRaw(full(tag + ".source"), reinterpret_cast<const char*>(buf.data()),
                 buf.size()*sizeof(double));
    }

    void writePatches(const fvMesh& mesh)
    {
        ensureDir();
        const polyBoundaryMesh& bm = mesh.boundaryMesh();
        std::ofstream os(full("patches.txt"), std::ios::trunc);
        os << "# idx name type startFace nFaces nInternalFaces\n";
        os << "# nCells " << mesh.nCells() << " nFaces " << mesh.nFaces()
           << " nPoints " << mesh.nPoints() << "\n";
        label start = 0;
        forAll(bm, pi)
        {
            os << pi << ' ' << bm[pi].name() << ' ' << bm[pi].type()
               << ' ' << start << ' ' << bm[pi].size()
               << ' ' << mesh.nInternalFaces() << '\n';
            start += bm[pi].size();
        }
        os.close();
    }

    void dumpGeometry(const fvMesh& mesh)
    {
        ensureDir();
        writePatches(mesh);

        // C.c (3*nCells)
        {
            const volVectorField& C = mesh.C();
            const vectorField& ci = C.primitiveField();
            std::vector<double> buf(3*ci.size());
            forAll(ci, i)
            {
                buf[3*i+0] = ci[i].x();
                buf[3*i+1] = ci[i].y();
                buf[3*i+2] = ci[i].z();
            }
            writeRaw(full("C.c"), reinterpret_cast<const char*>(buf.data()),
                     buf.size()*sizeof(double));
        }

        // V.c
        writeRaw(full("V.c"), reinterpret_cast<const char*>(mesh.V().begin()),
                 mesh.V().size()*sizeof(scalar));

        dumpFaceV("Cf", mesh.Cf());
        dumpFaceV("Sf", mesh.Sf());
        dumpFaceS("magSf", mesh.magSf());

        // weights / deltaCoeffs / corr: internal .f + boundary .b
        const surfaceScalarField& w = mesh.weights();
        writeRaw(full("weights.f"), reinterpret_cast<const char*>(w.primitiveField().begin()),
                 w.primitiveField().size()*sizeof(scalar));
        {
            const auto& bf = w.boundaryField();
            std::ofstream os(full("weights.b"), std::ios::binary | std::ios::trunc);
            forAll(bf, pi)
            {
                const scalarField& pf = bf[pi];
                os.write(reinterpret_cast<const char*>(pf.begin()),
                         pf.size()*sizeof(scalar));
            }
            os.close();
        }

        const surfaceScalarField& dc = mesh.deltaCoeffs();
        writeRaw(full("deltaCoeffs.f"), reinterpret_cast<const char*>(dc.primitiveField().begin()),
                 dc.primitiveField().size()*sizeof(scalar));
        {
            const auto& bf = dc.boundaryField();
            std::ofstream os(full("deltaCoeffs.b"), std::ios::binary | std::ios::trunc);
            forAll(bf, pi)
            {
                const scalarField& pf = bf[pi];
                os.write(reinterpret_cast<const char*>(pf.begin()),
                         pf.size()*sizeof(scalar));
            }
            os.close();
        }

        const surfaceVectorField& corr = mesh.nonOrthCorrectionVectors();
        {
            const vectorField& ci = corr.primitiveField();
            std::vector<double> buf(3*ci.size());
            forAll(ci, i)
            {
                buf[3*i+0] = ci[i].x();
                buf[3*i+1] = ci[i].y();
                buf[3*i+2] = ci[i].z();
            }
            writeRaw(full("corr.f"), reinterpret_cast<const char*>(buf.data()),
                     buf.size()*sizeof(double));
        }
        {
            const auto& bf = corr.boundaryField();
            std::ofstream os(full("corr.b"), std::ios::binary | std::ios::trunc);
            forAll(bf, pi)
            {
                const vectorField& pf = bf[pi];
                forAll(pf, j)
                {
                    double v[3] = {pf[j].x(), pf[j].y(), pf[j].z()};
                    os.write(reinterpret_cast<const char*>(v), sizeof(v));
                }
            }
            os.close();
        }

        // owner / neighbour（label = int32）
        writeRaw(full("owner.allf"), reinterpret_cast<const char*>(mesh.owner().begin()),
                 mesh.owner().size()*sizeof(label));
        writeRaw(full("neighbour.f"), reinterpret_cast<const char*>(mesh.neighbour().begin()),
                 mesh.neighbour().size()*sizeof(label));
    }
}
