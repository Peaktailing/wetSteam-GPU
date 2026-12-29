// bench_spmv.cu -- S4 SpMV / face-ring gather microbenchmark on the frozen
// 35,200-cell mesh (69,770 internal faces, nnz ~ 174,740).
//
// Components measured:
//   * cuSPARSE CSR SpMV, CUSPARSE_SPMV_CSR_ALG1 and ALG2 (double)
//   * self-written row-based CSR gather kernel
//   * self-written face-parallel scatter kernel (atomicAdd on double)
//   * face-ring gather operator (per face: read owner/neighbour field, scatter
//     accumulate to cells; proxy for fvc::div(phi) / face interpolation)
//
// Timing: warmup 20, then 200 iterations with cudaEvent; reported mean.
// Bandwidth口径 printed two ways:
//   full bytes = vals*8 + colIdx*4 + rowPtr*4 + x*8 + y*8
//   task bytes = nnz*8 + (nCells*2 + nCells)*8
//
// Build:  cd ~/ws/wsGpu && bash build.sh bench_spmv
// Run:    ./bin/bench_spmv [caseDir]

#include "wsfv.h"
#include "ldu_internal.h"

#include <cusparse.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace {

#define CS_CHECK(call)                                                         \
    do {                                                                       \
        cusparseStatus_t _s = (call);                                          \
        if (_s != CUSPARSE_STATUS_SUCCESS) {                                   \
            std::fprintf(stderr, "cuSPARSE error %d at %s:%d\n", (int)_s,     \
                         __FILE__, __LINE__);                                  \
            std::exit(2);                                                       \
        }                                                                      \
    } while (0)

#define CU_CHECK(call)                                                          \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                   \
                         cudaGetErrorString(_e), __FILE__, __LINE__);          \
            std::exit(2);                                                       \
        }                                                                      \
    } while (0)

// parse an OF ascii labelList: return integer entries between first '(' and ')'
std::vector<int> parseLabelList(const std::string& path)
{
    std::ifstream f(path.c_str(), std::ios::binary);
    if (!f.is_open()) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(2); }
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    // strip // comments
    for (size_t i = 0; i < s.size();)
    {
        if (s[i] == '/' && i + 1 < s.size() && s[i + 1] == '/')
        {
            while (i < s.size() && s[i] != '\n') ++i;
            continue;
        }
        ++i;
    }
    std::vector<int> out;
    size_t lp = s.find('(');
    if (lp == std::string::npos) return out;
    size_t rp = s.find(')', lp);
    std::string body = s.substr(lp + 1, rp - lp - 1);
    const char* str = body.c_str();
    char* end = nullptr;
    while (*str)
    {
        while (*str == ' ' || *str == '\n' || *str == '\t' || *str == '\r') ++str;
        if (!*str) break;
        long v = std::strtol(str, &end, 10);
        if (end == str) break;
        out.push_back((int)v);
        str = end;
    }
    return out;
}

// deterministic PRNG field in [0,1)
double prng(int i)
{
    const double a = std::sin(i * 12.9898) * 43758.5453;
    return a - std::floor(a);
}

// face-ring gather proxy: out[owner] += w*x[owner]; out[neigh] += (1-w)*x[neigh]
__global__ void faceGatherKernel(int nF, const int* owner, const int* neighbour,
                                 const double* weight, const double* x, double* out)
{
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f < nF)
    {
        const int o = owner[f], nb = neighbour[f];
        atomicAdd(&out[o], weight[f] * x[o]);
        atomicAdd(&out[nb], (1.0 - weight[f]) * x[nb]);
    }
}

struct BenchResult {
    const char* name;
    double us;       // mean µs per SpMV / operator
    double nsFace;   // ns per internal face
    double gbFull;   // effective bandwidth, full bytes口径
    double gbTask;  // effective bandwidth, task口径
};

template <class Fn>
double benchTime(Fn&& fn, int warmup, int iters)
{
    for (int i = 0; i < warmup; ++i) fn();
    CU_CHECK(cudaDeviceSynchronize());

    cudaEvent_t e0, e1;
    CU_CHECK(cudaEventCreate(&e0));
    CU_CHECK(cudaEventCreate(&e1));
    double totalMs = 0.0;
    for (int i = 0; i < iters; ++i)
    {
        CU_CHECK(cudaEventRecord(e0));
        fn();
        CU_CHECK(cudaEventRecord(e1));
        CU_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0;
        CU_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        totalMs += ms;
    }
    CU_CHECK(cudaEventDestroy(e0));
    CU_CHECK(cudaEventDestroy(e1));
    return totalMs / iters * 1000.0;  // µs
}

}  // namespace

int main(int argc, char** argv)
{
    const std::string caseDir = argc > 1 ? argv[1] : "/home/hpcuser/ws/wsGpu/ref/case";
    const std::string mesh = caseDir + "/constant/polyMesh/";

    std::printf("=== S4 bench_spmv: %s ===\n", mesh.c_str());
    std::vector<int> owner = parseLabelList(mesh + "owner");
    std::vector<int> neighbour = parseLabelList(mesh + "neighbour");
    const int nF = (int)neighbour.size();
    int nC = 0;
    for (int o : owner) nC = std::max(nC, o + 1);
    std::printf("  nCells=%d  nInternalFaces=%d  nFaces=%d\n", nC, nF, (int)owner.size());

    // device mesh
    ws::Mesh m;
    m.nCells = nC; m.nInternalFaces = nF; m.nFaces = (int)owner.size();
    m.nBndFaces = m.nFaces - nF;
    m.owner = ws::devAllocN<int>(owner.size());
    ws::devH2D(m.owner, owner.data(), owner.size() * sizeof(int));
    m.neighbour = ws::devAllocN<int>(nF);
    ws::devH2D(m.neighbour, neighbour.data(), nF * sizeof(int));

    // synthetic matrix (laplacian-like M-matrix); values do not affect BW much
    std::vector<double> hDiag(nC, 0.0), hUpper(nF), hLower(nF);
    for (int f = 0; f < nF; ++f)
    {
        hUpper[f] = -(0.5 + 0.137 * (f % 13));
        hLower[f] = -(0.3 + 0.071 * (f % 11));
        hDiag[owner[f]] -= hUpper[f];
        hDiag[neighbour[f]] -= hLower[f];
    }
    for (int i = 0; i < nC; ++i) hDiag[i] += 1.0;

    ws::LduMatrix A;
    A.nCells = nC; A.nFaces = nF;
    A.diag = ws::devAllocN<double>(nC);
    A.upper = ws::devAllocN<double>(nF);
    A.lower = ws::devAllocN<double>(nF);
    A.source = ws::devAllocN<double>(nC);
    ws::devH2D(A.diag, hDiag.data(), nC * sizeof(double));
    ws::devH2D(A.upper, hUpper.data(), nF * sizeof(double));
    ws::devH2D(A.lower, hLower.data(), nF * sizeof(double));

    // CSR mirror
    int *rowPtr = nullptr, *colIdx = nullptr; double* vals = nullptr; int nnz = 0;
    ws::lduToCsr(m, A, &rowPtr, &colIdx, &vals, &nnz);
    std::printf("  CSR nnz=%d\n", nnz);

    // random x, y
    double* x = ws::devAllocN<double>(nC);
    double* y = ws::devAllocN<double>(nC);
    std::vector<double> hx(nC);
    for (int i = 0; i < nC; ++i) hx[i] = prng(i);
    ws::devH2D(x, hx.data(), nC * sizeof(double));

    // cuSPARSE vector descriptors (x const, y mutable)
    cusparseConstDnVecDescr_t xDn;
    cusparseDnVecDescr_t yDn;
    CS_CHECK(cusparseCreateConstDnVec(&xDn, nC, x, CUDA_R_64F));
    CS_CHECK(cusparseCreateDnVec(&yDn, nC, y, CUDA_R_64F));

    // weight array for face gather proxy
    double* weight = ws::devAllocN<double>(nF);
    std::vector<double> hw(nF);
    for (int f = 0; f < nF; ++f) hw[f] = 0.3 + 0.4 * prng(f + 1000);
    ws::devH2D(weight, hw.data(), nF * sizeof(double));

    // ---- cuSPARSE ----
    cusparseHandle_t handle;
    CS_CHECK(cusparseCreate(&handle));
    cusparseSpMatDescr_t mat;
    CS_CHECK(cusparseCreateCsr(&mat, nC, nC, nnz, rowPtr, colIdx, vals,
                               CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                               CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));
    const double alpha = 1.0, beta = 0.0;

    std::vector<BenchResult> results;

    // allocate a scratch buffer sized for the larger of ALG1/ALG2
    size_t bufSize1 = 0, bufSize2 = 0;
    CS_CHECK(cusparseSpMV_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                    &alpha, mat, xDn, &beta, yDn, CUDA_R_64F,
                                    CUSPARSE_SPMV_CSR_ALG1, &bufSize1));
    CS_CHECK(cusparseSpMV_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                    &alpha, mat, xDn, &beta, yDn, CUDA_R_64F,
                                    CUSPARSE_SPMV_CSR_ALG2, &bufSize2));
    void* buf = nullptr;
    if (std::max(bufSize1, bufSize2)) CU_CHECK(cudaMalloc(&buf, std::max(bufSize1, bufSize2)));

    for (int alg = 0; alg < 2; ++alg)
    {
        const cusparseSpMVAlg_t algId = alg == 0 ? CUSPARSE_SPMV_CSR_ALG1
                                                : CUSPARSE_SPMV_CSR_ALG2;
        double us = benchTime([&]() {
            CS_CHECK(cusparseSpMV(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                  &alpha, mat, xDn, &beta, yDn, CUDA_R_64F, algId, buf));
        }, 20, 200);
        results.push_back({alg == 0 ? "cuSPARSE CSR ALG1" : "cuSPARSE CSR ALG2",
                           us, 0.0, 0.0, 0.0});
    }

    // ---- self: row CSR gather ----
    double usRow = benchTime([&]() {
        ws::kSpmvRowCsr(nC, rowPtr, colIdx, vals, x, y);
    }, 20, 200);
    results.push_back({"self row-CSR SpMV", usRow, 0.0, 0.0, 0.0});

    // ---- self: face-parallel scatter (atomic) ----
    double usFace = benchTime([&]() {
        CU_CHECK(cudaMemset(y, 0, nC * sizeof(double)));
        ws::kSpmvFaceAtomic(nF, m.owner, m.neighbour, A.upper, A.lower, x, y);
    }, 20, 200);
    results.push_back({"self face-scatter atomic", usFace, 0.0, 0.0, 0.0});

    // ---- face-ring gather proxy ----
    double* outF = ws::devAllocN<double>(nC);
    double usGather = benchTime([&]() {
        CU_CHECK(cudaMemset(outF, 0, nC * sizeof(double)));
        faceGatherKernel<<<(nF + 255) / 256, 256>>>(nF, m.owner, m.neighbour, weight, x, outF);
    }, 20, 200);
    results.push_back({"face-ring gather proxy", usGather, 0.0, 0.0, 0.0});

    // ---- sanity: cuSPARSE y vs self row kernel ----
    {
        double* yRef = ws::devAllocN<double>(nC);
        ws::kSpmvRowCsr(nC, rowPtr, colIdx, vals, x, yRef);
        CS_CHECK(cusparseSpMV(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, mat, xDn,
                              &beta, yDn, CUDA_R_64F, CUSPARSE_SPMV_CSR_ALG1, buf));
        std::vector<double> hy(nC), href(nC);
        ws::devD2H(hy.data(), y, nC * sizeof(double));
        ws::devD2H(href.data(), yRef, nC * sizeof(double));
        double mAbs = 0.0;
        for (int i = 0; i < nC; ++i) mAbs = std::max(mAbs, std::fabs(hy[i] - href[i]));
        std::printf("  sanity: cuSPARSE ALG1 vs self row-CSR maxAbs=%.3e\n", mAbs);
        ws::devFree(yRef);
    }

    // ---- bandwidth accounting ----
    const double bytesFull = (double)nnz * 8 + (double)nnz * 4 + (double)(nC + 1) * 4 +
                             (double)nC * 8 + (double)nC * 8;
    const double bytesTask = (double)nnz * 8 + (double)(nC * 2 + nC) * 8;
    // face gather proxy: 2 x reads + 1 weight read + 2 scatter writes per face
    const double bytesGather = (double)nF * (2 * 8 + 8 + 2 * 8);

    std::printf("\n%-26s %10s %10s %12s %12s\n", "method", "us/SpMV", "ns/face",
                "GB/s(full)", "GB/s(task)");
    for (auto& r : results)
    {
        const bool gather = std::string(r.name).find("gather") != std::string::npos;
        r.nsFace = r.us * 1000.0 / nF;
        if (gather)
        {
            r.gbFull = bytesGather / (r.us * 1e-6) / 1e9;
            r.gbTask = r.gbFull;
            std::printf("%-26s %10.2f %10.1f %12.2f %12.2f\n", r.name, r.us, r.nsFace,
                        r.gbFull, r.gbTask);
        }
        else
        {
            r.gbFull = bytesFull / (r.us * 1e-6) / 1e9;
            r.gbTask = bytesTask / (r.us * 1e-6) / 1e9;
            std::printf("%-26s %10.2f %10.1f %12.2f %12.2f\n", r.name, r.us, r.nsFace,
                        r.gbFull, r.gbTask);
        }
    }

    std::printf("\n  bytes/SpMV: full=%.0f B  task=%.0f B  (nnz=%d, nCells=%d)\n",
                bytesFull, bytesTask, nnz, nC);
    std::printf("  extrapolation: ALG2   40 SpMV -> %.2f ms ; 60 SpMV -> %.2f ms\n",
                results[1].us * 40 / 1000.0, results[1].us * 60 / 1000.0);
    std::printf("                self row 40 SpMV -> %.2f ms ; 60 SpMV -> %.2f ms\n",
                results[2].us * 40 / 1000.0, results[2].us * 60 / 1000.0);

    CS_CHECK(cusparseDestroySpMat(mat));
    CS_CHECK(cusparseDestroyDnVec(xDn));
    CS_CHECK(cusparseDestroyDnVec(yDn));
    CS_CHECK(cusparseDestroy(handle));
    if (buf) CU_CHECK(cudaFree(buf));
    ws::devFree(rowPtr); ws::devFree(colIdx); ws::devFree(vals);
    ws::devFree(x); ws::devFree(y); ws::devFree(weight); ws::devFree(outF);

    std::printf("=== done ===\n");
    return 0;
}
