// gpu_util.cu -- device alloc / H2D / D2H / timing helpers (owner: main)
#include "wsfv.h"
#include <cuda_runtime.h>
#include <chrono>

namespace ws {

static void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        std::_Exit(2);
    }
}

void* devAlloc(size_t nbytes) {
    if (nbytes == 0) return nullptr;
    void* p = nullptr;
    ck(cudaMalloc(&p, nbytes), "cudaMalloc");
    ck(cudaMemset(p, 0, nbytes), "cudaMemset");
    return p;
}
void devFree(void* p) { if (p) cudaFree(p); }
void devH2D(void* d, const void* h, size_t n) { if (n) ck(cudaMemcpy(d, h, n, cudaMemcpyHostToDevice), "H2D"); }
void devD2H(void* h, const void* d, size_t n) { if (n) ck(cudaMemcpy(h, d, n, cudaMemcpyDeviceToHost), "D2H"); }
void devSync() { ck(cudaDeviceSynchronize(), "deviceSynchronize"); }
double devNowMs() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

int Mesh::patchId(const std::string& name) const {
    for (int i = 0; i < (int)patches.size(); ++i)
        if (patches[i].name == name) return i;
    return -1;
}
int Mesh::patchIdByType(const std::string& type, int nth) const {
    for (int i = 0; i < (int)patches.size(); ++i) {
        if (patches[i].type == type) {
            if (nth == 0) return i;
            --nth;
        }
    }
    return -1;
}

}  // namespace ws