// test_smoke.cu -- build-chain sanity: device query + one kernel + timer
#include "wsfv.h"
#include <cuda_runtime.h>

__global__ void saxpy(int n, double a, const double* x, double* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}

int main() {
    int dev = 0; cudaDeviceProp prop; cudaGetDeviceProperties(&prop, dev);
    std::printf("device: %s sm_%d.%d mem=%.1f GiB\n", prop.name, prop.major, prop.minor,
                prop.totalGlobalMem / 1073741824.0);
    const int n = 1 << 20;
    std::vector<double> hx(n), hy(n, 1.0);
    for (int i = 0; i < n; ++i) hx[i] = i * 1e-6;
    double *dx = ws::devAllocN<double>(n), *dy = ws::devAllocN<double>(n);
    ws::devH2D(dx, hx.data(), n * sizeof(double));
    ws::devH2D(dy, hy.data(), n * sizeof(double));
    saxpy<<<(n + 255) / 256, 256>>>(n, 2.0, dx, dy);
    ws::devSync();
    ws::devD2H(hy.data(), dy, n * sizeof(double));
    std::printf("saxpy y[0]=%g y[last]=%g (expect 1 3.097151)\n", hy[0], hy[n - 1]);
    ws::devFree(dx); ws::devFree(dy);
    return 0;
}