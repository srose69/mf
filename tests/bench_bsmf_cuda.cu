// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ivan K. (Simple Rose)
// Speed of the BSMF CUDA kernels (exact accumulation, one rounding to MF16 codes) on random tensors: MF8-A activations (a scale byte per block of 32).
// Run: CUDA_VISIBLE_DEVICES=<id> ./tests/bench_bsmf_cuda [A]   (A: the MF16-A output, a scale byte per block of 32 outputs, instead of the static MF16 output)
#include <cstdio>
#include "../bsmf/cuda/bsmf.cuh"
#include "bsmf_common.hpp"
int main(int argc, char** argv) {
    const bool oa = argc > 1 && argv[1][0] == 'A';
    std::mt19937 g(1); int dev = 0; cudaGetDevice(&dev); cudaDeviceProp p; cudaGetDeviceProperties(&p, dev);
    int khz = 0, bus = 0; cudaDeviceGetAttribute(&khz, cudaDevAttrMemoryClockRate, dev); cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, dev);
    printf("device: %s, %d SMs, peak DRAM %.0f GB/s\n", p.name, p.multiProcessorCount, 2.0 * khz * 1e3 * (bus / 8) / 1e9);
    printf("output: %s\n", oa ? "MF16-A" : "MF16 static");
    printf("%-10s %6s %6s %6s %9s %10s %9s\n", "scheme", "M", "N", "K", "us", "GB/s (A)", "Gop/s");
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (size_t M : {size_t(4096), size_t(14336)}) for (int w : {4, 6}) for (int b : {8, 16, 32}) {
        if (w == 6 && b == 8) continue;
        const size_t K = 4096;
        auto da = random_tensor(g, M, K, w, b); const bsmf::View A = bsmf::parse(da.data(), da.size());
        const double bytes = double(A.el_stride * M + A.rel_stride * M + M);
        for (size_t N : {size_t(1), size_t(2), size_t(4), size_t(8), size_t(16), size_t(64), size_t(512)}) {
            auto dx = random_act(g, N, K, 0, false, true); const bsmf::ActView X = bsmf::parse_act(dx.data(), dx.size());
            bsmf::cuda::Device d; d.mf16a = oa; bsmf::cuda::upload(d, A, X);
            const int reps = N >= 64 ? 10 : 40;
            for (int i = 0; i < 3; ++i) bsmf::cuda::gemv(d);
            cudaEventRecord(e0); for (int i = 0; i < reps; ++i) bsmf::cuda::gemv(d); cudaEventRecord(e1); cudaEventSynchronize(e1);
            float ms; cudaEventElapsedTime(&ms, e0, e1); const double t = ms * 1e-3 / reps;
            printf("BSMF%d b%-2d %6zu %6zu %6zu %9.1f %10.1f %9.1f\n", w, b, M, N, K, t * 1e6, bytes / t / 1e9, 2.0 * M * N * K / t / 1e9);
        }
    }
}
