// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ivan K. (Simple Rose)
// GPU benchmark: GEMV and GEMM on the exact dp4a paths. Run on one device: CUDA_VISIBLE_DEVICES=<id> ./bench_cuda
// Environment: MF_BLOCK (block size of the blocked cases) and MF_K (inner dimension) override the defaults.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "../quant.hpp"
#include "../gemm.cuh"
using namespace mf;
using mf::cuda::DeviceTensor;

static Tensor random_tensor(size_t r, size_t c, Format f, int block, std::mt19937_64& g) {
    Tensor t(r, c, f, 0, block);
    uint8_t* p = t.data();
    for (size_t i = 0; i + 8 <= t.storage_bytes(); i += 8) { uint64_t v = g(); std::memcpy(p + i, &v, 8); }
    const size_t used = c * size_t(t.width());                           // bits of a row that hold elements: the padding after them stays zero
    for (size_t i = 0; i < r; ++i) {
        uint8_t* row = t.row(i);
        if (used % 8) row[used / 8] &= uint8_t((1u << (used % 8)) - 1);
        std::memset(row + (used + 7) / 8, 0, t.row_bytes() - (used + 7) / 8);
    }
    if (block) for (size_t i = 0; i < r * t.blocks_per_row(); ++i) t.set_bscale(i / t.blocks_per_row(), i % t.blocks_per_row(), uint16_t(0x2800 + g() % 0x1000));
    return t;
}
template <class F> static double time_ms(F f, int iters) {
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (int i = 0; i < 3; ++i) f();
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i) f();
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a); cudaEventDestroy(b);
    return ms / iters;
}
int main() {
    int dev = 0; MF_CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp pr; MF_CUDA_CHECK(cudaGetDeviceProperties(&pr, dev));
    int khz = 0, bus = 0; MF_CUDA_CHECK(cudaDeviceGetAttribute(&khz, cudaDevAttrMemoryClockRate, dev)); MF_CUDA_CHECK(cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, dev));
    printf("device: %s, %d SMs, peak DRAM %.0f GB/s\n", pr.name, pr.multiProcessorCount, 2.0 * khz * 1e3 * (bus / 8) / 1e9);
    std::mt19937_64 g(1);
    struct Shape { size_t M, K; };
    printf("\nGEMV  (x = MF8-Q)\n%-8s %6s %6s %5s %9s %9s %8s\n", "A", "M", "K", "block", "time us", "GB/s", "Gmac/s");
    for (Shape s : {Shape{4096, 4096}, Shape{14336, 4096}}) for (Format fa : {Format::MF4_Q, Format::MF6_Q, Format::MF8_Q, Format::MF6_U}) for (int block : {0, 32}) {
        Tensor A = random_tensor(s.M, s.K, fa, block, g), X = random_tensor(1, s.K, Format::MF8_Q, block, g);
        DeviceTensor dA(A), dX(X);
        uint16_t* out; MF_CUDA_CHECK(cudaMalloc(&out, s.M * 2));
        cuda::OutSpec o; o.kind = 0; o.dst = Format::MF16_Q; o.ptr = out;
        double ms = time_ms([&] { cuda::gemv_out(dA, dX, o); }, 50);
        double bytes = double(A.storage_bytes()) + double(s.M * A.blocks_per_row() * 2);
        printf("%-8s %6zu %6zu %5d %9.1f %9.1f %8.1f\n", name(fa), s.M, s.K, block, ms * 1e3, bytes / ms / 1e6, double(s.M) * s.K / ms / 1e6);
        cudaFree(out);
    }
    printf("\nGEMM  (B = MF8-Q, M = K = 4096)\n%-8s %5s %5s %9s %8s %8s\n", "A", "N", "block", "time us", "TOPS", "GB/s(A)");
    for (size_t N : {16, 128, 512}) for (Format fa : {Format::MF4_Q, Format::MF6_Q, Format::MF8_Q, Format::MF6_U}) for (int block : {0, 32}) {
        const size_t M = 4096, K = 4096;
        Tensor A = random_tensor(M, K, fa, block, g), B = random_tensor(N, K, Format::MF8_Q, block, g);
        DeviceTensor dA(A), dB(B);
        uint16_t* out; MF_CUDA_CHECK(cudaMalloc(&out, M * N * 2));
        cuda::OutSpec o; o.kind = 0; o.dst = Format::MF16_Q; o.ptr = out;
        double ms = time_ms([&] { cuda::gemm_out(dA, dB, o); }, 10);
        printf("%-8s %5zu %5d %9.1f %8.2f %8.1f\n", name(fa), N, block, ms * 1e3, 2.0 * M * N * K / ms / 1e9, double(A.storage_bytes()) / ms / 1e6);
        cudaFree(out);
    }
    printf("\nGEMM int8 pairs (A x B, M = K = 4096, no block)\n%-8s %-8s %5s %9s %8s\n", "A", "B", "N", "time us", "TOPS");
    for (size_t N : {16, 128, 512}) for (auto pr : std::vector<std::pair<Format, Format>>{{Format::MF4_Q, Format::MF6_U}, {Format::MF6_U, Format::MF6_U}, {Format::MF4_U, Format::MF4_Q}, {Format::MF6_Q, Format::MF6_U}, {Format::MF6_Q, Format::MF6_Q}, {Format::MF8_Q, Format::MF8_U}}) {
        const int blk = getenv("MF_BLOCK") ? atoi(getenv("MF_BLOCK")) : 0;   // MF_BLOCK: block size, 0 = none
        const size_t M = 4096, K = getenv("MF_K") ? size_t(atol(getenv("MF_K"))) : 4096;  // MF_K overrides K
        Tensor A = random_tensor(M, K, pr.first, blk, g), B = random_tensor(N, K, pr.second, blk, g);
        DeviceTensor dA(A), dB(B);
        uint16_t* out; MF_CUDA_CHECK(cudaMalloc(&out, M * N * 2));
        cuda::OutSpec o; o.kind = 0; o.dst = Format::MF16_Q; o.ptr = out;
        double ms = time_ms([&] { cuda::gemm_out(dA, dB, o); }, 10);
        printf("%-8s %-8s %5zu %9.1f %8.2f\n", name(pr.first), name(pr.second), N, ms * 1e3, 2.0 * M * N * K / ms / 1e9);
        cudaFree(out);
    }
}
