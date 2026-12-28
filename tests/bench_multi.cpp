// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ivan K. (Simple Rose)
// Decode-once multi-vector kernel against the tiled GEMM for small N (4096 x N x 4096).
#include "common.hpp"
#include <chrono>
#if !defined(__AVX2__)
#error "bench_multi needs AVX2: build with -march=native on a CPU that has it"
#endif
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
template <class F> static double best(F f, int reps) { double b = 1e30; for (int i = 0; i < reps; ++i) { double t = now(); f(); b = std::min(b, now() - t); } return b; }
int main() {
    std::mt19937 g(1);
    const size_t M = 4096, K = 4096;
    printf("%-8s %-7s %5s %6s | %10s %8s | %10s %8s\n", "weights", "acts", "N", "block", "multi ms", "GB/s", "tiled ms", "GB/s");
    for (auto [fa, fb] : {std::pair<Format, Format>{Format::MF4_Q, Format::MF6_U}, {Format::MF4_Q, Format::MF8_Q}, {Format::MF8_Q, Format::MF8_Q}}) for (int block : {0, 32}) for (size_t N : {size_t(2), size_t(4), size_t(8), size_t(16), size_t(32), size_t(64)}) {
        Tensor A = make(g, M, K, fa, 0, block, Random), B = make(g, N, K, fb, 0, block, Random);
        std::vector<i128> d(M * N);
        const bool i8 = detail::select_path(A, B) == detail::Path::Int8;
        double tm = N <= 16 ? best([&] { if (i8) detail::dots_multi<true>(A, B, d.data()); else detail::dots_multi<false>(A, B, d.data()); }, 8) : 0;
        double tt = best([&] { if (i8) detail::dots_tiled<true>(A, B, d.data()); else detail::dots_tiled<false>(A, B, d.data()); }, 8);
        double gb = double(A.storage_bytes()) / 1e9;
        printf("%-8s %-7s %5zu %6d | %10.3f %8.1f | %10.3f %8.1f  %s\n", name(fa), name(fb), N, block, tm * 1e3, tm ? gb / tm : 0, tt * 1e3, gb / tt, i8 ? "int8" : "int16");
    }
}
