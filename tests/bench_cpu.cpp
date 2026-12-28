// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ivan K. (Simple Rose)
// CPU kernel speed: GEMV (GB/s of weights) and GEMM (GOP/s, one MAC = 2 operations).
// Usage: ./bench_cpu [all|gemv|gemm|skinny]   (OMP_NUM_THREADS selects the thread count)
#include "common.hpp"
#include <chrono>
#include <cstdlib>
#include <tuple>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
template <class F> static double best(F f, int reps) { double b = 1e30; for (int i = 0; i < reps; ++i) { double t = now(); f(); b = std::min(b, now() - t); } return b; }
int main(int argc, char** argv) {
    std::mt19937 g(1);
    std::string mode = argc > 1 ? argv[1] : "all";
    if (mode == "all" || mode == "gemv") {
        printf("GEMV, threads: %s\n", getenv("OMP_NUM_THREADS") ? getenv("OMP_NUM_THREADS") : "all");
        printf("%-8s %-7s %6s %6s %9s %9s %9s\n", "weights", "acts", "M", "K", "block", "ms", "GB/s");
        for (auto [M, K] : {std::pair<size_t, size_t>{4096, 4096}, {14336, 4096}}) for (Format fa : {Format::MF4_Q, Format::MF6_U, Format::MF6_Q, Format::MF8_Q}) for (Format fx : {Format::MF6_U, Format::MF8_Q}) for (int block : {0, 32, 128}) {
            Tensor A = make(g, M, K, fa, 0, block, Random), x = make(g, 1, K, fx, 0, block, Random);
            std::vector<i128> dots(M);
            double t = best([&] { gemv_dots(A, x, dots.data()); }, 20);
            double gb = double(A.storage_bytes()) / t / 1e9;
            printf("%-8s %-7s %6zu %6zu %9d %9.3f %9.1f  %s\n", name(fa), name(fx), M, K, block, t * 1e3, gb, detail::path_name(detail::select_path(A, x)));
        }
    }
    if (mode == "all" || mode == "gemm") {
        printf("GEMM, threads: %s\n", getenv("OMP_NUM_THREADS") ? getenv("OMP_NUM_THREADS") : "all");
        printf("%-8s %-7s %5s %5s %5s %6s %9s %9s\n", "weights", "acts", "M", "N", "K", "block", "ms", "GOP/s");
        for (size_t N : {size_t(16), size_t(512)}) for (Format fa : {Format::MF4_Q, Format::MF6_U, Format::MF6_Q, Format::MF8_Q}) for (Format fb : {Format::MF6_U, Format::MF8_Q}) for (int block : {0, 32, 128}) {
            const size_t M = 4096, K = 4096;
            Tensor A = make(g, M, K, fa, 0, block, Random), B = make(g, N, K, fb, 0, block, Random);
            std::vector<i128> dots;
            detail::compute_dots(A, B, dots);
            double t = best([&] { detail::compute_dots(A, B, dots); }, 5);
            printf("%-8s %-7s %5zu %5zu %5zu %6d %9.2f %9.1f  %s\n", name(fa), name(fb), M, N, K, block, t * 1e3, 2.0 * M * N * K / t / 1e9, detail::path_name(detail::select_path(A, B)));
        }
    }
    if (mode == "all" || mode == "skinny") {
        printf("skinny shapes (split-K), threads: %s\n", getenv("OMP_NUM_THREADS") ? getenv("OMP_NUM_THREADS") : "all");
        for (auto [M, N, K] : {std::tuple<size_t, size_t, size_t>{64, 1, 16384}, {64, 16, 16384}, {16, 4, 65536}}) for (Format fa : {Format::MF4_Q, Format::MF8_Q}) for (Format fb : {Format::MF6_U, Format::MF8_Q}) for (int block : {0, 32}) {
            Tensor A = make(g, M, K, fa, 0, block, Random), B = make(g, N, K, fb, 0, block, Random);
            std::vector<i128> dots;
            detail::compute_dots(A, B, dots);
            double t = best([&] { detail::compute_dots(A, B, dots); }, 10);
            printf("%-8s %-7s M=%-4zu N=%-3zu K=%-6zu block %3d %8.3f ms %8.1f GOP/s %6.1f GB/s  %s\n", name(fa), name(fb), M, N, K, block, t * 1e3,
                   2.0 * M * N * K / t / 1e9, double(A.storage_bytes()) / t / 1e9, detail::path_name(detail::select_path(A, B)));
        }
    }
}
