// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ivan K. (Simple Rose)
// Speed of the BSMF CPU kernels (exact accumulation, one rounding to an MF16 code) on random valid tensors: GEMV and GEMM against MF8 activations
// (static, or MF8-A with a scale byte per block of 32 when run as: bench_bsmf a). A second argument A selects the MF16-A output (a scale byte per block of 32 outputs) instead of the static MF16 output.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include "bsmf_common.hpp"
using namespace bsmf;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
template <class F> static double best(F f, int reps) { double b = 1e30; for (int i = 0; i < reps; ++i) { double t = now(); f(); b = std::min(b, now() - t); } return b; }
int main(int argc, char** argv) {
    const bool mfa = argc > 1 && argv[1][0] == 'a', oa = argc > 2 && argv[2][0] == 'A';
    std::mt19937 g(1);
    printf("threads: %s\n", getenv("OMP_NUM_THREADS") ? getenv("OMP_NUM_THREADS") : "all");
    printf("output: %s\n", oa ? "MF16-A" : "MF16 static");
    printf("%-14s %6s %6s %6s %6s %9s %10s %9s\n", "scheme", "M", "N", "K", "block", "ms", "GB/s (A)", "Gop/s");
    for (int w : {4, 6, 8}) for (int b : {8, 16, 32}) {
        if (w != 4 && b == 8) continue;
        for (size_t M : {size_t(4096), size_t(14336)}) {
        const size_t K = 4096;
        auto da = random_tensor(g, M, K, w, b);
        const View A = parse(da.data(), da.size());
        for (size_t N : {size_t(1), size_t(2), size_t(4), size_t(8), size_t(16), size_t(64), size_t(512)}) {
            auto db = random_act(g, N, K, 0, false, mfa); const ActView X = parse_act(db.data(), db.size());
            std::vector<uint16_t> out(N * mf16a_ystride(M)); std::vector<uint8_t> sc(N * mf16a_sstride(M));
            auto run = [&] { if (oa) gemm_mf16a(A, X, 0, out.data(), sc.data()); else gemm_mf16(A, X, 0, out.data()); };
            run();
            const double t = best(run, N >= 64 ? 5 : 30);
            const double bytes = double(A.el_stride * M + A.rel_stride * M + M);
            printf("BSMF%d b%-2d x %-5s %6zu %6zu %6zu %6d %9.3f %10.1f %9.1f\n", w, b, mfa ? "MF8A" : "MF8", M, N, K, b, t * 1e3, bytes / t / 1e9, 2.0 * M * N * K / t / 1e9);
        }
        }
    }
}
