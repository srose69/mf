// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ivan K. (Simple Rose)
// Integer sums are exact, so the result must not depend on the thread count, the K split or the kernel: the exact sums and the final gemm() output
// for seven thread counts, against the reference. Without OpenMP the thread count is fixed and only the comparison with the reference remains.
#include "common.hpp"
#ifdef _OPENMP
#include <omp.h>
#endif
int main() {
    std::mt19937 g(31);
#ifdef _OPENMP
    const std::vector<int> threads = {1, 2, 3, 5, 7, 12, 20};
#else
    const std::vector<int> threads = {1};
    puts("built without OpenMP: a single thread count, only the comparison with the reference is checked");
#endif
    size_t cases = 0;
    struct Shape { size_t M, N, K; };
    for (Shape sh : {Shape{37, 1, 9000}, Shape{37, 3, 9000}, Shape{37, 16, 9000}, Shape{300, 40, 2048}, Shape{8, 20, 70000}}) {
        for (Format fa : {Format::MF4_Q, Format::MF6_U, Format::MF8_Q}) for (Format fb : {Format::MF6_U, Format::MF8_Q}) for (int block : {0, 32, 256}) {
            Tensor A = make(g, sh.M, sh.K, fa, 0, block, Random), B = make(g, sh.N, sh.K, fb, 0, block, Random);
            Options o; o.out = Format::MF16_Q; o.scale = pick_out_scale(A, B, o.out, 1);
            std::vector<i128> first; Tensor y_first;
            for (int t : threads) {
#ifdef _OPENMP
                omp_set_num_threads(t);
#endif
                std::vector<i128> d;
                CHECK(detail::compute_dots(A, B, d), "no integer path");
                Tensor y = gemm(A, B, o);
                if (first.empty()) { first = d; y_first = y; }
                else {
                    CHECK(d == first, "threads=%d differs: %s x %s M=%zu N=%zu K=%zu block %d", t, name(fa), name(fb), sh.M, sh.N, sh.K, block);
                    CHECK(same(y, y_first), "threads=%d: gemm output differs: %s x %s M=%zu N=%zu K=%zu block %d", t, name(fa), name(fb), sh.M, sh.N, sh.K, block);
                }
            }
            std::vector<i128> want = ref_dots(A, B);
            CHECK(first == want, "differs from the reference: %s x %s", name(fa), name(fb));
            CHECK(same(y_first, ref::gemm(A, B, o)), "gemm output differs from the reference: %s x %s", name(fa), name(fb));
            ++cases;
        }
    }
    printf("determinism: %zu operand sets x %zu thread counts, %s (%d failures)\n", cases, threads.size(), fails ? "FAILED" : "OK", fails);
    return fails != 0;
}
