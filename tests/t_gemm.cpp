// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ivan K. (Simple Rose)
// gemm.hpp against mf::ref::gemm: all Q/U pairs, blocks, scales, extreme codes, alpha/beta/C, float outputs.
#include "common.hpp"
int main() {
    std::mt19937 g(4242);
    size_t cases = 0;
    const Format qf[] = {Format::MF4_Q, Format::MF4_U, Format::MF6_Q, Format::MF6_U, Format::MF8_Q, Format::MF8_U, Format::MF16_Q, Format::MF16_U};
    for (Format fa : qf) for (Format fb : qf) {
        for (int block : {0, 32, 64, 128, 256, 512}) for (Fill fill : {Random, Extreme, Zeros, Sparse}) {
            for (size_t K : {size_t(128), size_t(1024), size_t(1024 + 128), size_t(1), size_t(33), size_t(100), size_t(1000)}) {
                const bool wide = fa == Format::MF16_Q || fa == Format::MF16_U || fb == Format::MF16_Q || fb == Format::MF16_U;
                if (wide && (K > 128 || fill == Extreme) && g() % 3) continue; // the wide path is slow in the reference
                size_t M = 1 + g() % 40, N = 1 + g() % 40;
                if (g() % 4 == 0) N = 1 + g() % 3;
                int sa = int(g() % 21) - 10, sb = int(g() % 21) - 10;
                bool neg = block && g() % 3 == 0;
                Tensor A = make(g, M, K, fa, sa, block, fill, neg), B = make(g, N, K, fb, sb, block, fill, neg);
#if defined(__AVX2__)                                                     // without AVX2 every pair runs on the reference path
                CHECK(detail::select_path(A, B) != detail::Path::Reference, "reference selected %s x %s", name(fa), name(fb));
#endif
                std::vector<i128> dots;
                if (detail::fast_ok(A, B)) {
                    bool ok = detail::compute_dots(A, B, dots);
                    if (ok) CHECK(dots == ref_dots(A, B), "dots %s x %s block %d fill %d K=%zu M=%zu N=%zu", name(fa), name(fb), block, int(fill), K, M, N);
                }
                Options o;
                Tensor c = make(g, M, N, qf[g() % 8], int(g() % 9) - 4, 0, Random);
                const Tensor* cp = nullptr;
                switch (g() % 4) {
                case 0: o.out = qf[g() % 8]; o.scale = pick_out_scale(A, B, o.out, int(g() % 4)); break;
                case 1: o.alpha = Scalar(int(g() % 7) - 3, int(g() % 9) - 4); o.beta = Scalar(int(g() % 5) - 2, int(g() % 9) - 4); o.scale = pick_out_scale(A, B, fa, 2) + 1; cp = &c; break;
                case 2: o.out = Format::MF16_Q; o.scale = pick_out_scale(A, B, Format::MF16_Q, 1); break;
                default: o.scale = pick_out_scale(A, B, fa, int(g() % 3)); break;
                }
                Tensor y = gemm(A, B, o, cp);
                Options ro = o; ro.kernel = Kernel::Reference;
                Tensor r = ref::gemm(A, B, ro, cp);
                CHECK(same(y, r), "gemm %s x %s block %d fill %d K=%zu M=%zu N=%zu", name(fa), name(fb), block, int(fill), K, M, N);
                if (cases % 3 == 0) {
                    for (Source s : {Source::FP32, Source::FP16, Source::BF16}) {
                        std::vector<uint32_t> o1(M * N), o2(M * N);
                        unsigned f1 = gemm_float(A, B, s, o1.data()), f2 = ref::gemm_float(A, B, s, o2.data());
                        CHECK(f1 == f2 && o1 == o2, "float out %s x %s block %d fill %d", name(fa), name(fb), block, int(fill));
                    }
                }
                ++cases;
            }
        }
    }
    // negative block scales and K tails (K not a multiple of 32 runs unblocked)
    for (int rep = 0; rep < 60; ++rep) {
        size_t K = 32 * (1 + g() % 8) + (rep % 2 ? 5 : 0);
        int block = (K % 32 == 0) ? 32 : 0;
        Tensor A = make(g, 7, K, Format::MF8_Q, 0, block, Random, true), B = make(g, 9, K, Format::MF6_U, 0, block, Random, true);
        Options o; o.scale = pick_out_scale(A, B, Format::MF8_Q, 1);
        CHECK(same(gemm(A, B, o), ref::gemm(A, B, o)), "gemm fallback K=%zu", K);
        ++cases;
    }
    // operands the integer path does not cover run on the reference: K = 0 (the result is beta * C), blocks of 8 and 16, blocks that are not multiples of 32
    for (Format fa : {Format::MF4_Q, Format::MF8_U, Format::MF16_Q}) for (Format fb : {Format::MF6_U, Format::MF16_U}) {
        Tensor A0(5, 0, fa), B0(7, 0, fb);
        CHECK(!detail::fast_ok(A0, B0), "K = 0 takes the integer path");
        Options o0; o0.out = Format::MF8_Q; o0.alpha = Scalar(3, 1);
        Tensor c0 = make(g, 5, 7, Format::MF8_Q, 0, 0, Random);
        CHECK(same(gemm(A0, B0, o0, &c0), ref::gemm(A0, B0, o0, &c0)), "gemm K = 0 %s x %s", name(fa), name(fb));
        Options z; z.out = Format::MF8_Q; Tensor yz = gemm(A0, B0, z);
        bool zero = true; for (size_t i = 0; i < yz.size(); ++i) zero &= yz.get(i) == 0;
        CHECK(zero && !yz.flags, "gemm K = 0 without C is +0 (%s x %s)", name(fa), name(fb));
        std::vector<uint32_t> f1(35, 7), f2(35, 9);
        CHECK(gemm_float(A0, B0, Source::FP32, f1.data()) == ref::gemm_float(A0, B0, Source::FP32, f2.data()) && f1 == f2, "gemm_float K = 0");
        ++cases;
        for (int block : {8, 16, 24, 40}) for (size_t K : {size_t(5 * block), size_t(5 * block + 3)}) {
            Tensor A = make(g, 6, K, fa, 0, block, Random, true), B = make(g, 9, K, fb, 0, block, Random, true);
            CHECK(!detail::fast_ok(A, B), "block %d takes the integer path", block);
            Options o; o.scale = pick_out_scale(A, B, fa, 1);
            CHECK(same(gemm(A, B, o), ref::gemm(A, B, o)), "gemm block %d %s x %s K=%zu", block, name(fa), name(fb), K);
            ++cases;
        }
    }
    {   // operands with different block sizes are rejected
        Tensor A = make(g, 4, 64, Format::MF8_Q, 0, 32, Random), B = make(g, 5, 64, Format::MF8_Q, 0, 64, Random);
        bool threw = false; try { gemm(A, B); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw, "blocks of different size accepted");
        ++cases;
    }
    {   // FP32 output into a float buffer
        Tensor A = make(g, 11, 96, Format::MF6_Q, 0, 32, Random), B = make(g, 6, 96, Format::MF8_U, 0, 32, Random);
        std::vector<float> f(66); std::vector<uint32_t> w(66);
        const unsigned fl = gemm_f32(A, B, f.data()), fr = ref::gemm_float(A, B, Source::FP32, w.data());
        CHECK(fl == fr && std::memcmp(f.data(), w.data(), 66 * 4) == 0, "gemm_f32");
        ++cases;
    }
    // long K: sums beyond int32 (extreme codes) and the int64 bound
    for (Format f : {Format::MF8_Q, Format::MF4_Q, Format::MF6_Q}) for (int block : {0, 32, 128}) {
        const size_t K = 1 << 18;
        Tensor A(7, K, f, 0, block), B(19, K, f, 0, block);
        const uint32_t mx = (1u << (bits_of(f) - 1)) - 1;
        for (size_t i = 0; i < A.size(); ++i) A.set(i, mx | (i % 5 == 3 ? mx + 1 : 0));
        for (size_t i = 0; i < B.size(); ++i) B.set(i, mx | (i % 7 == 1 ? mx + 1 : 0));
        if (block) {
            for (size_t i = 0; i < 7 * A.blocks_per_row(); ++i) A.set_bscale(i / A.blocks_per_row(), i % A.blocks_per_row(), 0x7fff);
            for (size_t i = 0; i < 19 * B.blocks_per_row(); ++i) B.set_bscale(i / B.blocks_per_row(), i % B.blocks_per_row(), 0x7ffe);
        }
        std::vector<i128> dots;
        CHECK(detail::compute_dots(A, B, dots) && dots == ref_dots(A, B), "long K dots %s block %d", name(f), block);
        ++cases;
    }
    // skinny shapes: many cores, few tiles -> split-K slices merged exactly
    for (Format fa : {Format::MF4_Q, Format::MF6_U, Format::MF8_Q, Format::MF6_Q}) for (Format fb : {Format::MF6_U, Format::MF8_Q}) for (int block : {0, 32, 256}) {
        const size_t M = 8 + g() % 9, N = 1 + g() % 20, K = 16384 + 32 * (g() % 7);
        Tensor A = make(g, M, K, fa, 0, block, Extreme), B = make(g, N, K, fb, 0, block, g() % 2 ? Extreme : Random);
        std::vector<i128> dots;
        CHECK(detail::compute_dots(A, B, dots) && dots == ref_dots(A, B), "split-K %s x %s block %d M=%zu N=%zu K=%zu", name(fa), name(fb), block, M, N, K);
        if (N == 1) { std::vector<i128> d1(M); gemv_dots(A, B, d1.data()); CHECK(d1 == ref_dots(A, B), "split-K gemv"); }
        ++cases;
    }
    printf("gemm: %zu cases, %s (%d failures)\n", cases, fails ? "FAILED" : "OK", fails);
    return fails != 0;
}
