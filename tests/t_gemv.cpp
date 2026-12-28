// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ivan K. (Simple Rose)
// gemv.hpp against mf::ref::gemm: all Q/U pairs, blocks, scales, extreme codes, alpha/beta/C.
#include "common.hpp"
int main() {
    std::mt19937 g(2026);
    size_t cases = 0;
    const Format qf[] = {Format::MF4_Q, Format::MF4_U, Format::MF6_Q, Format::MF6_U, Format::MF8_Q, Format::MF8_U, Format::MF16_Q, Format::MF16_U};
    for (Format fa : qf) for (Format fb : qf) {
        for (int block : {0, 32, 64, 128, 256, 512}) for (Fill fill : {Random, Extreme, Zeros, Sparse}) {
            for (size_t K : {size_t(128), size_t(1024), size_t(2048 + 128), size_t(1), size_t(33), size_t(100), size_t(1000)}) {
                if ((fa == Format::MF16_Q || fa == Format::MF16_U) && K > 1024 && fill != Random) continue; // faster
                size_t M = (g() % 3 == 0) ? 1 + g() % 3 : 4 + g() % 14;
                int sa = int(g() % 21) - 10, sb = int(g() % 21) - 10;
                bool neg = block && g() % 3 == 0;
                Tensor A = make(g, M, K, fa, sa, block, fill, neg), x = make(g, 1, K, fb, sb, block, fill, neg);
                Options o; o.kernel = Kernel::Auto;
                { // exact sums
                    std::vector<i128> got(M);
                    if (detail::fast_ok(A, x)) { gemv_dots(A, x, got.data()); auto want = ref_dots(A, x); CHECK(got == want, "dots %s x %s block %d fill %d K=%zu", name(fa), name(fb), block, int(fill), K); }
                }
                Tensor c = make(g, M, 1, qf[g() % 8], int(g() % 9) - 4, 0, Random);
                const Tensor* cp = nullptr;
                switch (g() % 4) {
                case 0: o.out = qf[g() % 8]; o.scale = pick_out_scale(A, x, o.out, int(g() % 4)); break;
                case 1: o.alpha = Scalar(int(g() % 7) - 3, int(g() % 9) - 4); o.beta = Scalar(int(g() % 5) - 2, int(g() % 9) - 4); o.scale = pick_out_scale(A, x, fa, 2) + 1; cp = &c; break;
                case 2: o.out = Format::MF16_Q; o.scale = pick_out_scale(A, x, Format::MF16_Q, 1); break;
                default: o.scale = pick_out_scale(A, x, fa, int(g() % 3)); break;
                }
                Tensor y = gemv(A, x, o, cp);
                Options ro = o; ro.kernel = Kernel::Reference;
                Tensor r = ref::gemm(A, x, ro, cp);
                CHECK(same(y, r), "gemv %s x %s block %d fill %d K=%zu M=%zu", name(fa), name(fb), block, int(fill), K, M);
                ++cases;
            }
        }
    }
    // negative block scales and K tails (K not a multiple of 32 runs unblocked)
    for (int rep = 0; rep < 50; ++rep) {
        size_t K = 32 * (1 + g() % 8) + (rep % 2 ? 3 : 0);
        int block = (K % 32 == 0) ? 32 : 0;
        Format fa = Format::MF8_Q, fb = Format::MF4_U;
        Tensor A = make(g, 5, K, fa, 0, block, Random, true), x = make(g, 1, K, fb, 0, block, Random, true);
        Options fo; fo.scale = pick_out_scale(A, x, fa, 1);
        Tensor y = gemv(A, x, fo), r = ref::gemm(A, x, fo);
        CHECK(same(y, r), "gemv fallback K=%zu", K);
        ++cases;
    }
    // operands the integer path does not cover run on the reference: K = 0 (the result is beta * c), blocks of 8 and 16, blocks that are not multiples of 32
    for (Format fa : {Format::MF4_Q, Format::MF8_U, Format::MF16_Q}) for (Format fb : {Format::MF6_U, Format::MF16_U}) {
        Tensor A0(5, 0, fa), x0(1, 0, fb);
        CHECK(!detail::fast_ok(A0, x0), "K = 0 takes the integer path");
        Options o0; o0.out = Format::MF8_Q; o0.alpha = Scalar(3, 1);
        Tensor c0 = make(g, 5, 1, Format::MF8_Q, 0, 0, Random);
        Tensor y0 = gemv(A0, x0, o0, &c0);
        CHECK(same(y0, ref::gemm(A0, x0, o0, &c0)), "gemv K = 0 %s x %s", name(fa), name(fb));
        Options z; z.out = Format::MF8_Q; Tensor yz = gemv(A0, x0, z);
        bool zero = true; for (size_t i = 0; i < yz.size(); ++i) zero &= yz.get(i) == 0;
        CHECK(zero && !yz.flags, "gemv K = 0 without c is +0 (%s x %s)", name(fa), name(fb));
        ++cases;
        for (int block : {8, 16, 24, 40}) for (size_t K : {size_t(5 * block), size_t(5 * block + 3)}) {
            Tensor A = make(g, 6, K, fa, 0, block, Random, true), x = make(g, 1, K, fb, 0, block, Random, true);
            CHECK(!detail::fast_ok(A, x), "block %d takes the integer path", block);
            Options o; o.scale = pick_out_scale(A, x, fa, 1);
            CHECK(same(gemv(A, x, o), ref::gemm(A, x, o)), "gemv block %d %s x %s K=%zu", block, name(fa), name(fb), K);
            ++cases;
        }
    }
    {   // operands with different block sizes are rejected
        Tensor A = make(g, 4, 64, Format::MF8_Q, 0, 32, Random), x = make(g, 1, 64, Format::MF8_Q, 0, 64, Random);
        bool threw = false; try { gemv(A, x); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw, "blocks of different size accepted");
        ++cases;
    }
    // long K: sums beyond int32 (MF8-Q, extreme codes) and int64 (MF16-Q)
    {
        for (Format f : {Format::MF8_Q, Format::MF4_Q, Format::MF16_Q}) for (int block : {0, 32}) {
            const size_t K = f == Format::MF16_Q ? 65536 * 2 : 1 << 20;
            Tensor A(3, K, f, 0, block), x(1, K, f, 0, block);
            const uint32_t mx = (1u << (bits_of(f) - 1)) - 1;
            for (size_t i = 0; i < A.size(); ++i) A.set(i, mx | (i % 3 == 2 ? mx + 1 : 0));
            for (size_t i = 0; i < x.size(); ++i) x.set(i, mx);
            if (block) { for (size_t i = 0; i < 3 * A.blocks_per_row(); ++i) A.set_bscale(i / A.blocks_per_row(), i % A.blocks_per_row(), 0x7fff); for (size_t i = 0; i < x.blocks_per_row(); ++i) x.block_scales()[i] = 0x7fff; }
            Options o; o.out = Format::MF16_Q;
            o.scale = pick_out_scale(A, x, Format::MF16_Q, 1);
            Tensor y = gemv(A, x, o), r = ref::gemm(A, x, o);
            CHECK(same(y, r), "gemv long K %s block %d", name(f), block);
            ++cases;
        }
    }
    printf("gemv: %zu cases, %s (%d failures)\n", cases, fails ? "FAILED" : "OK", fails);
    return fails != 0;
}
