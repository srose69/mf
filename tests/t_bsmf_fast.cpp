// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ivan K. (Simple Rose)
// Fast BSMF CPU kernels against the reference kernel on random shapes, random data and worst-case data for the accumulators:
// the exact results acc Q (128 bit) and the MF16 codes; static activations and MF8-A (a scale byte per block of 32); modes: 0 random data, 1 extreme codes,
// 2 every element at the top node, 3 the same with random signs; every range q of the relative code; rows of odd length; headers whose sizes would wrap or whose q is invalid. Build: g++ -O2 -std=c++17 -march=native -fopenmp t_bsmf_fast.cpp -o t_bsmf_fast
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include "bsmf_common.hpp"
using namespace bsmf;
int main() {
    std::mt19937 g(7); long cases = 0, fails = 0;
    auto check = [&](int w, int b, size_t M, size_t N, size_t K, int mode, bool mfa) {
        auto da = random_tensor(g, M, K, w, b, mode > 0); auto dx = random_act(g, N, K, int(g() % 7) - 3, mode > 0, mfa);
        if (mode >= 2) { saturate(da, mode == 3, g); saturate_act(dx, mode == 3, g); }
        const View A = parse(da.data(), da.size()); const ActView X = parse_act(dx.data(), dx.size());
        std::vector<i128> x(M * N), y(M * N); std::vector<uint16_t> cx(M * N), cy(M * N); const int ko = int(g() % 9) - 4;
        gemm_exact(A, X, x.data()); gemm_exact_ref(A, X, y.data());
        gemm_mf16(A, X, ko, cx.data());
        { Out o; o.code = cy.data(); mf16_scales(A.t, X.kx, ko, o.mt, o.E); gemm_ref(A, X, o); }
        ++cases;
        if (x != y || cx != cy) { ++fails; if (fails < 20) printf("FAIL w=%d b=%d %zux%zux%zu mode=%d mfa=%d\n", w, b, M, N, K, mode, int(mfa)); }
        // MF16-A output: codes (padding included), scale bytes and the exact results of the fast kernels against the scalar reference; a canary fills the buffers first
        const size_t ys = mf16a_ystride(M), ss = mf16a_sstride(M); int kos[2] = {ko, ko};
        for (int pass = 0; pass < 2; ++pass) {
            if (pass == 1) {                                                     // an output scale with every |N_j| 2^E below 2^14: all blocks are in the static range, all scale bytes 0
                int64_t mt0; int E0; mf16_scales(A.t, X.kx, 0, mt0, E0); u128 mx = 0;
                std::vector<i128> e0(M * N); gemm_exact(A, X, e0.data()); for (const i128 v : e0) { const u128 a = v < 0 ? u128(0) - u128(v) : u128(v); mx = std::max(mx, a * u128(mt0 < 0 ? -mt0 : mt0)); }
                kos[1] = E0 - (14 - bit_length(mx));
            }
            std::vector<i128> ex(M * N, 7), ey(M * N, 9); std::vector<uint16_t> ca(N * ys, 0xABCD), cb(N * ys, 0x1234); std::vector<uint8_t> sa(N * ss, 0xAB), sb(N * ss, 0x12);
            gemm_mf16a(A, X, kos[pass], ca.data(), sa.data(), ex.data());
            { Out o; o.exact = ey.data(); o.code = cb.data(); o.scale = sb.data(); o.ystride = ys; o.sstride = ss; mf16_scales(A.t, X.kx, kos[pass], o.mt, o.E); gemm_ref(A, X, o); }
            ++cases;
            bool ok = ex == ey && ca == cb && sa == sb;
            if (pass == 1) {                                                     // static identity: bytes 0 and the codes of the static format
                std::vector<uint16_t> cs(M * N); gemm_mf16(A, X, kos[1], cs.data());
                for (size_t n = 0; n < N; ++n) for (size_t m = 0; m < M; ++m) ok &= ca[n * ys + m] == cs[m * N + n];
                for (size_t n = 0; n < N; ++n) for (size_t b = 0; b < (M + 31) / 32; ++b) ok &= sa[n * ss + b] == 0;
            }
            if (!ok) { ++fails; if (fails < 20) printf("FAIL MF16-A pass %d w=%d b=%d %zux%zux%zu mode=%d mfa=%d\n", pass, w, b, M, N, K, mode, int(mfa)); }
        }
    };
    for (int w : {4, 6, 8}) for (int b : {8, 16, 32}) for (int mfa = 0; mfa < 2; ++mfa) {
        for (int mode = 0; mode < 4; ++mode) {
            for (size_t M : {1, 2, 3, 5, 7, 12, 13, 31, 32, 33, 70, 97}) for (size_t N : {1, 2, 3, 4, 5, 6, 7, 11, 17, 40}) for (size_t K : {32, 96, 160, 544}) check(w, b, M, N, K, mode, mfa);
            for (size_t K : {1024, 1056, 2080, 4096, 8192}) { check(w, b, 9, 5, K, mode, mfa); check(w, b, 24, 200, K, mode, mfa); check(w, b, 4, 420, K, mode, mfa); }
            check(w, b, 3, 1, 16384, mode, mfa); check(w, b, 13, 2, 12288, mode, mfa); check(w, b, 3, 2, 32768, mode, mfa); check(w, b, 5, 3, 65536, mode, mfa);
        }
    }
    // the scale rule of MF16-A at its exact boundary (make_boundary): fast kernels against the scalar reference for a sweep of output scales
    for (int w : {4, 6, 8}) for (int b : {8, 16, 32}) for (size_t M : {1, 5, 32, 33, 70, 130}) for (size_t N : {1, 2, 3, 9, 70}) {
        std::vector<uint8_t> da, dx; make_boundary(g, w, b, M, N, 96, da, dx);
        const View A = parse(da.data(), da.size()); const ActView X = parse_act(dx.data(), dx.size()); const size_t ys = mf16a_ystride(M), ss = mf16a_sstride(M);
        for (int ko = -9; ko <= 9; ++ko) {
            std::vector<i128> ex(M * N), ey(M * N); std::vector<uint16_t> ca(N * ys), cb(N * ys); std::vector<uint8_t> sa(N * ss), sb(N * ss);
            gemm_mf16a(A, X, ko, ca.data(), sa.data(), ex.data());
            { Out o; o.exact = ey.data(); o.code = cb.data(); o.scale = sb.data(); o.ystride = ys; o.sstride = ss; mf16_scales(A.t, X.kx, ko, o.mt, o.E); gemm_ref(A, X, o); }
            ++cases; if (ex != ey || ca != cb || sa != sb) { ++fails; if (fails < 20) printf("FAIL boundary w=%d b=%d %zux%zu ko=%d\n", w, b, M, N, ko); }
        }
    }
    // rows of odd length (w = 4 packs two codes per byte) and blocks that do not divide 32: decode_row writes exactly cols values, the kernels match the reference
    for (int w : {4, 6, 8}) for (auto cb : {std::pair<size_t, int>{1, 1}, {3, 3}, {5, 1}, {7, 7}, {9, 3}, {33, 11}, {35, 5}, {97, 97}}) {
        const size_t cols = cb.first; const int b = cb.second;
        for (int rep = 0; rep < 8; ++rep) {
            auto da = random_tensor(g, 4, cols, w, b, rep & 1); auto dx = random_act(g, 3, cols, 0, rep & 1, false);
            const View A = parse(da.data(), da.size()); const ActView X = parse_act(dx.data(), dx.size());
            const Lut lut = make_lut(w); bool ok = true;
            for (size_t r = 0; r < A.rows; ++r) {
                std::vector<int16_t> out(cols + 8, int16_t(0x5A5A)); decode_row(A, r, out.data(), lut);
                for (size_t k = 0; k < cols; ++k) {
                    uint32_t code = 0; for (int bit = 0; bit < w; ++bit) { const size_t pos = k * size_t(w) + size_t(bit); code |= uint32_t((A.elem[r * A.el_stride + pos / 8] >> (pos % 8)) & 1) << bit; }
                    ok &= out[k] == lut.v[code];
                }
                for (size_t k = cols; k < out.size(); ++k) ok &= out[k] == int16_t(0x5A5A);                  // nothing written past the row
            }
            std::vector<i128> x(4 * 3), y(4 * 3); std::vector<uint16_t> cx(4 * 3), cy(4 * 3);
            gemm_exact(A, X, x.data()); gemm_exact_ref(A, X, y.data()); gemm_mf16(A, X, 0, cx.data());
            { Out o; o.code = cy.data(); mf16_scales(A.t, X.kx, 0, o.mt, o.E); gemm_ref(A, X, o); }
            ++cases; if (!ok || x != y || cx != cy) { ++fails; if (fails < 20) printf("FAIL odd cols w=%d cols=%zu b=%d (decode %d)\n", w, cols, b, int(ok)); }
        }
    }
    // parse and parse_act reject headers whose sizes would wrap around, non-finite scales, overlong rows and truncated tensors
    {
        auto rejects = [&](auto fn, const char* word) { try { fn(); } catch (const std::invalid_argument& e) { return std::string(e.what()).find(word) != std::string::npos; } return false; };
        auto bsmf_header = [](uint32_t rows, uint32_t cols, int w, int b, float t, int q = 9) {
            std::vector<uint8_t> h(64, 0); std::memcpy(h.data(), "BSMF", 4); h[4] = uint8_t(w); h[5] = uint8_t(b); h[6] = uint8_t(q);
            std::memcpy(h.data() + 8, &rows, 4); std::memcpy(h.data() + 12, &cols, 4); std::memcpy(h.data() + 16, &t, 4); return h;
        };
        auto act_header = [](uint32_t rows, uint32_t cols, int layout) {
            std::vector<uint8_t> h(64, 0); std::memcpy(h.data(), "MFAC", 4); h[4] = 8; h[5] = uint8_t(layout);
            std::memcpy(h.data() + 8, &rows, 4); std::memcpy(h.data() + 12, &cols, 4); return h;
        };
        // 32 + align16(rows) + (rel_stride + el_stride) rows = 2^64 + 16 (w = 8, b = 1), and 16 + (align16(cols) + align16(cols / 32)) rows = 2^64
        const auto h1 = bsmf_header(2874229232u, 4278652944u, 8, 1, 1.0f); const auto h2 = act_header(4253133195u, 4205782176u, 1);
        ++cases; if (!rejects([&] { parse(h1.data(), h1.size()); }, "truncated")) { ++fails; printf("FAIL parse accepts a wrapping header\n"); }
        ++cases; if (!rejects([&] { parse_act(h2.data(), h2.size()); }, "truncated")) { ++fails; printf("FAIL parse_act accepts a wrapping header\n"); }
        ++cases; const auto h3 = bsmf_header(1, 32, 4, 32, NAN), h4 = bsmf_header(1, 32, 4, 32, INFINITY);
        if (!rejects([&] { parse(h3.data(), h3.size()); }, "header") || !rejects([&] { parse(h4.data(), h4.size()); }, "header")) { ++fails; printf("FAIL parse accepts a non-finite scale\n"); }
        ++cases; const auto hq0 = bsmf_header(1, 32, 4, 32, 1.0f, kQMin - 1), hq1 = bsmf_header(1, 32, 4, 32, 1.0f, kQMax + 1);
        if (!rejects([&] { parse(hq0.data(), hq0.size()); }, "header") || !rejects([&] { parse(hq1.data(), hq1.size()); }, "header")) { ++fails; printf("FAIL parse accepts a range q outside %d..%d\n", kQMin, kQMax); }
        ++cases; const auto h5 = bsmf_header(0, uint32_t(kMaxCols + 32), 4, 32, 1.0f), h6 = act_header(0, uint32_t(kMaxCols + 32), 0);
        if (!rejects([&] { parse(h5.data(), h5.size()); }, "longer") || !rejects([&] { parse_act(h6.data(), h6.size()); }, "longer")) { ++fails; printf("FAIL overlong rows accepted\n"); }
        ++cases; { const auto ok1 = bsmf_header(0, uint32_t(kMaxCols), 4, 32, 1.0f); try { parse(ok1.data(), ok1.size()); } catch (...) { ++fails; printf("FAIL parse rejects the longest row\n"); } }
        ++cases; auto da = random_tensor(g, 5, 96, 6, 16), dx = random_act(g, 3, 96, 0, false, true);
        if (!rejects([&] { parse(da.data(), da.size() - 1); }, "truncated") || !rejects([&] { parse_act(dx.data(), dx.size() - 1); }, "truncated")) { ++fails; printf("FAIL truncated tensors accepted\n"); }
    }
    printf("bsmf fast: %ld cases, %s (%ld failures)\n", cases, fails ? "FAILED" : "OK", fails);
    return fails != 0;
}
