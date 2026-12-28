// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ivan K. (Simple Rose)
// Checks of the core in mf.hpp against first principles: codecs, FP16/BF16 conversion, reference GEMM.
// The oracles are independent of the library encoder: the nearest node is found by binary search over the decoded
// node values (ties toward the smaller magnitude) and the arithmetic is evaluated exactly in 128-bit integers.
#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>
#include "../mf.hpp"

using namespace mf;
static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; if (fails < 30) { printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } } while (0)

typedef __int128 i128;
static i128 shl(i128 v, int s) { return i128(u128(v) << s); }

// Magnitudes of all Q/U nodes of a format, increasing.
static std::vector<int64_t> nodes_of(Format f) {
    const uint32_t n = 1u << (bits_of(f) - 1);
    std::vector<int64_t> v(n);
    for (uint32_t m = 0; m < n; ++m) v[m] = decode(f, m).i;
    return v;
}

struct Expect { uint32_t code; unsigned flags; };
// Nearest node of |x| = P * 2^ex (P >= 0) in the format f with tensor exponent `scale`, ties to the smaller magnitude.
static Expect oracle_round(Format f, const std::vector<int64_t>& N, i128 P, int ex, bool neg, int scale) {
    const int en = scale - lattice_h(f);                       // node exponent
    const int e0 = std::min(ex, en);
    const i128 x = shl(P, ex - e0);
    auto node = [&](size_t j) { return shl(i128(N[j]), en - e0); };
    const uint32_t sign = 1u << (bits_of(f) - 1);
    if (P == 0) return {neg ? sign : 0u, 0};
    if (x > node(N.size() - 1)) return {(sign - 1) | (neg ? sign : 0u), OF | NX};
    size_t lo = 0, hi = N.size() - 1;                           // largest j with node(j) <= x
    while (lo < hi) { size_t mid = (lo + hi + 1) / 2; if (node(mid) <= x) lo = mid; else hi = mid - 1; }
    if (node(lo) == x) return {uint32_t(lo) | (neg ? sign : 0u), 0};
    const i128 below = x - node(lo), above = node(lo + 1) - x;  // strictly between two nodes
    const size_t j = above < below ? lo + 1 : lo;               // equal distance: the smaller magnitude
    unsigned fl = NX | (j == 0 ? UF : 0u);
    return {uint32_t(j) | (neg ? sign : 0u), fl};
}

int main() {
    const Format qu_formats[] = {Format::MF4_Q, Format::MF4_U, Format::MF6_Q, Format::MF6_U, Format::MF8_Q, Format::MF8_U, Format::MF16_Q, Format::MF16_U};

    // 1. decoding: strictly increasing magnitudes, sign symmetry, closed-form Kmax, encode(decode(c)) = c through FP32
    for (Format f : qu_formats) {
        const auto N = nodes_of(f); const uint32_t sign = 1u << (bits_of(f) - 1);
        CHECK(N[0] == 0, "%s zero", name(f));
        for (size_t m = 1; m < N.size(); ++m) CHECK(N[m] > N[m - 1], "%s not increasing at %zu", name(f), m);
        for (uint32_t m = 0; m < sign; ++m) CHECK(decode(f, m | sign).i == -decode(f, m).i && decode(f, m | sign).neg, "%s sign %u", name(f), m);
        CHECK(N.back() == qu(f).kmax, "%s kmax", name(f));
        // closed form: K(m+1) - K(m) = D[G]
        const QU& q = qu(f); const uint32_t R = 1u << q.logR;
        for (uint32_t m = 0; m + 1 < sign; ++m) CHECK(N[m + 1] - N[m] == q.D[m / R], "%s step at %u", name(f), m);
        for (uint32_t u = 0; u < (sign << 1); ++u) {                // code -> FP32 -> code
            const Value v = decode(f, u);
            const double x = double(v.i) * std::ldexp(1.0, -lattice_h(f));
            float fl = float(x); uint32_t b32; std::memcpy(&b32, &fl, 4);
            if (std::fabs(x) > 16777216.0) continue;                 // not exactly representable in binary32
            const Result r = convert(b32, Source::FP32, f, 0);
            CHECK(r.code == u || (v.i == 0 && (r.code & (sign - 1)) == 0), "%s fp32 round trip code %u -> %x", name(f), u, r.code);
        }
    }
    puts("decode done");

    // 2. every FP16 word and a range of BF16 words into every Q/U format, against the oracle
    for (Format f : qu_formats) {
        const auto N = nodes_of(f);
        for (int sc : {0, -3, 5, 20}) {
            for (Source s : {Source::FP16, Source::BF16}) for (uint32_t u = 0; u < 65536; ++u) {
                const Input in = split(u, s);
                if (in.kind != Finite) continue;
                if (s == Source::BF16 && std::abs(in.q - (sc - lattice_h(f))) > 70) continue;  // exponent spread beyond the 128-bit oracle
                const Expect e = oracle_round(f, N, i128(in.m), in.q, in.neg, sc);
                const Result r = convert(u, s, f, sc);
                CHECK(r.code == e.code && r.flags == e.flags, "%s cvt %s %04x sc %d: code %x/%x flags %u/%u", name(f), s == Source::FP16 ? "FP16" : "BF16", u, sc, r.code, e.code, r.flags, e.flags);
            }
        }
    }
    puts("convert done");

    // 3. back to FP16 / BF16: exact when representable, monotone, symmetric
    for (Format f : qu_formats) for (Source s : {Source::FP16, Source::BF16}) {
        const uint32_t sign = 1u << (bits_of(f) - 1); uint64_t last = 0;
        for (uint32_t m = 0; m < sign; ++m) {
            const Result a = convert(m, f, s, 0), b = convert(m | sign, f, s, 0);
            CHECK(a.flags == b.flags && (b.code == (a.code | 0x8000u)), "%s back sign %u", name(f), m);
            CHECK(uint64_t(a.code) >= last, "%s back monotone %u", name(f), m); last = a.code;
            if (!a.flags) {                                         // exact: converting the FP value again gives the same code
                const Result c = convert(a.code, s, f, 0);
                CHECK(c.code == m && c.flags == 0, "%s FP round trip %u", name(f), m);
            }
        }
    }
    puts("back done");

    // 4. special inputs
    {
        const Format f = Format::MF8_Q;
        CHECK(convert(0x8000, Source::FP16, f).code == 128 && !convert(0x8000, Source::FP16, f).flags, "-0 is kept");
        CHECK(convert(0x7c00, Source::FP16, f).flags == OF && convert(0x7c00, Source::FP16, f).code == 127, "+Inf saturates (OF)");
        CHECK(convert(0xfc00, Source::FP16, f).flags == OF && convert(0xfc00, Source::FP16, f).code == 255, "-Inf saturates (OF)");
        CHECK(convert(0x7e00, Source::FP16, f).code == 0 && convert(0x7e00, Source::FP16, f).flags == NV, "NaN -> +0 and NV");
        Tensor one(1, 1, f); one.set(0, 0x30);                       // some positive node
        Tensor nz(1, 1, f); nz.set(0, 128);
        CHECK(ref::gemm(nz, one).get(0) == 128, "-0 * x = -0");
        CHECK(ref::gemm(nz, nz).get(0) == 0, "(-0) * (-0) = +0 (XOR of the signs)");
    }
    puts("special done");

    // 5. reference GEMM against exact 128-bit evaluation (alpha, beta, C, tensor exponents, mixed formats, widths up to 8 bits)
    {
        std::mt19937 g(1729); size_t checks = 0;
        const Format narrow[] = {Format::MF4_Q, Format::MF4_U, Format::MF6_Q, Format::MF6_U, Format::MF8_Q, Format::MF8_U};
        for (int trial = 0; trial < 6000; ++trial) {
            const Format fa = narrow[g() % 6], fb = narrow[g() % 6], fc = narrow[g() % 6], fo = narrow[g() % 6];
            const size_t M = 1 + g() % 5, N = 1 + g() % 5, K = g() % 30;
            const int sa = int(g() % 13) - 6, sb = int(g() % 13) - 6, sc = int(g() % 13) - 6, so = int(g() % 13) - 6;
            Tensor A(M, K, fa, sa), B(N, K, fb, sb), C(M, N, fc, sc);
            auto fill = [&](Tensor& t) { for (size_t i = 0; i < t.size(); ++i) t.set(i, g() % (1u << bits_of(t.format()))); };
            fill(A); fill(B); fill(C);
            const int am = int(g() % 7) - 3, bm = int(g() % 5) - 2, aq = int(g() % 7) - 3, bq = int(g() % 7) - 3;
            Options o; o.out = fo; o.scale = so; o.alpha = Scalar(am, aq); o.beta = Scalar(bm, bq);
            const bool useC = trial % 2;
            const Tensor y = ref::gemm(A, B, o, useC ? &C : nullptr);
            const auto No = nodes_of(fo);
            for (size_t i = 0; i < M; ++i) for (size_t j = 0; j < N; ++j) {
                i128 dot = 0;
                for (size_t k = 0; k < K; ++k) dot += i128(decode(fa, A.get(i, k)).i) * decode(fb, B.get(j, k)).i;
                const int ed = (sa - lattice_h(fa)) + (sb - lattice_h(fb)) + aq;       // exponent of alpha*dot
                const int ec = sc - lattice_h(fc) + bq;
                const i128 cc = useC ? i128(decode(fc, C.get(i, j)).i) * bm : 0;
                const int e0 = std::min(ed, useC ? ec : ed);
                i128 x = shl(dot * am, ed - e0) + (useC ? shl(cc, ec - e0) : i128(0));
                const bool neg = x < 0; if (neg) x = -x;
                const Expect e = oracle_round(fo, No, x, e0, neg, so);
                const uint32_t got = y.get(i, j), sign = 1u << (bits_of(fo) - 1);
                const bool zero_exp = x == 0;
                CHECK(zero_exp ? (got & (sign - 1)) == 0 : got == e.code, "gemm trial %d (%zu,%zu): code %x expected %x", trial, i, j, got, e.code);
                if (!zero_exp) { /* flags are per tensor: the union must contain this element's flags */ CHECK((y.flags & e.flags) == e.flags, "gemm flags trial %d", trial); }
                ++checks;
            }
        }
        printf("gemm: %zu outputs checked against the exact 128-bit evaluation\n", checks);
    }
    printf("%s (%d failures)\n", fails ? "FAILED" : "OK", fails);
    return fails != 0;
}
