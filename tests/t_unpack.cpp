// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ivan K. (Simple Rose)
// SIMD unpacking against the scalar one: every code, every block alignment.
#include <cstdio>
#include <random>
#include "../quant.hpp"
using namespace mf;
int main() {
    std::mt19937 g(3); int fails = 0;
    for (Format f : {Format::MF4_Q, Format::MF4_U, Format::MF6_Q, Format::MF6_U, Format::MF8_Q, Format::MF8_U}) {
        const int w = bits_of(f);
        for (size_t n : {size_t(32), size_t(64), size_t(96), size_t(4096), size_t(4096 + 8), size_t(4096 + 4)}) {
            Tensor t(1, n, f);
            for (int rep = 0; rep < 40; ++rep) {
                for (size_t i = 0; i < n; ++i) t.set(i, (rep < 2 ? (i + rep * 31) : g()) % (1u << w));
                std::vector<int16_t> a(n), b(n);
                unpack_i16_scalar(f, t.data(), n, a.data());
                unpack_i16(f, t.data(), n, b.data());
                for (size_t i = 0; i < n; ++i) if (a[i] != b[i]) { if (++fails < 10) printf("FAIL %s n=%zu i=%zu %d %d\n", name(f), n, i, a[i], b[i]); }
            }
        }
        if (is_i8(f)) for (size_t n : {size_t(32), size_t(96), size_t(4096), size_t(4096 + 8)}) {
            Tensor t(1, n, f);
            for (size_t i = 0; i < n; ++i) t.set(i, g() % (1u << w));
            std::vector<int16_t> a(n); std::vector<int8_t> b(n);
            unpack_i16_scalar(f, t.data(), n, a.data()); unpack_i8(f, t.data(), n, b.data());
            for (size_t i = 0; i < n; ++i) if (a[i] != b[i]) { if (++fails < 10) printf("FAIL i8 %s n=%zu i=%zu\n", name(f), n, i); }
        }
        // every code in every position of a 32-group
        for (uint32_t c = 0; c < (1u << w); ++c) for (size_t pos = 0; pos < 32; ++pos) {
            Tensor t(1, 32, f);
            for (size_t i = 0; i < 32; ++i) t.set(i, i == pos ? c : (c ^ 0x15) % (1u << w));
            int16_t a[32], b[32];
            unpack_i16_scalar(f, t.data(), 32, a); unpack_i16(f, t.data(), 32, b);
            for (int i = 0; i < 32; ++i) if (a[i] != b[i]) { if (++fails < 10) printf("FAIL code %s c=%u pos=%zu i=%d\n", name(f), c, pos, i); }
        }
    }
    // every element count: exactly n elements are written and, in the scalar path, exactly ceil(n W / 8) bytes are read (the buffer has no slack)
    size_t tails = 0;
    for (Format f : {Format::MF4_Q, Format::MF4_U, Format::MF6_Q, Format::MF6_U, Format::MF8_Q, Format::MF8_U}) {
        const int w = bits_of(f);
        for (size_t n = 1; n <= 70; ++n) {
            Tensor t(1, n, f);
            for (size_t i = 0; i < n; ++i) t.set(i, g() % (1u << w));
            std::vector<uint8_t> src(t.data(), t.data() + (n * size_t(w) + 7) / 8);
            std::vector<int16_t> a(n + 1, 0x1234), b(n + 1, 0x1234);
            unpack_i16_scalar(f, src.data(), n, a.data());
            unpack_i16(f, t.data(), n, b.data());
            if (a[n] != 0x1234 || b[n] != 0x1234) { if (++fails < 10) printf("FAIL write past n %s n=%zu\n", name(f), n); }
            for (size_t i = 0; i < n; ++i) if (a[i] != qu_dec(qu(f), t.get(i)) || b[i] != a[i]) { if (++fails < 10) printf("FAIL tail %s n=%zu i=%zu\n", name(f), n, i); }
            if (is_i8(f)) {
                std::vector<int8_t> c(n + 1, 0x55);
                unpack_i8(f, t.data(), n, c.data());
                if (c[n] != 0x55) { if (++fails < 10) printf("FAIL i8 write past n %s n=%zu\n", name(f), n); }
                for (size_t i = 0; i < n; ++i) if (c[i] != a[i]) { if (++fails < 10) printf("FAIL i8 tail %s n=%zu i=%zu\n", name(f), n, i); }
            }
            ++tails;
        }
    }
    bool threw = false; try { int16_t d[32]; uint8_t s[64] = {}; unpack_i16_scalar(Format::MF16_Q, s, 32, d); } catch (const std::invalid_argument&) { threw = true; }
    if (!threw) { ++fails; printf("FAIL unpack_i16_scalar accepts MF16\n"); }
    printf("%s (%d), %zu element counts\n", fails ? "FAILED" : "OK", fails, tails);
    return fails != 0;
}
