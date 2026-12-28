// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ivan K. (Simple Rose)
// The MF16-U rounding of the BSMF kernels (bsmf/mf16.hpp, round_mf16) against the encoder of the MF library (mf.hpp):
// same nodes, same ties toward the smaller magnitude, same saturation. Build: g++ -O2 -std=c++17 -march=native t_mf16_consistency.cpp
#include <cstdio>
#include <random>
#include "../mf.hpp"
#include "../bsmf/mf16.hpp"

using u128 = unsigned __int128;
static long cases = 0, fails = 0;
// Nearest MF16-U node to (-1)^neg * mag * 2^E, in units of the lattice integer of MF16-U, by the library encoder.
static uint16_t lib_code(u128 mag, bool neg, int E) {
    return uint16_t(mf::encode_key(mf::Format::MF16_U, mf::make_key(mag, E + 1), neg).code);
}
static void check(u128 mag, bool neg, int E) {
    const bsmf::i128 num = neg ? -bsmf::i128(mag) : bsmf::i128(mag);
    const uint16_t a = bsmf::round_mf16(num, E), b = lib_code(mag, neg, E);
    ++cases;
    const bool zero = (a & 0x7FFF) == 0 && (b & 0x7FFF) == 0;              // the sign of a zero result is not part of this check
    if (!(zero || a == b)) { if (++fails < 20) std::printf("FAIL mag=%llu.%llu neg=%d E=%d: bsmf %04x library %04x\n", (unsigned long long)(mag >> 64), (unsigned long long)mag, int(neg), E, a, b); }
}
int main() {
    std::mt19937_64 g(2026);
    constexpr uint32_t knee = 17408, top = 32767;
    auto K = [&](uint32_t m) { return m <= knee ? m : 2 * m - knee; };
    // 1. random magnitudes of every bit length, every exponent that matters
    for (int rep = 0; rep < 400000; ++rep) {
        const int len = 1 + int(g() % 100);
        u128 mag = (u128(g()) << 64 | g()) >> (128 - len);
        check(mag, g() & 1, int(g() % 170) - 130);
    }
    // 2. exact midpoints between neighbouring nodes (ties) and the values one unit either side, at several scales
    for (uint32_t m = 0; m < top; ++m) {
        const uint32_t k0 = K(m), k1 = K(m + 1);                              // k1 - k0 is 1 below the knee and 2 above it
        for (int t = 0; t < 3; ++t) {
            const int sh = t == 0 ? 0 : int(g() % 40);
            const u128 mid2 = u128(k0 + k1);        // twice the midpoint
            for (int d : {-1, 0, 1}) for (bool neg : {false, true}) check(((mid2 + d) << sh), neg, -1 - sh);
        }
    }
    // 3. saturation and the exponents at the ends
    for (int E : {-130, -60, -20, 0, 1, 10, 40}) for (int len : {1, 16, 17, 31, 32, 33, 63, 64, 65, 100}) for (bool neg : {false, true}) check(u128(1) << (len - 1), neg, E);
    std::printf("MF16-U rounding, bsmf against the library: %ld cases, %s (%ld failures)\n", cases, fails ? "FAILED" : "OK", fails);
    return fails != 0;
}
