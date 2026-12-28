// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ivan K. (Simple Rose)
// BSMF | output stage: the exact accumulator rounded once to an MF16-U code, and the activation format.
// Activations are MF8 (profile U, K = m + max(0, m - 72), h = 5) with a power-of-two tensor scale 2^kx and, for MF8-A, a scale byte mu 2^x per block J of 32 values; a static
// tensor is the case of equal bytes. The result of a dot product of a BSMF row and an activation row is  acc Q t / 256 2^(kx - 5),  with the exact integer
// acc = sum_J mu_J 2^x_J sum_{j in J} T[kappa_j] d_j  (a static tensor: one J, mu = 8, x = 0, kx lowered by 3);
// it is rounded once to the nearest node of MF16-U (K = m + max(0, m - 17408), h = 13) times a static output scale 2^ko, ties toward the smaller magnitude.
// With t = mt 2^e (mt the 24-bit significand of the float32), the output index is the nearest node of  acc Q mt 2^E,  E = e + kx - ko  (the h of MF8 and MF16 cancel the 2^-8).
// MF16-A: the same codes with a scale byte per block of 32 outputs (consecutive output features of one token, absent elements of the last block are zero). A block of
// N_j = acc_j Q_j mt (exact, 128 bit; N_j 2^E is the position on the static lattice) has the scale s = mu 2^x (mu = 8..15, x = 0..15, byte 8 x + i, mu = 8 + i), the smallest one with
// s Kmax / 8 >= max_j |N_j| 2^E (Kmax = 48126 = K16 of the top node; if even mu = 15, x = 15 is too small the byte is 127 and the elements saturate; an all-zero block has byte 0), and the element
// codes are the nearest nodes of N_j 2^(E - x + 3) / mu. The value of a code is (+/-) K16(m) s 2^(ko - 16): byte 0 (s = 8) is the static format.
#ifndef BSMF_MF16_HPP
#define BSMF_MF16_HPP
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#if !defined(__SIZEOF_INT128__)
#error "BSMF requires a compiler with 128-bit integer support"
#endif
#ifdef __CUDACC__
#define BSMF_HD __host__ __device__ __forceinline__
#else
#define BSMF_HD inline
#endif
namespace bsmf {
using i128 = __int128;
using u128 = unsigned __int128;
// The 128-bit value of two's complement halves (the shift is unsigned).
BSMF_HD i128 join128(int64_t hi, uint64_t lo) { return i128((u128(uint64_t(hi)) << 64) | lo); }
constexpr uint32_t kMf16Knee = 17408, kMf16Top = 32767;                     // m0 = 2^14 + 1024, largest magnitude index of MF16-U

BSMF_HD int bit_length(u128 n) {
    const uint64_t hi = uint64_t(n >> 64), lo = uint64_t(n);
#ifdef __CUDA_ARCH__
    return hi ? 128 - __clzll((long long)hi) : (lo ? 64 - __clzll((long long)lo) : 0);
#else
    return hi ? 128 - __builtin_clzll(hi) : (lo ? 64 - __builtin_clzll(lo) : 0);
#endif
}
// Nearest integer of n 2^-s (s may be negative), ties toward zero; results above 2^40 are returned as 2^40. Works on the two 64-bit halves of n.
BSMF_HD uint64_t rshift_nearest(u128 n, int s) {
    constexpr uint64_t cap = uint64_t(1) << 40;
    const uint64_t hi = uint64_t(n >> 64), lo = uint64_t(n);
    if (!(hi | lo)) return 0;
    if (s <= 0) return (bit_length(n) - s > 40) ? cap : uint64_t(n << (-s));
    uint64_t q, up;
    if (s < 64) {                                                            // q = n >> s, remainder in the low s bits of lo
        if ((s > 0) && (hi >> s)) return cap;
        q = (hi << (64 - s)) | (lo >> s);
        const uint64_t rem = lo & ((uint64_t(1) << s) - 1), half = uint64_t(1) << (s - 1);
        up = rem > half;
    } else if (s < 128) {
        const int t = s - 64; q = hi >> t;
        if (t == 0) up = lo > (uint64_t(1) << 63);
        else { const uint64_t rh = hi & ((uint64_t(1) << t) - 1), hh = uint64_t(1) << (t - 1); up = rh > hh || (rh == hh && lo != 0); }
    } else return 0;                                                         // n < 2^127: below one half
    q += up;
    return q > cap ? cap : q;
}
// MF16-U code (sign in bit 15) of the nearest node to num 2^E; zero gives code 0.
BSMF_HD uint16_t round_mf16(i128 num, int E) {
    const uint32_t sign = num < 0 ? 0x8000u : 0u; const u128 n = num < 0 ? u128(0) - u128(num) : u128(num);
    uint64_t m = rshift_nearest(n, -E);                                      // nodes are the integers up to the knee ...
    if (m > kMf16Knee) m = rshift_nearest(n, 1 - E) + kMf16Knee / 2;         // ... and the even integers above it
    if (m > kMf16Top) m = kMf16Top;
    return m ? uint16_t(m | sign) : uint16_t(0);
}
// ---------------------------------------------------------------- MF16-A: scale byte of a block and the element codes (integers only)
constexpr uint32_t kMf16Kmax = 48126;                                       // K16(kMf16Top) = 32767 + (32767 - 17408)
constexpr uint64_t kMf16aTop = uint64_t(kMf16Kmax) * 15;                    // s Kmax of the largest scale (mu = 15), in units of 2^x
// Smallest scale byte c = 8 x + i (s = (8 + i) 2^x) with s Kmax >= P 2^(e3 - 3), P = max |N_j| the exact magnitude and e3 = E + 3 (P 2^e3 <= (8 + i) Kmax 2^x);
// 0 for P = 0 and for every P below the first scale, 127 when even the largest scale is too small. c is monotone in P, so the byte of a block is the maximum of the bytes of its elements.
// With C = ceil(P 2^e3) the condition is C <= (8 + i) Kmax 2^x (the right side is an integer): x is the smallest exponent with C <= 15 Kmax 2^x, i the smallest mantissa
// index with (8 + i) Kmax >= ceil(C / 2^x).
// Mutation switches of the tests (Makefile, target mutate-bsmf): BSMF_MUTATE_A_GT and BSMF_MUTATE_A_MU below, BSMF_MUTATE_D16 in cuda/bsmf_kernels.cuh.
BSMF_HD uint32_t mf16a_need(u128 P, int e3) {
    if (P == 0) return 0;
    const int L = bit_length(P);
    if (L - 1 + e3 >= 35) return 127;                                       // P 2^e3 >= 2^35 > 15 Kmax 2^15
    uint64_t C;
    if (e3 >= 0) C = uint64_t(P) << e3;                                     // P < 2^(35 - e3)
    else if (e3 <= -128) C = 1;
    else { const int s = -e3; C = uint64_t(P >> s) + (((P << (128 - s)) != 0) ? 1u : 0u); }
    const int lc = bit_length(C);                                           // 1 .. 35
    int x = lc > 20 ? lc - 20 : 0;                                          // 15 Kmax < 2^20: x - 1 is too small, x + 1 is enough
#ifdef BSMF_MUTATE_A_GT                                                     // test build: strict comparison at the boundary
    if (C >= (kMf16aTop << x)) ++x;
#else
    if (C > (kMf16aTop << x)) ++x;
#endif
    if (x > 15) return 127;
    const uint32_t q = uint32_t((C + ((uint64_t(1) << x) - 1)) >> x);       // <= 15 Kmax
#ifdef BSMF_MUTATE_A_MU                                                     // test build: the mantissa rounded down
    const uint32_t k = q / kMf16Kmax;
#else
    const uint32_t k = (q + kMf16Kmax - 1) / kMf16Kmax;                     // 1 .. 15
#endif
    return 8u * uint32_t(x) + (k > 8 ? k - 8 : 0u);
}
// Nearest integer of n 2^-s / mu (mu = 8..15), ties toward zero; 2^40 for results of 2^21 / 15 and above. With a = floor(n 2^-s) = q mu + r1 and the low s bits `low` of n,
// the fraction of the quotient is (r1 + low 2^-s) / mu, above one half iff t = 2 r1 - mu is positive, or zero with low != 0, or -1 with low above 2^(s-1) (t <= -2 never).
BSMF_HD uint64_t rdiv_nearest(u128 n, int s, uint32_t mu) {
    constexpr uint64_t cap = uint64_t(1) << 40, lim = uint64_t(1) << 21;
    if (n == 0) return 0;
    uint64_t a; u128 low = 0;
    if (s <= 0) { if (bit_length(n) - s > 21) return cap; a = uint64_t(n << (-s)); }
    else if (s >= 128) return 0;                                            // n < 2^127: below 1/16
    else { const u128 h = n >> s; if (h >= lim) return cap; a = uint64_t(h); low = n & ((u128(1) << s) - 1); }
    const uint32_t a32 = uint32_t(a), mg = ((uint32_t(1) << 25) + mu - 1) / mu;     // a < 2^21: floor(a mg 2^-25) = floor(a / mu) as mg mu - 2^25 < mu
    const uint32_t q = uint32_t((uint64_t(a32) * mg) >> 25), r1 = a32 - q * mu;
    const int t = 2 * int(r1) - int(mu);
    const bool up = t > 0 || (t == 0 && low != 0) || (t == -1 && s > 0 && low > (u128(1) << (s - 1)));
    return uint64_t(q) + (up ? 1u : 0u);
}
// MF16-U code (sign in bit 15) of the nearest node to num 2^E / mu, mu = 8..15 (ties toward the smaller magnitude, saturating): round_mf16 with an exact division.
BSMF_HD uint16_t round_mf16_div(i128 num, int E, uint32_t mu) {
    const uint32_t sign = num < 0 ? 0x8000u : 0u; const u128 n = num < 0 ? u128(0) - u128(num) : u128(num);
    uint64_t m = rdiv_nearest(n, -E, mu);
    if (m > kMf16Knee) m = rdiv_nearest(n, 1 - E, mu) + kMf16Knee / 2;
    if (m > kMf16Top) m = kMf16Top;
    return m ? uint16_t(m | sign) : uint16_t(0);
}
// Element code of N_j = num under the scale byte c of its block (E: of the tensor scales).
BSMF_HD uint16_t mf16a_code(i128 num, int E, uint32_t c) { return round_mf16_div(num, E - int(c >> 3) + 3, 8u + (c & 7u)); }
// Strides of the MF16-A output Y[n][m] (n tokens, M output features): codes of a token start every ystride uint16 (16-byte rows), scale bytes of a token every sstride bytes (16-byte rows).
constexpr size_t mf16a_ystride(size_t M) { return (M * 2 + 15) / 16 * 8; }
constexpr size_t mf16a_sstride(size_t M) { return ((M + 31) / 32 + 15) / 16 * 16; }

// Destination of a result: the exact 128-bit value acc Q (debug and tests, M x N: index m N + n) and / or the MF16 code with (mt, E) of the tensor scales. With `scale` set the codes
// are MF16-A: Y[n][m] at code[n ystride + m] (positions m .. ystride of the last block are written as zero) and the scale byte of block m / 32 of token n at scale[n sstride + m / 32].
struct Out {
    i128* exact = nullptr; uint16_t* code = nullptr; int64_t mt = 0; int E = 0;
    uint8_t* scale = nullptr; size_t ystride = 0, sstride = 0;
    BSMF_HD void put(size_t idx, int64_t acc, int64_t qa) const {
        const i128 v = i128(acc) * i128(qa);
        if (exact) exact[idx] = v;
        if (code && !scale) code[idx] = round_mf16(v * i128(mt), E);
    }
};
// MF16-A encoding of M x N exact values num_j = acc Q mt (index m N + n) into the layout of Out (reference; the kernels fuse the same rule into their epilogues).
inline void mf16a_encode(const i128* num, size_t M, size_t N, int E, const Out& out) {
    const size_t ys = out.ystride, ss = out.sstride;
    for (size_t n = 0; n < N; ++n) {
        for (size_t b = 0; b * 32 < M; ++b) {
            u128 P = 0;
            for (size_t m = b * 32; m < std::min(M, b * 32 + 32); ++m) { const i128 v = num[m * N + n]; const u128 a = v < 0 ? u128(0) - u128(v) : u128(v); if (a > P) P = a; }
            const uint32_t c = mf16a_need(P, E + 3);
            out.scale[n * ss + b] = uint8_t(c);
            for (size_t m = b * 32; m < std::min(M, b * 32 + 32); ++m) out.code[n * ys + m] = mf16a_code(num[m * N + n], E, c);
        }
        for (size_t m = M; m < ys; ++m) out.code[n * ys + m] = 0;
        for (size_t b = (M + 31) / 32; b < ss; ++b) out.scale[n * ss + b] = 0;
    }
}
// Scales of a dot product: tensor scale t of the weights (float32), activation scale 2^kx, output scale 2^ko.
inline void mf16_scales(float t, int kx, int ko, int64_t& mt, int& E) {
    int ex; const float f = std::frexp(std::fabs(t), &ex);
    mt = int64_t(std::ldexp(double(f), 24)) * (t < 0 ? -1 : 1); E = ex - 24 + kx - ko;
}
} // namespace bsmf
#endif // BSMF_MF16_HPP
