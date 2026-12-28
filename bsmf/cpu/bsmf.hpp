// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ivan K. (Simple Rose)
// BSMF | block-scaled MF weights times MF activations: view of the byte layout, exact integer dot products, GEMV / GEMM on the CPU.
// C++17, GCC / Clang with __int128. OpenMP optional (-fopenmp), AVX2 via -march=native.
//
// A weight tensor is rows x cols values of width w in {4, 6, 8}; the value of element k of block j in row i is
//   (+/-) K[m] * T[kappa_ij] * Q[rho_i] * t / 256,
// with K[m] the MF lattice integer, T[] the 16-entry integer table of the tensor (its range is a header byte), Q[] a 256-entry integer lattice and t a float32.
// Activations are MF8 (ActView): static (one power-of-two scale 2^kx per tensor) or MF8-A (a scale byte per block of 32 activations, s = mu 2^x). The dot product
// of a weight row and an activation row is exact:
//   acc = sum_J mu_J 2^x_J sum_{j in J} T[kappa_j] d_j,   d_j = sum_k (+/-K_w)(+/-K_x)     (int64; static: one J, mu 2^x = 1)
//   result = Q[rho] * acc * 2^(kx - 5) t / 256                                              (acc Q exact in int128),
// rounded once to an MF16 code (round_mf16 in mf16.hpp), to MF16-A (a scale byte per block of 32 outputs, found in the epilogue of the tile that holds the block) or kept as the exact integer acc Q.
// The layout is documented in the paper (header, row codes, relative codes, elements; every region 16-byte aligned).
#ifndef BSMF_HPP
#define BSMF_HPP
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include "../mf16.hpp"

namespace bsmf {
constexpr size_t align16(size_t x) { return (x + 15) / 16 * 16; }
// Longest row (cols) of a tensor: every int64 sum of a dot product stays below 2^62 (the bound of the kernels is about 2^23 columns).
constexpr size_t kMaxCols = size_t(1) << 22;

// ---------------------------------------------------------------- tables
// Element lattice integer of magnitude index m (profile U): K = m + max(0, m - m0), m0 = 2^(w-2) + R, R = 2, 4, 8.
constexpr int kR(int w) { return w == 4 ? 2 : w == 6 ? 4 : 8; }
constexpr int32_t element_k(int w, uint32_t m) {
    const uint32_t m0 = (1u << (w - 2)) + uint32_t(kR(w));
    return int32_t(m + (m > m0 ? m - m0 : 0));
}
// Relative block code: T[k] = round(256 * 2^(-q k / 60)), k = 0..15, a range of q / 4 octaves; q = 1..32 is a byte of the header, one per tensor. T[0] = 256 and T[15] >= 1
// for every q, and no value lies within 0.002 of a rounding boundary, so the computation in double gives the same table everywhere.
constexpr int kQMin = 1, kQMax = 32;
inline void rel_table(int q, int32_t* T) { for (int k = 0; k < 16; ++k) T[k] = int32_t(std::lround(256.0 * std::exp2(-double(q * k) / 60.0))); }
// Row scale lattice: 32 ranges of 8, step 2^floor(max(0, g-1) / 2): the first three ranges have step 1, then the step doubles every two ranges.
struct Lattice {
    int64_t q[256];
    constexpr Lattice() : q() {
        int64_t a = 0;
        for (int g = 0; g < 32; ++g) {
            const int64_t d = int64_t(1) << (g > 1 ? (g - 1) / 2 : 0);
            for (int j = 0; j < 8; ++j) q[g * 8 + j] = a + j * d;
            a += 8 * d;
        }
    }
};
inline constexpr Lattice kQ{};

// ---------------------------------------------------------------- view
struct View {
    int w = 0, b = 0;
    size_t rows = 0, cols = 0;
    float t = 1;
    const uint8_t* rowcode = nullptr;   // rows bytes
    const uint8_t* relcode = nullptr;   // per row ceil(cols/b) nibbles, low nibble first
    const uint8_t* elem = nullptr;      // per row cols*w bits, dense little endian
    size_t rel_stride = 0, el_stride = 0;
    int q = 0; int32_t T[16] = {};      // range of the relative code (q / 4 octaves) and its table
    size_t nblk() const { return cols / size_t(b); }
};
inline View parse(const uint8_t* d, size_t size) {
    if (size < 32 || std::memcmp(d, "BSMF", 4) != 0) throw std::invalid_argument("not a BSMF tensor");
    View v; uint32_t rows, cols;
    v.w = d[4]; v.b = d[5]; v.q = d[6];
    std::memcpy(&rows, d + 8, 4); std::memcpy(&cols, d + 12, 4); std::memcpy(&v.t, d + 16, 4);
    v.rows = rows; v.cols = cols;
    if ((v.w != 4 && v.w != 6 && v.w != 8) || v.b <= 0 || cols % size_t(v.b) || v.q < kQMin || v.q > kQMax || !std::isfinite(v.t)) throw std::invalid_argument("bad BSMF header");
    rel_table(v.q, v.T);
    size_t off = align16(20);
    v.rowcode = d + off;
    if (__builtin_add_overflow(off, align16(v.rows), &off)) throw std::invalid_argument("BSMF tensor truncated");
    v.rel_stride = align16((v.nblk() + 1) / 2);
    v.el_stride = align16((v.cols * size_t(v.w) + 7) / 8);
    size_t rel_bytes, el_bytes, end;                              // the sizes come from the header: no wrap-around
    if (__builtin_mul_overflow(v.rel_stride, v.rows, &rel_bytes) || __builtin_mul_overflow(v.el_stride, v.rows, &el_bytes) ||
        __builtin_add_overflow(off, rel_bytes, &end) || __builtin_add_overflow(end, el_bytes, &end) || end > size) throw std::invalid_argument("BSMF tensor truncated");
    if (v.cols > kMaxCols) throw std::invalid_argument("BSMF row longer than 2^22 elements");
    v.relcode = d + off; off += rel_bytes;
    v.elem = d + off;
    return v;
}

// Activations: MF8 codes (sign in bit 7) with a per-tensor exponent kx and, optionally, a scale byte per block of 32 (MF8-A: value (+/-) K mu 2^x 2^(kx - 5)).
// Layout: 16-byte header ('MFAC', w = 8 (u8), layout (u8: 0 static, 1 MF8-A), kx (i16), rows u32, cols u32), rows of cols bytes (stride padded to 16 bytes),
// and for MF8-A rows of ceil(cols / 32) scale bytes (stride padded to 16 bytes): byte = 8 x + i, mu = 8 + i (i = 0..7), x = 0..15, bit 7 zero.
struct ActView {
    int w = 8, kx = 0; size_t rows = 0, cols = 0; const uint8_t* codes = nullptr; size_t stride = 0;
    const uint8_t* scale = nullptr; size_t sstride = 0;          // null: static
};
constexpr uint32_t mf8a_mm(uint8_t c) { return uint32_t(8 + (c & 7)) << ((c >> 3) & 15); }       // mu 2^x of a scale byte (< 2^19)
inline ActView parse_act(const uint8_t* d, size_t size) {
    if (size < 16 || std::memcmp(d, "MFAC", 4) != 0) throw std::invalid_argument("not an activation tensor");
    ActView v; uint32_t rows, cols; int16_t kx;
    v.w = d[4]; std::memcpy(&kx, d + 6, 2); std::memcpy(&rows, d + 8, 4); std::memcpy(&cols, d + 12, 4);
    v.kx = kx; v.rows = rows; v.cols = cols; v.stride = align16(v.cols);
    if (v.w != 8 || d[5] > 1) throw std::invalid_argument("activations are MF8");
    size_t code_bytes, scale_bytes = 0, need = 0;                   // the sizes come from the header: no wrap-around
    bool trunc = __builtin_mul_overflow(v.stride, v.rows, &code_bytes) || __builtin_add_overflow(size_t(16), code_bytes, &need);
    if (d[5] == 1) {
        if (v.cols % 32) throw std::invalid_argument("MF8-A needs cols % 32 == 0");
        v.sstride = align16(v.cols / 32);
        trunc = trunc || __builtin_mul_overflow(v.sstride, v.rows, &scale_bytes) || __builtin_add_overflow(need, scale_bytes, &need);
    }
    if (trunc || need > size) throw std::invalid_argument("activation tensor truncated");
    if (v.cols > kMaxCols) throw std::invalid_argument("activation row longer than 2^22 elements");
    v.codes = d + 16; if (d[5] == 1) v.scale = d + 16 + code_bytes;
    return v;
}

// ---------------------------------------------------------------- decoding
// Signed lattice integer of every code of width w.
struct Lut { int16_t v[256]; };
inline Lut make_lut(int w) {
    Lut l{}; const uint32_t sign = 1u << (w - 1), mask = sign - 1;
    for (uint32_t c = 0; c < (1u << w); ++c) { const int16_t k = int16_t(element_k(w, c & mask)); l.v[c] = (c & sign) ? int16_t(-k) : k; }
    return l;
}
// Signed lattice integers of one row (cols values) into int16.
inline void decode_row(const View& v, size_t r, int16_t* out, const Lut& lut) {
    const uint8_t* p = v.elem + r * v.el_stride;
    if (v.w == 4) {
        size_t i = 0;
#if defined(__AVX2__)
        alignas(16) int8_t t8[16];
        for (int c = 0; c < 16; ++c) t8[c] = int8_t(lut.v[c]);
        const __m128i tab = _mm_load_si128(reinterpret_cast<const __m128i*>(t8)), m15 = _mm_set1_epi8(15);
        for (; i + 32 <= v.cols; i += 32) {                      // 16 bytes = 32 elements
            const __m128i by = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i / 2));
            const __m128i lo = _mm_shuffle_epi8(tab, _mm_and_si128(by, m15)), hi = _mm_shuffle_epi8(tab, _mm_and_si128(_mm_srli_epi16(by, 4), m15));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), _mm256_cvtepi8_epi16(_mm_unpacklo_epi8(lo, hi)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i + 16), _mm256_cvtepi8_epi16(_mm_unpackhi_epi8(lo, hi)));
        }
#endif
        for (; i < v.cols; i += 2) { const uint8_t by = p[i / 2]; out[i] = lut.v[by & 15]; if (i + 1 < v.cols) out[i + 1] = lut.v[by >> 4]; }
    } else if (v.w == 8) {
        for (size_t i = 0; i < v.cols; ++i) out[i] = lut.v[p[i]];
    } else {                                                    // 6 bit: four codes in three bytes
        for (size_t i = 0; i < v.cols; i += 4) {
            const uint32_t x = uint32_t(p[i / 4 * 3]) | uint32_t(p[i / 4 * 3 + 1]) << 8 | uint32_t(p[i / 4 * 3 + 2]) << 16;
            for (int j = 0; j < 4 && i + size_t(j) < v.cols; ++j) out[i + size_t(j)] = lut.v[(x >> (6 * j)) & 63];
        }
    }
}
inline void relcodes_row(const View& v, size_t r, uint8_t* out) {
    const uint8_t* p = v.relcode + r * v.rel_stride;
    for (size_t j = 0; j < v.nblk(); ++j) out[j] = (j & 1) ? p[j / 2] >> 4 : p[j / 2] & 15;
}

// ---------------------------------------------------------------- exact dot product of two decoded rows
// Returns sum_j T[ka_j] d_j as int64 (a: weights, x: activations, both signed lattice integers; T: the table of the tensor).
inline int64_t dot_blocks(const int16_t* a, const int16_t* x, const uint8_t* ka, size_t nblk, size_t blk, const int32_t* T) {
    int64_t acc = 0;
    for (size_t j = 0; j < nblk; ++j) {
        int32_t d = 0;
        const int16_t *p = a + j * blk, *q = x + j * blk;
#if defined(__AVX2__)
        size_t i = 0;
        if (blk >= 16) {
            __m256i s = _mm256_setzero_si256();
            for (; i + 16 <= blk; i += 16) s = _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i)), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + i))));
            __m128i h = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
            h = _mm_hadd_epi32(h, h); h = _mm_hadd_epi32(h, h); d = _mm_cvtsi128_si32(h);
        } else if (blk >= 8) {
            __m128i s = _mm_madd_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)), _mm_loadu_si128(reinterpret_cast<const __m128i*>(q)));
            s = _mm_hadd_epi32(s, s); s = _mm_hadd_epi32(s, s); d = _mm_cvtsi128_si32(s); i = 8;
        }
        for (; i < blk; ++i) d += int32_t(p[i]) * int32_t(q[i]);
#else
        for (size_t i = 0; i < blk; ++i) d += int32_t(p[i]) * int32_t(q[i]);
#endif
        acc += int64_t(d) * T[ka[j]];
    }
    return acc;
}

// Same for MF8-A activations: the weighted block sums inside an activation block J of 32 are added, multiplied by mu 2^x of the scale byte and accumulated.
inline int64_t dot_blocks_a(const int16_t* a, const int16_t* x, const uint8_t* ka, size_t nblk, size_t blk, const uint8_t* sc, const int32_t* T) {
    int64_t acc = 0, cs = 0;
    for (size_t j = 0; j < nblk; ++j) {
        int32_t d = 0;
        for (size_t i = 0; i < blk; ++i) d += int32_t(a[j * blk + i]) * int32_t(x[j * blk + i]);
        cs += int64_t(d) * T[ka[j]];
        if (((j + 1) * blk) % 32 == 0) { acc += cs * int64_t(mf8a_mm(sc[(j + 1) * blk / 32 - 1])); cs = 0; }
    }
    return acc;
}

// Reference: dot products of all rows of A (BSMF weights) with all rows of X (MF8 activations), same cols; out.put(i * N + j, acc, Q[rho_i]).
inline void gemm_ref(const View& A, const ActView& X, const Out& out0) {
    if (A.cols != X.cols) throw std::invalid_argument("operands differ in cols");
    // MF16-A: the exact values of all outputs first, then the block scales and codes by the rule of mf16.hpp (mf16a_encode)
    std::vector<i128> ex; Out o2;
    if (out0.scale) { o2.exact = (out0.exact ? out0.exact : (ex.resize(A.rows * X.rows), ex.data())); }
    const Out& out = out0.scale ? o2 : out0;
    if (X.scale && (A.cols % 32 || 32 % size_t(A.b))) throw std::invalid_argument("MF8-A needs cols % 32 == 0 and weight blocks dividing 32");
    const size_t M = A.rows, N = X.rows, K = A.cols, nb = A.nblk();
    const Lut la = make_lut(A.w), lx = make_lut(8);
    std::vector<int16_t> Xk(N * K);
    for (size_t j = 0; j < N; ++j) { const uint8_t* p = X.codes + j * X.stride; for (size_t k = 0; k < K; ++k) Xk[j * K + k] = lx.v[p[k]]; }
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        std::vector<int16_t> ak(K); std::vector<uint8_t> akap(nb);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (long long i = 0; i < (long long)M; ++i) {
            decode_row(A, size_t(i), ak.data(), la); relcodes_row(A, size_t(i), akap.data());
            const int64_t qa = kQ.q[A.rowcode[i]];
            for (size_t j = 0; j < N; ++j)
                out.put(size_t(i) * N + j, X.scale ? dot_blocks_a(ak.data(), Xk.data() + j * K, akap.data(), nb, size_t(A.b), X.scale + j * X.sstride, A.T)
                                                   : dot_blocks(ak.data(), Xk.data() + j * K, akap.data(), nb, size_t(A.b), A.T), qa);
        }
    }
    if (out0.scale) {
        const i128* e = o2.exact; std::vector<i128> num(M * N);
        for (size_t i = 0; i < num.size(); ++i) num[i] = e[i] * i128(out0.mt);
        mf16a_encode(num.data(), M, N, out0.E, out0);
    }
}
inline void gemm_exact_ref(const View& A, const ActView& X, i128* out) { Out o; o.exact = out; gemm_ref(A, X, o); }

// ---------------------------------------------------------------- fast kernels (AVX2, AVX-VNNI when available)
// Widths 4 and 6: the relative code of the block is folded into the weights, a_e' = +/-K_e * T[kappa(e)] (|a'| <= 2048 for MF4, <= 10752 for MF6), so that
//   sum_j T_j d_j = sum_e a_e' x_e
// is a plain dot product of int16 vectors with the activations' lattice integers x (|x| <= 182). vpdpwssd accumulates pairs in int32 lanes; a lane gains at most
// 2 * max|a'| * 182 = 745472 (MF4) or 3913728 (MF6) per step of 16 elements, so the lanes may gain up to FL = 2880 (MF4) or 548 (MF6) steps before they must be
// widened to int64; the kernels use FL = 2048 and 512, and the cache block KC / 16 (64 and 32 steps) never exceeds it, so a lane is widened once per cache block.
// Width 8: the weights are the raw lattice integers, a block sum d (int32, |d| <= 32 * 182^2) is weighted by T in an int32 lane product (|lane| <= 3.4e7 per
// step of 32 elements) and the lanes are widened every FL8 = 32 steps (bound 63).
// The elements of a 32-element chunk are decoded in a fixed permutation (the same for both operands), which does not change the sums.
#if defined(__AVX2__)
namespace fast {
inline __m256i dpw(__m256i acc, __m256i a, __m256i b) {
#if defined(__AVXVNNI__)
    return _mm256_dpwssd_avx_epi32(acc, a, b);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(a, b));
#endif
}
inline __m256i ld(const void* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); }
inline __m128i ld128(const void* p) { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)); }
inline int64_t hsum64(__m256i v) {
    const __m128i s = _mm_add_epi64(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    return int64_t(_mm_cvtsi128_si64(s)) + int64_t(_mm_extract_epi64(s, 1));
}
inline __m256i widen_add(__m256i acc64, __m256i v) {
    return _mm256_add_epi64(acc64, _mm256_add_epi64(_mm256_cvtepi32_epi64(_mm256_castsi256_si128(v)), _mm256_cvtepi32_epi64(_mm256_extracti128_si256(v, 1))));
}
struct TTab {                                   // the table T of a tensor, and its values for two relative codes (low nibble, high nibble) repeated over int16 lanes
    alignas(32) int16_t pair8[256][16];         // [T(lo) x 8, T(hi) x 8]
    alignas(16) int16_t pair4[256][8];          // [T(lo) x 4, T(hi) x 4]
    alignas(16) int8_t k4[16];                  // signed lattice integer of every MF4 code
    int32_t t[16];
    explicit TTab(const int32_t* T) {
        std::memcpy(t, T, sizeof(t));
        for (int c = 0; c < 256; ++c) {
            for (int i = 0; i < 16; ++i) pair8[c][i] = int16_t(t[i < 8 ? (c & 15) : (c >> 4)]);
            for (int i = 0; i < 8; ++i) pair4[c][i] = int16_t(t[i < 4 ? (c & 15) : (c >> 4)]);
        }
        for (int c = 0; c < 16; ++c) { const int k = int(element_k(4, uint32_t(c & 7))); k4[c] = int8_t((c & 8) ? -k : k); }
    }
};

// The decoders hold the profile U constants as literals: m0 = 20 (MF6) and 72 (MF8) as c20, c72.
static_assert(element_k(6, 20) == 20 && element_k(6, 21) == 22 && element_k(8, 72) == 72 && element_k(8, 73) == 74, "decoder constants");

// Folded lattice integers of chunks c0..c1 (32 elements each) of one MF4 row: 32 int16 per chunk.
template <int B>
inline void fold_w4(const TTab& T, const uint8_t* el, const uint8_t* rel, size_t c0, size_t c1, int16_t* out) {
    const __m128i tab = _mm_load_si128(reinterpret_cast<const __m128i*>(T.k4)), m15 = _mm_set1_epi8(15);
    for (size_t c = c0; c < c1; ++c, out += 32) {
        __m256i tv;
        if (B == 32) tv = _mm256_set1_epi16(int16_t(T.t[(rel[c >> 1] >> ((c & 1) << 2)) & 15]));
        else if (B == 16) tv = ld(T.pair8[rel[c]]);
        else tv = _mm256_set_m128i(ld128(T.pair4[rel[2 * c + 1]]), ld128(T.pair4[rel[2 * c]]));
        const __m128i by = ld128(el + c * 16);
        const __m128i lo = _mm_shuffle_epi8(tab, _mm_and_si128(by, m15)), hi = _mm_shuffle_epi8(tab, _mm_and_si128(_mm_srli_epi16(by, 4), m15));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), _mm256_mullo_epi16(_mm256_cvtepi8_epi16(lo), tv));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 16), _mm256_mullo_epi16(_mm256_cvtepi8_epi16(hi), tv));
    }
}
// Same for MF6: 24 bytes per chunk, four 6-bit codes per three bytes. nch: number of chunks of the row (the last one is read without overrun).
template <int B>
inline void fold_w6(const TTab& T, const uint8_t* el, const uint8_t* rel, size_t c0, size_t c1, size_t nch, int16_t* out) {
    const __m256i shuf = _mm256_setr_epi8(0, 1, 1, 2, 3, 4, 4, 5, 6, 7, 7, 8, 9, 10, 10, 11, 0, 1, 1, 2, 3, 4, 4, 5, 6, 7, 7, 8, 9, 10, 10, 11);
    const __m256i M1 = _mm256_set1_epi32(int32_t(0xFC000FC0u)), C1 = _mm256_set1_epi32(0x00400400);
    const __m256i M2 = _mm256_set1_epi32(0x03F0003F), C2 = _mm256_set1_epi32(0x00100100);
    const __m256i m31 = _mm256_set1_epi8(31), c20 = _mm256_set1_epi8(20), one = _mm256_set1_epi8(1);
    for (size_t c = c0; c < c1; ++c, out += 32) {
        __m128i l0, l1;
        if (c + 1 < nch) { l0 = ld128(el + c * 24); l1 = ld128(el + c * 24 + 12); }
        else { alignas(16) uint8_t tmp[32] = {}; std::memcpy(tmp, el + c * 24, 24); l0 = ld128(tmp); l1 = ld128(tmp + 12); }
        const __m256i d = _mm256_shuffle_epi8(_mm256_set_m128i(l1, l0), shuf);
        const __m256i cb = _mm256_or_si256(_mm256_mulhi_epu16(_mm256_and_si256(d, M1), C1), _mm256_mullo_epi16(_mm256_and_si256(d, M2), C2));  // bytes c1 c0 c3 c2
        const __m256i m = _mm256_and_si256(cb, m31), k = _mm256_add_epi8(m, _mm256_subs_epu8(m, c20));
        const __m256i v = _mm256_sign_epi8(k, _mm256_or_si256(_mm256_slli_epi16(cb, 2), one));
        __m256i t0, t1;
        if (B == 8) { t0 = ld(T.pair8[rel[2 * c]]); t1 = ld(T.pair8[rel[2 * c + 1]]); }
        else if (B == 16) { const unsigned r = rel[c]; t0 = _mm256_set1_epi16(int16_t(T.t[r & 15])); t1 = _mm256_set1_epi16(int16_t(T.t[r >> 4])); }
        else t0 = t1 = _mm256_set1_epi16(int16_t(T.t[(rel[c >> 1] >> ((c & 1) << 2)) & 15]));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), _mm256_mullo_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(v)), t0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 16), _mm256_mullo_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(v, 1)), t1));
    }
}
// Raw lattice integers of MF8 chunks.
inline void fold_w8(const uint8_t* el, size_t c0, size_t c1, int16_t* out) {
    const __m256i m127 = _mm256_set1_epi16(127), c72 = _mm256_set1_epi16(72);
    for (size_t i = c0 * 2; i < c1 * 2; ++i, out += 16) {
        const __m256i cv = _mm256_cvtepi8_epi16(ld128(el + i * 16));
        const __m256i m = _mm256_and_si256(cv, m127), k = _mm256_add_epi16(m, _mm256_subs_epu16(m, c72));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), _mm256_sign_epi16(k, cv));
    }
}
inline void expand_t(const int32_t* T, const uint8_t* rel, size_t j0, size_t j1, int32_t* out) {
    for (size_t j = j0; j < j1; ++j) *out++ = T[(rel[j >> 1] >> ((j & 1) << 2)) & 15];
}

#if defined(__AVXVNNI__)
// Inner loops of the micro-kernel in assembly for the shapes that fill the 16 vector registers: acc[i][j] = A_i . B_j over n groups of 16
// elements, stored as eight int32 lanes at acc + 8 * (i * NR + j) (A_i at row stride kLda).
constexpr size_t kLda = 1056;   // elements between the rows of the decoded A tile
template <int MR, int NR> struct has_dp : std::false_type {};
template <> struct has_dp<12, 1> : std::true_type {};
template <> struct has_dp<6, 2> : std::true_type {};
template <> struct has_dp<4, 3> : std::true_type {};
template <> struct has_dp<3, 4> : std::true_type {};
template <int MR, int NR> inline void dp_loop(const int16_t*, const int16_t* const*, size_t, int32_t*);
template <> inline void dp_loop<12, 1>(const int16_t* pa, const int16_t* const* pb, size_t n, int32_t* acc) {
    const int16_t* pb0 = pb[0];
    size_t n2 = n >> 1, odd = n & 1;
    asm volatile(
        "vpxor %%ymm0, %%ymm0, %%ymm0\n\t"
        "vpxor %%ymm1, %%ymm1, %%ymm1\n\t"
        "vpxor %%ymm2, %%ymm2, %%ymm2\n\t"
        "vpxor %%ymm3, %%ymm3, %%ymm3\n\t"
        "vpxor %%ymm4, %%ymm4, %%ymm4\n\t"
        "vpxor %%ymm5, %%ymm5, %%ymm5\n\t"
        "vpxor %%ymm6, %%ymm6, %%ymm6\n\t"
        "vpxor %%ymm7, %%ymm7, %%ymm7\n\t"
        "vpxor %%ymm8, %%ymm8, %%ymm8\n\t"
        "vpxor %%ymm9, %%ymm9, %%ymm9\n\t"
        "vpxor %%ymm10, %%ymm10, %%ymm10\n\t"
        "vpxor %%ymm11, %%ymm11, %%ymm11\n\t"
        "test %[n2], %[n2]\n\t"
        "jz 2f\n\t"
        "1:\n\t"
        "vmovdqu 0(%[pb0]), %%ymm12\n\t"
        "%{vex%} vpdpwssd 0(%[pa]), %%ymm12, %%ymm0\n\t"
        "%{vex%} vpdpwssd 2112(%[pa]), %%ymm12, %%ymm1\n\t"
        "%{vex%} vpdpwssd 4224(%[pa]), %%ymm12, %%ymm2\n\t"
        "%{vex%} vpdpwssd 6336(%[pa]), %%ymm12, %%ymm3\n\t"
        "%{vex%} vpdpwssd 8448(%[pa]), %%ymm12, %%ymm4\n\t"
        "%{vex%} vpdpwssd 10560(%[pa]), %%ymm12, %%ymm5\n\t"
        "%{vex%} vpdpwssd 12672(%[pa]), %%ymm12, %%ymm6\n\t"
        "%{vex%} vpdpwssd 14784(%[pa]), %%ymm12, %%ymm7\n\t"
        "%{vex%} vpdpwssd 16896(%[pa]), %%ymm12, %%ymm8\n\t"
        "%{vex%} vpdpwssd 19008(%[pa]), %%ymm12, %%ymm9\n\t"
        "%{vex%} vpdpwssd 21120(%[pa]), %%ymm12, %%ymm10\n\t"
        "%{vex%} vpdpwssd 23232(%[pa]), %%ymm12, %%ymm11\n\t"
        "vmovdqu 32(%[pb0]), %%ymm12\n\t"
        "%{vex%} vpdpwssd 32(%[pa]), %%ymm12, %%ymm0\n\t"
        "%{vex%} vpdpwssd 2144(%[pa]), %%ymm12, %%ymm1\n\t"
        "%{vex%} vpdpwssd 4256(%[pa]), %%ymm12, %%ymm2\n\t"
        "%{vex%} vpdpwssd 6368(%[pa]), %%ymm12, %%ymm3\n\t"
        "%{vex%} vpdpwssd 8480(%[pa]), %%ymm12, %%ymm4\n\t"
        "%{vex%} vpdpwssd 10592(%[pa]), %%ymm12, %%ymm5\n\t"
        "%{vex%} vpdpwssd 12704(%[pa]), %%ymm12, %%ymm6\n\t"
        "%{vex%} vpdpwssd 14816(%[pa]), %%ymm12, %%ymm7\n\t"
        "%{vex%} vpdpwssd 16928(%[pa]), %%ymm12, %%ymm8\n\t"
        "%{vex%} vpdpwssd 19040(%[pa]), %%ymm12, %%ymm9\n\t"
        "%{vex%} vpdpwssd 21152(%[pa]), %%ymm12, %%ymm10\n\t"
        "%{vex%} vpdpwssd 23264(%[pa]), %%ymm12, %%ymm11\n\t"
        "add $64, %[pa]\n\t"
        "add $64, %[pb0]\n\t"
        "dec %[n2]\n\t"
        "jnz 1b\n\t"
        "2:\n\t"
        "test %[odd], %[odd]\n\t"
        "jz 3f\n\t"
        "vmovdqu 0(%[pb0]), %%ymm12\n\t"
        "%{vex%} vpdpwssd 0(%[pa]), %%ymm12, %%ymm0\n\t"
        "%{vex%} vpdpwssd 2112(%[pa]), %%ymm12, %%ymm1\n\t"
        "%{vex%} vpdpwssd 4224(%[pa]), %%ymm12, %%ymm2\n\t"
        "%{vex%} vpdpwssd 6336(%[pa]), %%ymm12, %%ymm3\n\t"
        "%{vex%} vpdpwssd 8448(%[pa]), %%ymm12, %%ymm4\n\t"
        "%{vex%} vpdpwssd 10560(%[pa]), %%ymm12, %%ymm5\n\t"
        "%{vex%} vpdpwssd 12672(%[pa]), %%ymm12, %%ymm6\n\t"
        "%{vex%} vpdpwssd 14784(%[pa]), %%ymm12, %%ymm7\n\t"
        "%{vex%} vpdpwssd 16896(%[pa]), %%ymm12, %%ymm8\n\t"
        "%{vex%} vpdpwssd 19008(%[pa]), %%ymm12, %%ymm9\n\t"
        "%{vex%} vpdpwssd 21120(%[pa]), %%ymm12, %%ymm10\n\t"
        "%{vex%} vpdpwssd 23232(%[pa]), %%ymm12, %%ymm11\n\t"
        "3:\n\t"
        "vmovdqa %%ymm0, 0(%[acc])\n\t"
        "vmovdqa %%ymm1, 32(%[acc])\n\t"
        "vmovdqa %%ymm2, 64(%[acc])\n\t"
        "vmovdqa %%ymm3, 96(%[acc])\n\t"
        "vmovdqa %%ymm4, 128(%[acc])\n\t"
        "vmovdqa %%ymm5, 160(%[acc])\n\t"
        "vmovdqa %%ymm6, 192(%[acc])\n\t"
        "vmovdqa %%ymm7, 224(%[acc])\n\t"
        "vmovdqa %%ymm8, 256(%[acc])\n\t"
        "vmovdqa %%ymm9, 288(%[acc])\n\t"
        "vmovdqa %%ymm10, 320(%[acc])\n\t"
        "vmovdqa %%ymm11, 352(%[acc])\n\t"
        : [pa] "+r"(pa), [pb0] "+r"(pb0), [n2] "+r"(n2), [odd] "+r"(odd)
        : [acc] "r"(acc)
        : "memory", "cc", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12");
}
template <> inline void dp_loop<6, 2>(const int16_t* pa, const int16_t* const* pb, size_t n, int32_t* acc) {
    const int16_t* pb0 = pb[0]; const int16_t* pb1 = pb[1];
    size_t n2 = n >> 1, odd = n & 1;
    asm volatile(
        "vpxor %%ymm0, %%ymm0, %%ymm0\n\t"
        "vpxor %%ymm1, %%ymm1, %%ymm1\n\t"
        "vpxor %%ymm2, %%ymm2, %%ymm2\n\t"
        "vpxor %%ymm3, %%ymm3, %%ymm3\n\t"
        "vpxor %%ymm4, %%ymm4, %%ymm4\n\t"
        "vpxor %%ymm5, %%ymm5, %%ymm5\n\t"
        "vpxor %%ymm6, %%ymm6, %%ymm6\n\t"
        "vpxor %%ymm7, %%ymm7, %%ymm7\n\t"
        "vpxor %%ymm8, %%ymm8, %%ymm8\n\t"
        "vpxor %%ymm9, %%ymm9, %%ymm9\n\t"
        "vpxor %%ymm10, %%ymm10, %%ymm10\n\t"
        "vpxor %%ymm11, %%ymm11, %%ymm11\n\t"
        "test %[n2], %[n2]\n\t"
        "jz 2f\n\t"
        "1:\n\t"
        "vmovdqu 0(%[pb0]), %%ymm12\n\t"
        "vmovdqu 0(%[pb1]), %%ymm13\n\t"
        "%{vex%} vpdpwssd 0(%[pa]), %%ymm12, %%ymm0\n\t"
        "%{vex%} vpdpwssd 0(%[pa]), %%ymm13, %%ymm1\n\t"
        "%{vex%} vpdpwssd 2112(%[pa]), %%ymm12, %%ymm2\n\t"
        "%{vex%} vpdpwssd 2112(%[pa]), %%ymm13, %%ymm3\n\t"
        "%{vex%} vpdpwssd 4224(%[pa]), %%ymm12, %%ymm4\n\t"
        "%{vex%} vpdpwssd 4224(%[pa]), %%ymm13, %%ymm5\n\t"
        "%{vex%} vpdpwssd 6336(%[pa]), %%ymm12, %%ymm6\n\t"
        "%{vex%} vpdpwssd 6336(%[pa]), %%ymm13, %%ymm7\n\t"
        "%{vex%} vpdpwssd 8448(%[pa]), %%ymm12, %%ymm8\n\t"
        "%{vex%} vpdpwssd 8448(%[pa]), %%ymm13, %%ymm9\n\t"
        "%{vex%} vpdpwssd 10560(%[pa]), %%ymm12, %%ymm10\n\t"
        "%{vex%} vpdpwssd 10560(%[pa]), %%ymm13, %%ymm11\n\t"
        "vmovdqu 32(%[pb0]), %%ymm12\n\t"
        "vmovdqu 32(%[pb1]), %%ymm13\n\t"
        "%{vex%} vpdpwssd 32(%[pa]), %%ymm12, %%ymm0\n\t"
        "%{vex%} vpdpwssd 32(%[pa]), %%ymm13, %%ymm1\n\t"
        "%{vex%} vpdpwssd 2144(%[pa]), %%ymm12, %%ymm2\n\t"
        "%{vex%} vpdpwssd 2144(%[pa]), %%ymm13, %%ymm3\n\t"
        "%{vex%} vpdpwssd 4256(%[pa]), %%ymm12, %%ymm4\n\t"
        "%{vex%} vpdpwssd 4256(%[pa]), %%ymm13, %%ymm5\n\t"
        "%{vex%} vpdpwssd 6368(%[pa]), %%ymm12, %%ymm6\n\t"
        "%{vex%} vpdpwssd 6368(%[pa]), %%ymm13, %%ymm7\n\t"
        "%{vex%} vpdpwssd 8480(%[pa]), %%ymm12, %%ymm8\n\t"
        "%{vex%} vpdpwssd 8480(%[pa]), %%ymm13, %%ymm9\n\t"
        "%{vex%} vpdpwssd 10592(%[pa]), %%ymm12, %%ymm10\n\t"
        "%{vex%} vpdpwssd 10592(%[pa]), %%ymm13, %%ymm11\n\t"
        "add $64, %[pa]\n\t"
        "add $64, %[pb0]\n\t"
        "add $64, %[pb1]\n\t"
        "dec %[n2]\n\t"
        "jnz 1b\n\t"
        "2:\n\t"
        "test %[odd], %[odd]\n\t"
        "jz 3f\n\t"
        "vmovdqu 0(%[pb0]), %%ymm12\n\t"
        "vmovdqu 0(%[pb1]), %%ymm13\n\t"
        "%{vex%} vpdpwssd 0(%[pa]), %%ymm12, %%ymm0\n\t"
        "%{vex%} vpdpwssd 0(%[pa]), %%ymm13, %%ymm1\n\t"
        "%{vex%} vpdpwssd 2112(%[pa]), %%ymm12, %%ymm2\n\t"
        "%{vex%} vpdpwssd 2112(%[pa]), %%ymm13, %%ymm3\n\t"
        "%{vex%} vpdpwssd 4224(%[pa]), %%ymm12, %%ymm4\n\t"
        "%{vex%} vpdpwssd 4224(%[pa]), %%ymm13, %%ymm5\n\t"
        "%{vex%} vpdpwssd 6336(%[pa]), %%ymm12, %%ymm6\n\t"
        "%{vex%} vpdpwssd 6336(%[pa]), %%ymm13, %%ymm7\n\t"
        "%{vex%} vpdpwssd 8448(%[pa]), %%ymm12, %%ymm8\n\t"
        "%{vex%} vpdpwssd 8448(%[pa]), %%ymm13, %%ymm9\n\t"
        "%{vex%} vpdpwssd 10560(%[pa]), %%ymm12, %%ymm10\n\t"
        "%{vex%} vpdpwssd 10560(%[pa]), %%ymm13, %%ymm11\n\t"
        "3:\n\t"
        "vmovdqa %%ymm0, 0(%[acc])\n\t"
        "vmovdqa %%ymm1, 32(%[acc])\n\t"
        "vmovdqa %%ymm2, 64(%[acc])\n\t"
        "vmovdqa %%ymm3, 96(%[acc])\n\t"
        "vmovdqa %%ymm4, 128(%[acc])\n\t"
        "vmovdqa %%ymm5, 160(%[acc])\n\t"
        "vmovdqa %%ymm6, 192(%[acc])\n\t"
        "vmovdqa %%ymm7, 224(%[acc])\n\t"
        "vmovdqa %%ymm8, 256(%[acc])\n\t"
        "vmovdqa %%ymm9, 288(%[acc])\n\t"
        "vmovdqa %%ymm10, 320(%[acc])\n\t"
        "vmovdqa %%ymm11, 352(%[acc])\n\t"
        : [pa] "+r"(pa), [pb0] "+r"(pb0), [pb1] "+r"(pb1), [n2] "+r"(n2), [odd] "+r"(odd)
        : [acc] "r"(acc)
        : "memory", "cc", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13");
}
template <> inline void dp_loop<4, 3>(const int16_t* pa, const int16_t* const* pb, size_t n, int32_t* acc) {
    const int16_t* pb0 = pb[0]; const int16_t* pb1 = pb[1]; const int16_t* pb2 = pb[2];
    size_t n2 = n >> 1, odd = n & 1;
    asm volatile(
        "vpxor %%ymm0, %%ymm0, %%ymm0\n\t"
        "vpxor %%ymm1, %%ymm1, %%ymm1\n\t"
        "vpxor %%ymm2, %%ymm2, %%ymm2\n\t"
        "vpxor %%ymm3, %%ymm3, %%ymm3\n\t"
        "vpxor %%ymm4, %%ymm4, %%ymm4\n\t"
        "vpxor %%ymm5, %%ymm5, %%ymm5\n\t"
        "vpxor %%ymm6, %%ymm6, %%ymm6\n\t"
        "vpxor %%ymm7, %%ymm7, %%ymm7\n\t"
        "vpxor %%ymm8, %%ymm8, %%ymm8\n\t"
        "vpxor %%ymm9, %%ymm9, %%ymm9\n\t"
        "vpxor %%ymm10, %%ymm10, %%ymm10\n\t"
        "vpxor %%ymm11, %%ymm11, %%ymm11\n\t"
        "test %[n2], %[n2]\n\t"
        "jz 2f\n\t"
        "1:\n\t"
        "vmovdqu 0(%[pb0]), %%ymm12\n\t"
        "vmovdqu 0(%[pb1]), %%ymm13\n\t"
        "vmovdqu 0(%[pb2]), %%ymm14\n\t"
        "%{vex%} vpdpwssd 0(%[pa]), %%ymm12, %%ymm0\n\t"
        "%{vex%} vpdpwssd 0(%[pa]), %%ymm13, %%ymm1\n\t"
        "%{vex%} vpdpwssd 0(%[pa]), %%ymm14, %%ymm2\n\t"
        "%{vex%} vpdpwssd 2112(%[pa]), %%ymm12, %%ymm3\n\t"
        "%{vex%} vpdpwssd 2112(%[pa]), %%ymm13, %%ymm4\n\t"
        "%{vex%} vpdpwssd 2112(%[pa]), %%ymm14, %%ymm5\n\t"
        "%{vex%} vpdpwssd 4224(%[pa]), %%ymm12, %%ymm6\n\t"
        "%{vex%} vpdpwssd 4224(%[pa]), %%ymm13, %%ymm7\n\t"
        "%{vex%} vpdpwssd 4224(%[pa]), %%ymm14, %%ymm8\n\t"
        "%{vex%} vpdpwssd 6336(%[pa]), %%ymm12, %%ymm9\n\t"
        "%{vex%} vpdpwssd 6336(%[pa]), %%ymm13, %%ymm10\n\t"
        "%{vex%} vpdpwssd 6336(%[pa]), %%ymm14, %%ymm11\n\t"
        "vmovdqu 32(%[pb0]), %%ymm12\n\t"
        "vmovdqu 32(%[pb1]), %%ymm13\n\t"
        "vmovdqu 32(%[pb2]), %%ymm14\n\t"
        "%{vex%} vpdpwssd 32(%[pa]), %%ymm12, %%ymm0\n\t"
        "%{vex%} vpdpwssd 32(%[pa]), %%ymm13, %%ymm1\n\t"
        "%{vex%} vpdpwssd 32(%[pa]), %%ymm14, %%ymm2\n\t"
        "%{vex%} vpdpwssd 2144(%[pa]), %%ymm12, %%ymm3\n\t"
        "%{vex%} vpdpwssd 2144(%[pa]), %%ymm13, %%ymm4\n\t"
        "%{vex%} vpdpwssd 2144(%[pa]), %%ymm14, %%ymm5\n\t"
        "%{vex%} vpdpwssd 4256(%[pa]), %%ymm12, %%ymm6\n\t"
        "%{vex%} vpdpwssd 4256(%[pa]), %%ymm13, %%ymm7\n\t"
        "%{vex%} vpdpwssd 4256(%[pa]), %%ymm14, %%ymm8\n\t"
        "%{vex%} vpdpwssd 6368(%[pa]), %%ymm12, %%ymm9\n\t"
        "%{vex%} vpdpwssd 6368(%[pa]), %%ymm13, %%ymm10\n\t"
        "%{vex%} vpdpwssd 6368(%[pa]), %%ymm14, %%ymm11\n\t"
        "add $64, %[pa]\n\t"
        "add $64, %[pb0]\n\t"
        "add $64, %[pb1]\n\t"
        "add $64, %[pb2]\n\t"
        "dec %[n2]\n\t"
        "jnz 1b\n\t"
        "2:\n\t"
        "test %[odd], %[odd]\n\t"
        "jz 3f\n\t"
        "vmovdqu 0(%[pb0]), %%ymm12\n\t"
        "vmovdqu 0(%[pb1]), %%ymm13\n\t"
        "vmovdqu 0(%[pb2]), %%ymm14\n\t"
        "%{vex%} vpdpwssd 0(%[pa]), %%ymm12, %%ymm0\n\t"
        "%{vex%} vpdpwssd 0(%[pa]), %%ymm13, %%ymm1\n\t"
        "%{vex%} vpdpwssd 0(%[pa]), %%ymm14, %%ymm2\n\t"
        "%{vex%} vpdpwssd 2112(%[pa]), %%ymm12, %%ymm3\n\t"
        "%{vex%} vpdpwssd 2112(%[pa]), %%ymm13, %%ymm4\n\t"
        "%{vex%} vpdpwssd 2112(%[pa]), %%ymm14, %%ymm5\n\t"
        "%{vex%} vpdpwssd 4224(%[pa]), %%ymm12, %%ymm6\n\t"
        "%{vex%} vpdpwssd 4224(%[pa]), %%ymm13, %%ymm7\n\t"
        "%{vex%} vpdpwssd 4224(%[pa]), %%ymm14, %%ymm8\n\t"
        "%{vex%} vpdpwssd 6336(%[pa]), %%ymm12, %%ymm9\n\t"
        "%{vex%} vpdpwssd 6336(%[pa]), %%ymm13, %%ymm10\n\t"
        "%{vex%} vpdpwssd 6336(%[pa]), %%ymm14, %%ymm11\n\t"
        "3:\n\t"
        "vmovdqa %%ymm0, 0(%[acc])\n\t"
        "vmovdqa %%ymm1, 32(%[acc])\n\t"
        "vmovdqa %%ymm2, 64(%[acc])\n\t"
        "vmovdqa %%ymm3, 96(%[acc])\n\t"
        "vmovdqa %%ymm4, 128(%[acc])\n\t"
        "vmovdqa %%ymm5, 160(%[acc])\n\t"
        "vmovdqa %%ymm6, 192(%[acc])\n\t"
        "vmovdqa %%ymm7, 224(%[acc])\n\t"
        "vmovdqa %%ymm8, 256(%[acc])\n\t"
        "vmovdqa %%ymm9, 288(%[acc])\n\t"
        "vmovdqa %%ymm10, 320(%[acc])\n\t"
        "vmovdqa %%ymm11, 352(%[acc])\n\t"
        : [pa] "+r"(pa), [pb0] "+r"(pb0), [pb1] "+r"(pb1), [pb2] "+r"(pb2), [n2] "+r"(n2), [odd] "+r"(odd)
        : [acc] "r"(acc)
        : "memory", "cc", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14");
}
template <> inline void dp_loop<3, 4>(const int16_t* pa, const int16_t* const* pb, size_t n, int32_t* acc) {
    const int16_t* pb0 = pb[0]; const int16_t* pb1 = pb[1]; const int16_t* pb2 = pb[2]; const int16_t* pb3 = pb[3];
    size_t n2 = n >> 1, odd = n & 1;
    asm volatile(
        "vpxor %%ymm0, %%ymm0, %%ymm0\n\t"
        "vpxor %%ymm1, %%ymm1, %%ymm1\n\t"
        "vpxor %%ymm2, %%ymm2, %%ymm2\n\t"
        "vpxor %%ymm3, %%ymm3, %%ymm3\n\t"
        "vpxor %%ymm4, %%ymm4, %%ymm4\n\t"
        "vpxor %%ymm5, %%ymm5, %%ymm5\n\t"
        "vpxor %%ymm6, %%ymm6, %%ymm6\n\t"
        "vpxor %%ymm7, %%ymm7, %%ymm7\n\t"
        "vpxor %%ymm8, %%ymm8, %%ymm8\n\t"
        "vpxor %%ymm9, %%ymm9, %%ymm9\n\t"
        "vpxor %%ymm10, %%ymm10, %%ymm10\n\t"
        "vpxor %%ymm11, %%ymm11, %%ymm11\n\t"
        "test %[n2], %[n2]\n\t"
        "jz 2f\n\t"
        "1:\n\t"
        "vmovdqu 0(%[pb0]), %%ymm12\n\t"
        "vmovdqu 0(%[pb1]), %%ymm13\n\t"
        "vmovdqu 0(%[pb2]), %%ymm14\n\t"
        "vmovdqu 0(%[pb3]), %%ymm15\n\t"
        "%{vex%} vpdpwssd 0(%[pa]), %%ymm12, %%ymm0\n\t"
        "%{vex%} vpdpwssd 0(%[pa]), %%ymm13, %%ymm1\n\t"
        "%{vex%} vpdpwssd 0(%[pa]), %%ymm14, %%ymm2\n\t"
        "%{vex%} vpdpwssd 0(%[pa]), %%ymm15, %%ymm3\n\t"
        "%{vex%} vpdpwssd 2112(%[pa]), %%ymm12, %%ymm4\n\t"
        "%{vex%} vpdpwssd 2112(%[pa]), %%ymm13, %%ymm5\n\t"
        "%{vex%} vpdpwssd 2112(%[pa]), %%ymm14, %%ymm6\n\t"
        "%{vex%} vpdpwssd 2112(%[pa]), %%ymm15, %%ymm7\n\t"
        "%{vex%} vpdpwssd 4224(%[pa]), %%ymm12, %%ymm8\n\t"
        "%{vex%} vpdpwssd 4224(%[pa]), %%ymm13, %%ymm9\n\t"
        "%{vex%} vpdpwssd 4224(%[pa]), %%ymm14, %%ymm10\n\t"
        "%{vex%} vpdpwssd 4224(%[pa]), %%ymm15, %%ymm11\n\t"
        "vmovdqu 32(%[pb0]), %%ymm12\n\t"
        "vmovdqu 32(%[pb1]), %%ymm13\n\t"
        "vmovdqu 32(%[pb2]), %%ymm14\n\t"
        "vmovdqu 32(%[pb3]), %%ymm15\n\t"
        "%{vex%} vpdpwssd 32(%[pa]), %%ymm12, %%ymm0\n\t"
        "%{vex%} vpdpwssd 32(%[pa]), %%ymm13, %%ymm1\n\t"
        "%{vex%} vpdpwssd 32(%[pa]), %%ymm14, %%ymm2\n\t"
        "%{vex%} vpdpwssd 32(%[pa]), %%ymm15, %%ymm3\n\t"
        "%{vex%} vpdpwssd 2144(%[pa]), %%ymm12, %%ymm4\n\t"
        "%{vex%} vpdpwssd 2144(%[pa]), %%ymm13, %%ymm5\n\t"
        "%{vex%} vpdpwssd 2144(%[pa]), %%ymm14, %%ymm6\n\t"
        "%{vex%} vpdpwssd 2144(%[pa]), %%ymm15, %%ymm7\n\t"
        "%{vex%} vpdpwssd 4256(%[pa]), %%ymm12, %%ymm8\n\t"
        "%{vex%} vpdpwssd 4256(%[pa]), %%ymm13, %%ymm9\n\t"
        "%{vex%} vpdpwssd 4256(%[pa]), %%ymm14, %%ymm10\n\t"
        "%{vex%} vpdpwssd 4256(%[pa]), %%ymm15, %%ymm11\n\t"
        "add $64, %[pa]\n\t"
        "add $64, %[pb0]\n\t"
        "add $64, %[pb1]\n\t"
        "add $64, %[pb2]\n\t"
        "add $64, %[pb3]\n\t"
        "dec %[n2]\n\t"
        "jnz 1b\n\t"
        "2:\n\t"
        "test %[odd], %[odd]\n\t"
        "jz 3f\n\t"
        "vmovdqu 0(%[pb0]), %%ymm12\n\t"
        "vmovdqu 0(%[pb1]), %%ymm13\n\t"
        "vmovdqu 0(%[pb2]), %%ymm14\n\t"
        "vmovdqu 0(%[pb3]), %%ymm15\n\t"
        "%{vex%} vpdpwssd 0(%[pa]), %%ymm12, %%ymm0\n\t"
        "%{vex%} vpdpwssd 0(%[pa]), %%ymm13, %%ymm1\n\t"
        "%{vex%} vpdpwssd 0(%[pa]), %%ymm14, %%ymm2\n\t"
        "%{vex%} vpdpwssd 0(%[pa]), %%ymm15, %%ymm3\n\t"
        "%{vex%} vpdpwssd 2112(%[pa]), %%ymm12, %%ymm4\n\t"
        "%{vex%} vpdpwssd 2112(%[pa]), %%ymm13, %%ymm5\n\t"
        "%{vex%} vpdpwssd 2112(%[pa]), %%ymm14, %%ymm6\n\t"
        "%{vex%} vpdpwssd 2112(%[pa]), %%ymm15, %%ymm7\n\t"
        "%{vex%} vpdpwssd 4224(%[pa]), %%ymm12, %%ymm8\n\t"
        "%{vex%} vpdpwssd 4224(%[pa]), %%ymm13, %%ymm9\n\t"
        "%{vex%} vpdpwssd 4224(%[pa]), %%ymm14, %%ymm10\n\t"
        "%{vex%} vpdpwssd 4224(%[pa]), %%ymm15, %%ymm11\n\t"
        "3:\n\t"
        "vmovdqa %%ymm0, 0(%[acc])\n\t"
        "vmovdqa %%ymm1, 32(%[acc])\n\t"
        "vmovdqa %%ymm2, 64(%[acc])\n\t"
        "vmovdqa %%ymm3, 96(%[acc])\n\t"
        "vmovdqa %%ymm4, 128(%[acc])\n\t"
        "vmovdqa %%ymm5, 160(%[acc])\n\t"
        "vmovdqa %%ymm6, 192(%[acc])\n\t"
        "vmovdqa %%ymm7, 224(%[acc])\n\t"
        "vmovdqa %%ymm8, 256(%[acc])\n\t"
        "vmovdqa %%ymm9, 288(%[acc])\n\t"
        "vmovdqa %%ymm10, 320(%[acc])\n\t"
        "vmovdqa %%ymm11, 352(%[acc])\n\t"
        : [pa] "+r"(pa), [pb0] "+r"(pb0), [pb1] "+r"(pb1), [pb2] "+r"(pb2), [pb3] "+r"(pb3), [n2] "+r"(n2), [odd] "+r"(odd)
        : [acc] "r"(acc)
        : "memory", "cc", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15");
}
#else
constexpr size_t kLda = 1056;   // elements between the rows of the decoded A tile
template <int MR, int NR> struct has_dp : std::false_type {};
template <int MR, int NR> inline void dp_loop(const int16_t*, const int16_t* const*, size_t, int32_t*) {}
#endif
// Sums of the four lanes of each of four int64 vectors: result lane k = sum of vector k.
inline __m256i hsum4(__m256i a, __m256i b, __m256i c, __m256i d) {
    const __m256i ab = _mm256_add_epi64(_mm256_unpacklo_epi64(a, b), _mm256_unpackhi_epi64(a, b));
    const __m256i cd = _mm256_add_epi64(_mm256_unpacklo_epi64(c, d), _mm256_unpackhi_epi64(c, d));
    return _mm256_add_epi64(_mm256_permute2x128_si256(ab, cd, 0x20), _mm256_permute2x128_si256(ab, cd, 0x31));
}
// MR x NR tile of dot products over `steps` groups of 16 folded elements: c[i * ldc + j] += sum. The A tile has row stride kLda.
template <int W, int MR, int NR>
inline void micro(const int16_t* a, const int16_t* b, size_t ldb, size_t steps, int64_t* c, size_t ldc) {
    constexpr size_t FL = (W == 4) ? 2048 : 512;                // from 2 * max|a'| * 182: 2880 and 548 steps
    constexpr int T = MR * NR;
    __m256i acc64[T];
#pragma GCC unroll 16
    for (int k = 0; k < T; ++k) acc64[k] = _mm256_setzero_si256();
    for (size_t s = 0; s < steps; s += FL) {
        const size_t n = std::min(steps - s, FL);
        alignas(32) int32_t am[T * 8];
        if constexpr (has_dp<MR, NR>::value) {
            const int16_t* pb[NR];
#pragma GCC unroll 16
            for (int j = 0; j < NR; ++j) pb[j] = b + size_t(j) * ldb + 16 * s;
            dp_loop<MR, NR>(a + 16 * s, pb, n, am);
        } else {
            __m256i acc[T];
#pragma GCC unroll 16
            for (int k = 0; k < T; ++k) acc[k] = _mm256_setzero_si256();
            for (size_t t = s; t < s + n; ++t) {
                __m256i bv[NR];
#pragma GCC unroll 16
                for (int j = 0; j < NR; ++j) bv[j] = ld(b + size_t(j) * ldb + 16 * t);
#pragma GCC unroll 16
                for (int i = 0; i < MR; ++i) {
                    const __m256i av = ld(a + size_t(i) * kLda + 16 * t);
#pragma GCC unroll 16
                    for (int j = 0; j < NR; ++j) acc[i * NR + j] = dpw(acc[i * NR + j], av, bv[j]);
                }
            }
#pragma GCC unroll 16
            for (int k = 0; k < T; ++k) _mm256_store_si256(reinterpret_cast<__m256i*>(am + 8 * k), acc[k]);
        }
#pragma GCC unroll 16
        for (int k = 0; k < T; ++k) acc64[k] = widen_add(acc64[k], _mm256_load_si256(reinterpret_cast<const __m256i*>(am + 8 * k)));
    }
    alignas(32) int64_t t[(T + 3) / 4 * 4];
#pragma GCC unroll 4
    for (int g = 0; g < (T + 3) / 4; ++g) {
        const __m256i z = _mm256_setzero_si256();
        _mm256_store_si256(reinterpret_cast<__m256i*>(t + 4 * g), hsum4(acc64[4 * g], 4 * g + 1 < T ? acc64[4 * g + 1] : z, 4 * g + 2 < T ? acc64[4 * g + 2] : z, 4 * g + 3 < T ? acc64[4 * g + 3] : z));
    }
#pragma GCC unroll 16
    for (int i = 0; i < MR; ++i)
#pragma GCC unroll 16
        for (int j = 0; j < NR; ++j) c[size_t(i) * ldc + size_t(j)] += t[i * NR + j];
}
// MF8 weights: block sums of the raw lattice integers weighted by T in int32 lane products, widened to int64 every FL8 steps.
constexpr size_t kFL8 = 32;
template <int B, int MR, int NR>
inline void micro8(const int16_t* a, size_t lda, const int32_t* ta, size_t ldta, const int16_t* b, size_t ldb, size_t nblk, int64_t* c, size_t ldc) {
    constexpr size_t PER = (B == 8) ? 2 : 1;                       // blocks per step
    __m256i acc[MR][NR], acc64[MR][NR];
#pragma GCC unroll 16
    for (int i = 0; i < MR; ++i)
#pragma GCC unroll 16
        for (int j = 0; j < NR; ++j) { acc[i][j] = _mm256_setzero_si256(); acc64[i][j] = _mm256_setzero_si256(); }
    size_t steps = 0;
    for (size_t jb = 0; jb < nblk; jb += PER) {
        const size_t e0 = jb * size_t(B);
        __m256i bv0[NR], bv1[NR];
#pragma GCC unroll 16
        for (int j = 0; j < NR; ++j) { bv0[j] = ld(b + size_t(j) * ldb + e0); if (B == 32) bv1[j] = ld(b + size_t(j) * ldb + e0 + 16); }
#pragma GCC unroll 16
        for (int i = 0; i < MR; ++i) {
            const __m256i a0 = ld(a + size_t(i) * lda + e0), a1 = (B == 32) ? ld(a + size_t(i) * lda + e0 + 16) : a0;
            __m256i wv;
            if (B == 8) wv = _mm256_set_m128i(_mm_set1_epi32(ta[size_t(i) * ldta + jb + 1]), _mm_set1_epi32(ta[size_t(i) * ldta + jb]));
            else wv = _mm256_set1_epi32(ta[size_t(i) * ldta + jb]);
#pragma GCC unroll 16
            for (int j = 0; j < NR; ++j) {
                __m256i d = _mm256_madd_epi16(a0, bv0[j]);
                if (B == 32) d = dpw(d, a1, bv1[j]);
                acc[i][j] = _mm256_add_epi32(acc[i][j], _mm256_mullo_epi32(d, wv));
            }
        }
        if (++steps == kFL8) {
            steps = 0;
#pragma GCC unroll 16
            for (int i = 0; i < MR; ++i)
#pragma GCC unroll 16
                for (int j = 0; j < NR; ++j) { acc64[i][j] = widen_add(acc64[i][j], acc[i][j]); acc[i][j] = _mm256_setzero_si256(); }
        }
    }
#pragma GCC unroll 16
    for (int i = 0; i < MR; ++i)
#pragma GCC unroll 16
        for (int j = 0; j < NR; ++j) c[size_t(i) * ldc + size_t(j)] += hsum64(widen_add(acc64[i][j], acc[i][j]));
}

struct Aligned { void* p; explicit Aligned(size_t n) : p(_mm_malloc(n ? n : 64, 64)) { if (!p) throw std::bad_alloc(); } ~Aligned() { _mm_free(p); } Aligned(const Aligned&) = delete; template <class T> T* as() const { return static_cast<T*>(p); } };

// Largest tile height <= rem that has a kernel; widest tile width for it.
inline int pick_mr(int rem) { return rem >= 12 ? 12 : rem >= 8 ? 8 : rem >= 6 ? 6 : rem >= 4 ? 4 : rem; }
inline int cap_nr(int mr) { return mr >= 8 ? 1 : mr >= 6 ? 2 : mr == 4 ? 3 : mr == 3 ? 4 : 6; }

template <int W, int MR>
inline void micro_nr(int nr, const int16_t* a, const int16_t* b, size_t ldb, size_t steps, int64_t* c, size_t ldc) {
    switch (nr) {
    case 1: micro<W, MR, 1>(a, b, ldb, steps, c, ldc); break;
    case 2: if constexpr (MR <= 6) micro<W, MR, 2>(a, b, ldb, steps, c, ldc); break;
    case 3: if constexpr (MR <= 4) micro<W, MR, 3>(a, b, ldb, steps, c, ldc); break;
    case 4: if constexpr (MR <= 3) micro<W, MR, 4>(a, b, ldb, steps, c, ldc); break;
    case 5: if constexpr (MR <= 2) micro<W, MR, 5>(a, b, ldb, steps, c, ldc); break;
    case 6: if constexpr (MR <= 2) micro<W, MR, 6>(a, b, ldb, steps, c, ldc); break;
    }
}
template <int W>
inline void micro_dispatch(int mr, int nr, const int16_t* a, const int16_t* b, size_t ldb, size_t steps, int64_t* c, size_t ldc) {
    switch (mr) {
    case 1: micro_nr<W, 1>(nr, a, b, ldb, steps, c, ldc); break; case 2: micro_nr<W, 2>(nr, a, b, ldb, steps, c, ldc); break;
    case 3: micro_nr<W, 3>(nr, a, b, ldb, steps, c, ldc); break; case 4: micro_nr<W, 4>(nr, a, b, ldb, steps, c, ldc); break;
    case 6: micro_nr<W, 6>(nr, a, b, ldb, steps, c, ldc); break; case 8: micro_nr<W, 8>(nr, a, b, ldb, steps, c, ldc); break;
    case 12: micro_nr<W, 12>(nr, a, b, ldb, steps, c, ldc); break;
    }
}
template <int B, int MR>
inline void micro8_nr(int nr, const int16_t* a, size_t lda, const int32_t* ta, size_t ldta, const int16_t* b, size_t ldb, size_t nblk, int64_t* c, size_t ldc) {
    switch (nr) {
    case 1: micro8<B, MR, 1>(a, lda, ta, ldta, b, ldb, nblk, c, ldc); break;
    case 2: micro8<B, MR, 2>(a, lda, ta, ldta, b, ldb, nblk, c, ldc); break;
    }
}
template <int B>
inline void micro8_dispatch(int mr, int nr, const int16_t* a, size_t lda, const int32_t* ta, size_t ldta, const int16_t* b, size_t ldb, size_t nblk, int64_t* c, size_t ldc) {
    switch (mr) {
    case 1: micro8_nr<B, 1>(nr, a, lda, ta, ldta, b, ldb, nblk, c, ldc); break;
    case 2: micro8_nr<B, 2>(nr, a, lda, ta, ldta, b, ldb, nblk, c, ldc); break;
    case 3: micro8_nr<B, 3>(nr, a, lda, ta, ldta, b, ldb, nblk, c, ldc); break;
    }
}

// Order of the 32 elements of a chunk after the weights are decoded (position -> element): MF4 puts the low nibbles (even elements) before the high ones;
// for MF6 the order is found by folding a probe row whose element k has magnitude index k. The activations are decoded into the same order.
template <int W>
inline const uint8_t* chunk_perm() {
    struct P { uint8_t p[32]; P() {
        if (W == 4) { for (int q = 0; q < 16; ++q) { p[q] = uint8_t(2 * q); p[16 + q] = uint8_t(2 * q + 1); } return; }
        alignas(32) uint8_t el[96] = {}; alignas(32) uint8_t rel[16] = {}; alignas(32) int16_t out[64]; int32_t T[16];
        for (int k = 0; k < 32; ++k) for (int bit = 0; bit < 6; ++bit) if ((k >> bit) & 1) { const int pos = k * 6 + bit; el[pos >> 3] |= uint8_t(1u << (pos & 7)); }
        rel_table(kQMin, T); fold_w6<32>(TTab(T), el, rel, 0, 1, 2, out);                       // relative code 0: T[0] = 256 for every table
        for (int q = 0; q < 32; ++q) for (int k = 0; k < 32; ++k) if (out[q] == int16_t(element_k(6, uint32_t(k)) * 256)) p[q] = uint8_t(k);
    } };
    static const P perm; return perm.p;
}
// Activations of chunks c0..c1 (32 codes each) of one row into int16 lattice integers, in the element order of the decoded weights of width W.
template <int W>
inline void fold_act(const uint8_t* codes, const Lut& lut, size_t c0, size_t c1, int16_t* out) {
    if constexpr (W == 8) fold_w8(codes, c0, c1, out);
    else {
        const uint8_t* p = chunk_perm<W>();
        for (size_t c = c0; c < c1; ++c, out += 32) for (int q = 0; q < 32; ++q) out[q] = lut.v[codes[c * 32 + p[q]]];
    }
}

template <int W, int B>
inline void fold_range(const TTab& T, const uint8_t* el, const uint8_t* rel, size_t c0, size_t c1, size_t nch, int16_t* out) {
    if constexpr (W == 4) fold_w4<B>(T, el, rel, c0, c1, out);
    else if constexpr (W == 6) fold_w6<B>(T, el, rel, c0, c1, nch, out);
    else fold_w8(el, c0, c1, out);
}

// MF16-A epilogue of one group of gm <= 32 rows g0.. (one block of 32 output features, rowcode: the row codes of A) and the columns jc .. jc + nc: acc[i * ld + j].
// The magnitude of the block is the largest |acc_i| Q_i (a 128-bit product, the same order as |N_i| = |acc_i| Q_i mt), its scale byte comes from mf16a_need, then the codes are written.
inline void emit_a(const Out& out, const uint8_t* rowcode, size_t M, size_t N, size_t g0, size_t gm, size_t jc, size_t nc, const int64_t* acc, size_t ld) {
    uint64_t qa[32];
    for (size_t i = 0; i < gm; ++i) qa[i] = uint64_t(kQ.q[rowcode[g0 + i]]);
    const u128 amt = out.mt < 0 ? u128(0) - u128(out.mt) : u128(out.mt);
    for (size_t j = 0; j < nc; ++j) {
        const size_t n = jc + j;
        u128 key = 0;
        for (size_t i = 0; i < gm; ++i) { const int64_t v = acc[i * ld + j]; const u128 k = u128(uint64_t(v < 0 ? -v : v)) * qa[i]; if (k > key) key = k; }
        const uint32_t c = mf16a_need(key * amt, out.E + 3);
        out.scale[n * out.sstride + g0 / 32] = uint8_t(c);
        for (size_t i = 0; i < gm; ++i) {
            const i128 v = i128(acc[i * ld + j]) * i128(qa[i]);
            if (out.exact) out.exact[(g0 + i) * N + n] = v;
            out.code[n * out.ystride + g0 + i] = mf16a_code(v * i128(out.mt), out.E, c);
        }
        if (g0 + gm >= M) {                                                   // the last block: zero codes up to the row stride and zero scale bytes up to the scale stride
            for (size_t m = M; m < out.ystride; ++m) out.code[n * out.ystride + m] = 0;
            for (size_t b = (M + 31) / 32; b < out.sstride; ++b) out.scale[n * out.sstride + b] = 0;
        }
    }
}

// out = A X^T, exact. A: weights of width W, block size B; X: MF8 activations; cols % 32 == 0. MF16-A output: a work item is a group of 32 rows (one block of outputs).
template <int W, int B>
inline void gemm(const View& A, const ActView& X, const Out& out) {
    const size_t M = A.rows, N = X.rows, K = A.cols, nch = K / 32;
    constexpr bool wide = (W == 8);
    const Aligned xa(N * K * sizeof(int16_t));
    int16_t* xf = xa.as<int16_t>();
    const Lut lx = make_lut(8); const TTab tt(A.T);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (long long n = 0; n < (long long)N; ++n) fold_act<W>(X.codes + size_t(n) * X.stride, lx, 0, nch, xf + size_t(n) * K);
    constexpr size_t KC = (W == 4) ? 1024 : 512, NC = 192;
    static_assert(KC / 16 <= ((W == 4) ? 2048 : 512), "the cache block must not exceed the widening interval");
    static_assert(W != 8 || KC / (size_t(B) * ((B == 8) ? 2 : 1)) <= kFL8, "the cache block must not exceed the widening interval");
    const int mrt = wide ? 3 : (N == 1 ? 12 : N == 2 ? 6 : N == 3 ? 4 : N == 4 ? 3 : 4);       // rows per tile
    const size_t grp = out.scale ? 32 : size_t(mrt);                                          // rows per work item
    const size_t ntile = (M + grp - 1) / grp;
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        const Aligned ab(size_t(mrt) * kLda * sizeof(int16_t)), cb(grp * NC * sizeof(int64_t));
        const Aligned tab(wide ? size_t(mrt) * (KC / 8) * sizeof(int32_t) : 0);
        int16_t* abuf = ab.as<int16_t>(); int64_t* acc = cb.as<int64_t>(); int32_t* tabuf = tab.as<int32_t>();
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (long long tile = 0; tile < (long long)ntile; ++tile) {
            const size_t g0 = size_t(tile) * grp, gm = std::min(grp, M - g0);
            for (size_t jc = 0; jc < N; jc += NC) {
                const size_t nc = std::min(NC, N - jc);
                std::memset(acc, 0, gm * NC * sizeof(int64_t));
                for (size_t gs = 0; gs < gm; gs += size_t(mrt)) {                  // tiles of mrt rows inside the group
                const size_t i0 = g0 + gs, mr = std::min(size_t(mrt), gm - gs);
                for (size_t pc = 0; pc < K; pc += KC) {
                    const size_t len = std::min(KC, K - pc);
                    for (size_t i = 0; i < mr; ++i) {
                        fold_range<W, B>(tt, A.elem + (i0 + i) * A.el_stride, A.relcode + (i0 + i) * A.rel_stride, pc / 32, (pc + len) / 32, nch, abuf + i * kLda);
                        if (wide) expand_t(A.T, A.relcode + (i0 + i) * A.rel_stride, pc / B, (pc + len) / B, tabuf + i * (KC / 8));
                    }
                    for (size_t ii = 0; ii < mr;) {
                        const int sm = pick_mr(int(mr - ii));
                        for (size_t jr = 0; jr < nc;) {
                            int nr = wide ? std::min<int>(sm == 3 ? 1 : 2, int(nc - jr)) : std::min<int>(cap_nr(sm), int(nc - jr));
                            if (wide) micro8_dispatch<B>(sm, nr, abuf + ii * kLda, kLda, tabuf + ii * (KC / 8), KC / 8, xf + (jc + jr) * K + pc, K, len / B, acc + (gs + ii) * NC + jr, NC);
                            else micro_dispatch<W>(sm, nr, abuf + ii * kLda, xf + (jc + jr) * K + pc, K, len / 16, acc + (gs + ii) * NC + jr, NC);
                            jr += size_t(nr);
                        }
                        ii += size_t(sm);
                    }
                }
                }
                if (out.scale) { emit_a(out, A.rowcode, M, N, g0, gm, jc, nc, acc, NC); continue; }
                for (size_t i = 0; i < gm; ++i) {
                    const int64_t qa = kQ.q[A.rowcode[g0 + i]];
                    for (size_t j = 0; j < nc; ++j) out.put((g0 + i) * N + jc + j, acc[i * NC + j], qa);
                }
            }
        }
    }
}
// ---------------------------------------------------------------- MF8-A activations (a scale byte mu 2^x per block of 32)
// Per activation block J of 32 elements the lanes of P hold the weighted sum of the block (MF4, MF6: the weights folded with T against the activations, two steps
// of 16; MF8: the block sums weighted by T), and acc64 += P mu 2^x with two signed 32 x 32 -> 64 products (even and odd lanes). Bounds per lane of P: 2 * 745472
// (MF4), 2 * 3913728 (MF6), 3.4e7 (MF8) < 2^31; mu 2^x < 2^19, so a 64-bit lane holds at most K / 32 * 2^45 < 2^56 for rows up to 65536, and the full sum stays below 2^58.
template <int W, int B, int MR, int NR>
inline void microa(const int16_t* a, size_t lda, const int32_t* ta, size_t ldta, const int16_t* b, size_t ldb, const uint32_t* mm, size_t ldmm, size_t nj, int64_t* c, size_t ldc) {
    __m256i acc[MR][NR];
#pragma GCC unroll 8
    for (int i = 0; i < MR; ++i)
#pragma GCC unroll 2
        for (int j = 0; j < NR; ++j) acc[i][j] = _mm256_setzero_si256();
    for (size_t J = 0; J < nj; ++J) {
        __m256i b0[NR], b1[NR], mv[NR];
#pragma GCC unroll 2
        for (int j = 0; j < NR; ++j) { b0[j] = ld(b + size_t(j) * ldb + 32 * J); b1[j] = ld(b + size_t(j) * ldb + 32 * J + 16); mv[j] = _mm256_set1_epi32(int32_t(mm[size_t(j) * ldmm + J])); }
#pragma GCC unroll 8
        for (int i = 0; i < MR; ++i) {
            const __m256i a0 = ld(a + size_t(i) * lda + 32 * J), a1 = ld(a + size_t(i) * lda + 32 * J + 16);
            __m256i w0, w1;
            if constexpr (W == 8) {
                const int32_t* t = ta + size_t(i) * ldta;
                if (B == 32) { w0 = w1 = _mm256_set1_epi32(t[J]); }
                else if (B == 16) { w0 = _mm256_set1_epi32(t[2 * J]); w1 = _mm256_set1_epi32(t[2 * J + 1]); }
                else { w0 = _mm256_set_m128i(_mm_set1_epi32(t[4 * J + 1]), _mm_set1_epi32(t[4 * J])); w1 = _mm256_set_m128i(_mm_set1_epi32(t[4 * J + 3]), _mm_set1_epi32(t[4 * J + 2])); }
            }
#pragma GCC unroll 2
            for (int j = 0; j < NR; ++j) {
                __m256i P;
                if constexpr (W == 8) P = _mm256_add_epi32(_mm256_mullo_epi32(_mm256_madd_epi16(a0, b0[j]), w0), _mm256_mullo_epi32(_mm256_madd_epi16(a1, b1[j]), w1));
                else P = dpw(dpw(_mm256_setzero_si256(), a0, b0[j]), a1, b1[j]);
                acc[i][j] = _mm256_add_epi64(acc[i][j], _mm256_add_epi64(_mm256_mul_epi32(P, mv[j]), _mm256_mul_epi32(_mm256_srli_epi64(P, 32), mv[j])));
            }
        }
    }
#pragma GCC unroll 8
    for (int i = 0; i < MR; ++i)
#pragma GCC unroll 2
        for (int j = 0; j < NR; ++j) c[size_t(i) * ldc + size_t(j)] += hsum64(acc[i][j]);
}
template <int W, int B, int MR>
inline void microa_nr(int nr, const int16_t* a, size_t lda, const int32_t* ta, size_t ldta, const int16_t* b, size_t ldb, const uint32_t* mm, size_t ldmm, size_t nj, int64_t* c, size_t ldc) {
    if (nr == 1) microa<W, B, MR, 1>(a, lda, ta, ldta, b, ldb, mm, ldmm, nj, c, ldc);
    else if constexpr (MR <= 4) microa<W, B, MR, 2>(a, lda, ta, ldta, b, ldb, mm, ldmm, nj, c, ldc);
}
template <int W, int B>
inline void microa_dispatch(int mr, int nr, const int16_t* a, size_t lda, const int32_t* ta, size_t ldta, const int16_t* b, size_t ldb, const uint32_t* mm, size_t ldmm, size_t nj, int64_t* c, size_t ldc) {
    switch (mr) {
    case 1: microa_nr<W, B, 1>(nr, a, lda, ta, ldta, b, ldb, mm, ldmm, nj, c, ldc); break; case 2: microa_nr<W, B, 2>(nr, a, lda, ta, ldta, b, ldb, mm, ldmm, nj, c, ldc); break;
    case 4: microa_nr<W, B, 4>(nr, a, lda, ta, ldta, b, ldb, mm, ldmm, nj, c, ldc); break; case 8: microa_nr<W, B, 8>(nr, a, lda, ta, ldta, b, ldb, mm, ldmm, nj, c, ldc); break;
    }
}
template <int W, int B>
inline void gemm_a(const View& A, const ActView& X, const Out& out) {
    const size_t M = A.rows, N = X.rows, K = A.cols, nch = K / 32;
    constexpr bool wide = (W == 8);
    const Aligned xa(N * K * sizeof(int16_t));
    int16_t* xf = xa.as<int16_t>(); std::vector<uint32_t> mmv(N * nch);
    const Lut lx = make_lut(8); const TTab tt(A.T);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (long long n = 0; n < (long long)N; ++n) {
        fold_act<W>(X.codes + size_t(n) * X.stride, lx, 0, nch, xf + size_t(n) * K);
        for (size_t j = 0; j < nch; ++j) mmv[size_t(n) * nch + j] = mf8a_mm(X.scale[size_t(n) * X.sstride + j]);
    }
    constexpr size_t KC = 1024, NC = 192;
    const int mrt = N == 1 ? 8 : 4;
    const size_t grp = out.scale ? 32 : size_t(mrt);                                          // rows per work item (MF16-A output: one block of 32 outputs)
    const size_t ntile = (M + grp - 1) / grp;
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        const Aligned ab(size_t(mrt) * kLda * sizeof(int16_t)), cb(grp * NC * sizeof(int64_t));
        const Aligned tab(wide ? size_t(mrt) * (KC / 8) * sizeof(int32_t) : 0);
        int16_t* abuf = ab.as<int16_t>(); int64_t* acc = cb.as<int64_t>(); int32_t* tabuf = tab.as<int32_t>();
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (long long tile = 0; tile < (long long)ntile; ++tile) {
            const size_t g0 = size_t(tile) * grp, gm = std::min(grp, M - g0);
            for (size_t jc = 0; jc < N; jc += NC) {
                const size_t nc = std::min(NC, N - jc);
                std::memset(acc, 0, gm * NC * sizeof(int64_t));
                for (size_t gs = 0; gs < gm; gs += size_t(mrt)) {                  // tiles of mrt rows inside the group
                const size_t i0 = g0 + gs, mr = std::min(size_t(mrt), gm - gs);
                for (size_t pc = 0; pc < K; pc += KC) {
                    const size_t len = std::min(KC, K - pc);
                    for (size_t i = 0; i < mr; ++i) {
                        fold_range<W, B>(tt, A.elem + (i0 + i) * A.el_stride, A.relcode + (i0 + i) * A.rel_stride, pc / 32, (pc + len) / 32, nch, abuf + i * kLda);
                        if (wide) expand_t(A.T, A.relcode + (i0 + i) * A.rel_stride, pc / B, (pc + len) / B, tabuf + i * (KC / 8));
                    }
                    for (size_t ii = 0; ii < mr;) {
                        const int sm = mr - ii >= 8 ? 8 : mr - ii >= 4 ? 4 : mr - ii >= 2 ? 2 : 1;
                        for (size_t jr = 0; jr < nc;) {
                            const int nr = (sm <= 4 && nc - jr >= 2) ? 2 : 1;
                            microa_dispatch<W, B>(sm, nr, abuf + ii * kLda, kLda, tabuf + ii * (KC / 8), KC / 8, xf + (jc + jr) * K + pc, K, mmv.data() + (jc + jr) * nch + pc / 32, nch, len / 32, acc + (gs + ii) * NC + jr, NC);
                            jr += size_t(nr);
                        }
                        ii += size_t(sm);
                    }
                }
                }
                if (out.scale) { emit_a(out, A.rowcode, M, N, g0, gm, jc, nc, acc, NC); continue; }
                for (size_t i = 0; i < gm; ++i) {
                    const int64_t qa = kQ.q[A.rowcode[g0 + i]];
                    for (size_t j = 0; j < nc; ++j) out.put((g0 + i) * N + jc + j, acc[i * NC + j], qa);
                }
            }
        }
    }
}
template <int W>
inline bool gemm_a_b(const View& A, const ActView& X, const Out& out) {
    switch (A.b) {
    case 8: gemm_a<W, 8>(A, X, out); return true;
    case 16: gemm_a<W, 16>(A, X, out); return true;
    case 32: gemm_a<W, 32>(A, X, out); return true;
    }
    return false;
}
template <int W>
inline bool gemm_b(const View& A, const ActView& X, const Out& out) {
    switch (A.b) {
    case 8: gemm<W, 8>(A, X, out); return true;
    case 16: gemm<W, 16>(A, X, out); return true;
    case 32: gemm<W, 32>(A, X, out); return true;
    }
    return false;
}
} // namespace fast
#endif

// All dot products of the rows of A (BSMF weights) with the rows of X (MF8 activations): out.put(i * N + j, acc, Q) for every output.
inline void gemm_out(const View& A, const ActView& X, const Out& out) {
    if (A.cols != X.cols) throw std::invalid_argument("operands differ in cols");
#if defined(__AVX2__)
    if (A.cols % 32 == 0 && A.rows && X.rows) {
        bool done = false;
        if (X.scale) { if (A.w == 4) done = fast::gemm_a_b<4>(A, X, out); else if (A.w == 6) done = fast::gemm_a_b<6>(A, X, out); else done = fast::gemm_a_b<8>(A, X, out); }
        else if (A.w == 4) done = fast::gemm_b<4>(A, X, out); else if (A.w == 6) done = fast::gemm_b<6>(A, X, out); else done = fast::gemm_b<8>(A, X, out);
        if (done) return;
    }
#endif
    gemm_ref(A, X, out);
}
// Exact results acc Q (128-bit integers), M x N.
inline void gemm_exact(const View& A, const ActView& X, i128* out) { Out o; o.exact = out; gemm_out(A, X, o); }
// MF16-U codes (output scale 2^ko), M x N: one rounding of the exact result.
inline void gemm_mf16(const View& A, const ActView& X, int ko, uint16_t* codes) {
    Out o; o.code = codes; mf16_scales(A.t, X.kx, ko, o.mt, o.E); gemm_out(A, X, o);
}
// MF16-A: codes Y[n][m] (N rows of mf16a_ystride(M) uint16) and the scale bytes of the blocks of 32 outputs (N rows of mf16a_sstride(M) bytes); the exact results acc Q (M x N) on request.
inline void gemm_mf16a(const View& A, const ActView& X, int ko, uint16_t* codes, uint8_t* scales, i128* exact = nullptr) {
    Out o; o.code = codes; o.scale = scales; o.exact = exact; o.ystride = mf16a_ystride(A.rows); o.sstride = mf16a_sstride(A.rows);
    mf16_scales(A.t, X.kx, ko, o.mt, o.E); gemm_out(A, X, o);
}
} // namespace bsmf
#endif // BSMF_HPP
