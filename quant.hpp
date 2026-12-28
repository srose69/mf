// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ivan K. (Simple Rose)
// MF | quantizers, dequantizer, converters, unpacking into integer lattices
// Needs mf.hpp. OpenMP optional (-fopenmp); AVX2 via -mavx2 / -march=native.
//
//   quantize(x, rows, cols, fmt, scale)         single RN-TZ rounding, tensor scale
//   quantize_blocked(x, rows, cols, fmt, block) blocks of `block` row elements, MF16-U block scale
//   dequantize(t, out)                          float, single RNE rounding
//   requantize(t, fmt, scale)                   MF -> MF without intermediate floats
//
// Block quantization (Q/U): element = 2^scale * dec(code) * 2^-h * S_b, S_b is an MF16-U code (see mf.hpp).
// The tensor scale puts the largest S_b into (2, 4]: the relative spacing of MF16-U there is at most 0.012%; the
// largest representable scale is 5.87.
//
// Flags (Tensor::flags): quantize reports NV (NaN input), OF (FP infinity, or a value beyond the largest code), NX and UF; requantize OF, NX and UF;
// quantize_blocked NV and OF only. dequantize returns no flags: a finite code is +-inf in float when its value exceeds the FP32 range
// (tensor scales reach 160).
#ifndef MF_QUANT_HPP
#define MF_QUANT_HPP
#include "mf.hpp"
#include <cmath>
#include <memory>
#include <mutex>
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace mf {
inline int thread_count() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

// ---------------------------------------------------------------- code packing
namespace detail {
inline constexpr size_t kChunk = 4096; // multiple of 8: chunk borders fall on byte borders inside a row

// Writes `n` codes get(0..n-1) of width w starting at a byte border; touches only the bytes it owns.
template <class Get>
inline void pack_run(uint8_t* out, int w, size_t n, Get get) {
    uint64_t buf = 0; int have = 0;
    for (size_t i = 0; i < n; ++i) {
        buf |= uint64_t(get(i)) << have; have += w;
        while (have >= 8) { *out++ = uint8_t(buf); buf >>= 8; have -= 8; }
    }
    if (have) *out = uint8_t(buf);
}
// Parallel walk over (row, chunk of kChunk columns); body(row, first_col, len). Rows are 16-byte aligned,
// so tasks never share a byte. Padding elements in [cols, pcols) are never written and stay zero.
template <class Body>
inline void for_row_chunks(const Tensor& t, Body body) {
    const size_t cpr = (t.cols() + kChunk - 1) / kChunk;
    const long long tasks = (long long)(t.rows() * cpr);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (long long k = 0; k < tasks; ++k) {
        const size_t r = size_t(k) / cpr, c0 = size_t(k) % cpr * kChunk;
        body(r, c0, std::min(kChunk, t.cols() - c0));
    }
}
inline double pow2(int e) { return std::ldexp(1.0, e); }
} // detail

// ---------------------------------------------------------------- tensor scale
// Smallest exponent at which the finite peak of x does not saturate.
inline int pick_scale(Format f, Source type, uint32_t peak_bits) {
    Input p = split(peak_bits, type);
    int lo = min_scale, hi = max_scale;
    const int h = lattice_h(f);
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        Result r = encode_key(f, make_key(p.m, p.q + h - mid + 1), false);
        if (r.flags & OF) lo = mid + 1; else hi = mid;
    }
    return lo;
}

// ---------------------------------------------------------------- plain quantization (no blocks)
// The source is a function bits(i) -> uint32 of the given Source type. auto_scale is picked from the peak.
template <class Bits>
inline Tensor quantize_bits(Bits bits, size_t rows, size_t cols, Source type, Format f, int scale) {
    const size_t n = detail::count(rows, cols);
    if (scale == auto_scale) {
        uint32_t peak = 0; // magnitude order of binary16/binary32 matches the order of their unsigned codes
        const uint32_t mask = type == Source::FP32 ? 0x7fffffffu : 0x7fffu;
        for (size_t i = 0; i < n; ++i) {
            uint32_t b = bits(i) & mask;
            if (split(b, type).kind == Finite) peak = std::max(peak, b);
        }
        scale = peak ? pick_scale(f, type, peak) : 0;
    }
    Tensor t(rows, cols, f, scale);
    const int h = lattice_h(f);
    unsigned flags = 0;
    detail::for_row_chunks(t, [&](size_t r, size_t c0, size_t len) {
        unsigned fl = 0;
        detail::pack_run(t.row(r) + c0 * size_t(t.width()) / 8, t.width(), len, [&](size_t i) {
            Input v = split(bits(r * cols + c0 + i), type);
            Result r = v.kind != Finite ? special_result(f, v.kind, v.neg)
                                        : encode_key(f, make_key(v.m, v.q + h - scale + 1), v.neg);
            fl |= r.flags;
            return r.code;
        });
#ifdef _OPENMP
#pragma omp atomic
#endif
        flags |= fl;
    });
    t.flags = flags;
    return t;
}
inline Tensor quantize(const float* x, size_t rows, size_t cols, Format f, int scale = 0) {
    return quantize_bits([&](size_t i) { uint32_t b; std::memcpy(&b, x + i, 4); return b; },
                         rows, cols, Source::FP32, f, scale);
}
inline Tensor quantize(const uint16_t* x, size_t rows, size_t cols, Source s, Format f, int scale = 0) {
    if (s == Source::FP32) throw std::invalid_argument("16-bit source expected");
    return quantize_bits([&](size_t i) { return uint32_t(x[i]); }, rows, cols, s, f, scale);
}

// ---------------------------------------------------------------- block quantization
enum class Search { Absmax, Mse };
struct QuantOptions {
    Search search = Search::Absmax; // Absmax: block max at the design point; Mse: search the scale per block, slower
    bool cover = true;              // round the scale up so the block peak is not clipped (formats whose design point is the grid maximum: MF4-U)
    int tensor_scale = auto_scale;  // tensor exponent; auto_scale picks it from the largest block
};

namespace detail {
// Encodes a float in units of unit = 2^(ts-h) * Is * 2^-13: fast path in double, exact fallback.
struct ScaledEncoder {
    const QU& q;
    int ts; int64_t is;
    double inv, ad[33], dd[32], kmaxd;
    ScaledEncoder(const QU& qq, int tscale, int64_t Is) : q(qq), ts(tscale), is(Is) {
        inv = is ? pow2(q.h + scale_h - ts) / double(is) : 0.0;
        for (int g = 0; g < q.nG; ++g) { ad[g] = q.A[g]; dd[g] = q.D[g]; }
        kmaxd = q.kmax;
    }
    Result exact(float x, bool neg) const {
        uint32_t b; std::memcpy(&b, &x, 4);
        Input v = split(b, Source::FP32);
        int e1 = v.q + q.h + scale_h - ts;
        if (e1 > 60) return {(neg ? q.sign : 0u) | (q.sign - 1), OF | NX};
        if (e1 < -60) return {neg ? q.sign : 0u, v.m ? unsigned(UF | NX) : 0u};
        u128 P = u128(v.m) << (e1 > 0 ? e1 : 0), T = u128(is) << (e1 < 0 ? -e1 : 0);
        return qu_encode_ratio(q, P, T, neg);
    }
    Result operator()(float x) const {
        const bool neg = std::signbit(x);
        if (std::isnan(x)) return {0, NV};
        if (!is) return {neg ? q.sign : 0u, 0};
        if (std::isinf(x)) return {(neg ? q.sign : 0u) | (q.sign - 1), OF};
        const double u = std::fabs(double(x)) * inv, tol = 1e-12 * std::max(u, 1.0);
        if (u > kmaxd + tol) return {(neg ? q.sign : 0u) | (q.sign - 1), OF | NX};
        if (u >= kmaxd - tol) return exact(x, neg);
        int lo = 0, hi = q.nG - 1;
        while (lo < hi) { int mid = (lo + hi + 1) >> 1; if (ad[mid] <= u) lo = mid; else hi = mid - 1; }
        const double rem = u - ad[lo], j = std::floor(rem / dd[lo]), diff = 2.0 * (rem - j * dd[lo]) - dd[lo];
        if (std::fabs(diff) <= tol) return exact(x, neg);
        const uint32_t mag = (uint32_t(lo) << q.logR) + uint32_t(j) + (diff > 0 ? 1u : 0u);
        return {(neg ? q.sign : 0u) | mag, 0};
    }
    // Sum of squared block error in units of unit^2 (used to pick the clip level).
    double sse(const float* x, size_t n) const {
        double s = 0;
        for (size_t i = 0; i < n; ++i) {
            double u = std::fabs(double(x[i])) * inv;
            if (!std::isfinite(u)) continue;
            double node = double(qu_mag(q, (*this)(x[i]).code & (q.sign - 1)));
            s += (u - node) * (u - node);
        }
        return s;
    }
};
// Ideal scale -> nearest MF16-U code (and, with cover, not below the peak).
inline uint16_t scale_code(double s_ideal, double amax_units, const QU& sq, bool cover, double kmax_unit_scale) {
    float sf = float(s_ideal);
    uint32_t b; std::memcpy(&b, &sf, 4);
    Result r = convert(b, Source::FP32, scale_format, 0);
    uint32_t c = r.code;
    if (cover && (c & (sq.sign - 1)) < sq.sign - 1) {
        // S such that the kmax node covers amax
        double s_node = double(qu_mag(sq, c)) * pow2(-scale_h);
        if (s_node * kmax_unit_scale < amax_units) ++c;
    }
    return uint16_t(c);
}
} // detail

// x: rows x cols; src(i) -> float (flat index). Q/U formats; block is a multiple of 8.
template <class Load>
inline Tensor quantize_blocked_impl(Load src, size_t rows, size_t cols, Format f, int block, QuantOptions opt) {
    if (block <= 0 || block % 8) throw std::invalid_argument("block must be a positive multiple of 8");
    const QU& q = qu(f);
    const QU& sq = qu(scale_format);
    const size_t nb = (cols + size_t(block) - 1) / size_t(block);
    const double gridmax = double(q.kmax) * detail::pow2(-q.h); // |X| of the largest node at S=1, tensor scale 0
    std::vector<float> amax(rows * nb);
    const long long nbl = (long long)(rows * nb);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (long long b = 0; b < nbl; ++b) {
        size_t r = size_t(b) / nb, k0 = (size_t(b) % nb) * size_t(block), k1 = std::min(cols, k0 + size_t(block));
        float m = 0;
        for (size_t k = k0; k < k1; ++k) { float v = std::fabs(src(r * cols + k)); if (std::isfinite(v)) m = std::max(m, v); }
        amax[size_t(b)] = m;
    }
    // Design point: wide grids (MF8, MF16) are tuned for N(0,1) and coarse near their maximum, so the block
    // maximum is placed at value vstar = min(grid max, 4), leaving cstar = gridmax / vstar of headroom.
    const double vstar = std::min(gridmax, 4.0), cstar = gridmax / vstar;
    int ts = opt.tensor_scale;
    if (ts == auto_scale) {
        float top = 0;
        for (float a : amax) top = std::max(top, a);
        ts = top > 0 ? int(std::ceil(std::log2(double(top) * cstar / gridmax))) - 2 : 0;
        ts = std::max(min_scale, std::min(max_scale, ts));
    }
    Tensor t(rows, cols, f, ts, block);
    std::vector<uint16_t> codes(rows * cols);
    unsigned flags = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:flags)
#endif
    for (long long b = 0; b < nbl; ++b) {
        size_t r = size_t(b) / nb, k0 = (size_t(b) % nb) * size_t(block), k1 = std::min(cols, k0 + size_t(block));
        std::vector<float> xs(k1 - k0);
        for (size_t k = k0; k < k1; ++k) xs[k - k0] = src(r * cols + k);
        const double am = amax[size_t(b)];
        uint16_t sc = 0x2000; // 1.0 for an all-zero block
        if (am > 0) {
            // unit = 2^(ts-h) * S;  kmax * unit >= amax  =>  S >= amax / (gridmax * 2^ts)
            const double kscale = gridmax * detail::pow2(ts); // |X| of node kmax at S = 1
            const double s_ideal = am / kscale;               // S that puts the block maximum on the grid maximum
            sc = detail::scale_code(s_ideal * cstar, am, sq, opt.cover && cstar == 1.0, kscale);
            if (opt.search == Search::Mse) {
                auto cost = [&](double c, uint16_t& code) {
                    code = detail::scale_code(s_ideal * c, am, sq, false, kscale);
                    int64_t is = qu_dec(sq, code);
                    if (is <= 0) return -1.0;
                    detail::ScaledEncoder enc(q, ts, is);
                    return enc.sse(xs.data(), xs.size()) * double(is) * double(is);
                };
                double best = -1, bc = 1; uint16_t bcode = sc;
                auto try_c = [&](double c) {
                    uint16_t code; double e = cost(c, code);
                    if (e >= 0 && (best < 0 || e < best)) { best = e; bc = c; bcode = code; }
                };
                const int imax = int(std::floor(std::log2(cstar))) + 2;
                for (int i = -3; i <= imax; ++i) try_c(std::ldexp(1.0, i));    // coarse: powers of two
                const double c0 = bc;
                for (int j : {-3, -2, -1, 1, 2, 3}) try_c(c0 * std::exp2(j / 4.0)); // fine: quarter octaves
                sc = bcode;
            }
        }
        t.set_bscale(r, size_t(b) % nb, sc);
        int64_t is = qu_dec(sq, sc);
        detail::ScaledEncoder enc(q, ts, is);
        for (size_t k = k0; k < k1; ++k) {
            Result res = enc(xs[k - k0]);
            codes[r * cols + k] = uint16_t(res.code);
            flags |= res.flags & (NV | OF);
        }
    }
    detail::for_row_chunks(t, [&](size_t r, size_t c0, size_t len) {
        detail::pack_run(t.row(r) + c0 * size_t(t.width()) / 8, t.width(), len,
                         [&](size_t i) { return uint32_t(codes[r * cols + c0 + i]); });
    });
    t.flags = flags;
    return t;
}
inline Tensor quantize_blocked(const float* x, size_t rows, size_t cols, Format f, int block = 32,
                               QuantOptions opt = {}) {
    return quantize_blocked_impl([&](size_t i) { return x[i]; }, rows, cols, f, block, opt);
}
inline Tensor quantize_blocked(const uint16_t* x, size_t rows, size_t cols, Source s, Format f,
                               int block = 32, QuantOptions opt = {}) {
    if (s == Source::FP32) throw std::invalid_argument("16-bit source expected");
    return quantize_blocked_impl([&](size_t i) {
        Input v = split(x[i], s);
        if (v.kind == NaN) return std::nanf("");
        if (v.kind == Inf) return v.neg ? -INFINITY : INFINITY;
        return float((v.neg ? -1.0 : 1.0) * double(v.m) * std::ldexp(1.0, v.q)); // exact for FP16/BF16 range
    }, rows, cols, f, block, opt);
}

// ---------------------------------------------------------------- dequantizer and requantizer
// Element as float: dec * 2^(scale - h) [* S_b]; double holds the product exactly, the cast is one RNE.
inline void dequantize(const Tensor& t, float* out) {
    const Format f = t.format();
    const int h = lattice_h(f);
    const size_t n = t.size();
    if (t.block()) {
        const QU& sq = qu(scale_format);
        const QU& q = qu(f);
        const double base = detail::pow2(t.scale() - h - scale_h);
        const size_t cols = t.cols(), blk = size_t(t.block());
        const long long rows = (long long)t.rows();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (long long r = 0; r < rows; ++r) for (size_t k = 0; k < cols; ++k) {
            double is = qu_dec(sq, t.bscale(size_t(r), k / blk));
            out[size_t(r) * cols + k] = float(double(qu_dec(q, t.get(size_t(r) * cols + k))) * is * base);
        }
        return;
    }
    const double base = detail::pow2(t.scale() - h);
    for (size_t i = 0; i < n; ++i) {
        out[i] = float(double(decode(f, t.get(i)).i) * base);
    }
}
inline std::vector<float> dequantize(const Tensor& t) {
    std::vector<float> v(t.size());
    dequantize(t, v.data());
    return v;
}
// MF -> MF: exact source value, one rounding by the destination rule.
inline Tensor requantize(const Tensor& t, Format dst, int scale = 0) {
    const Format f = t.format();
    const int hs = lattice_h(f), hd = lattice_h(dst);
    Tensor y(t.rows(), t.cols(), dst, scale);
    const size_t cols = t.cols(), blk = size_t(t.block());
    const QU* sq = t.block() ? &qu(scale_format) : nullptr;
    for (size_t i = 0; i < t.size(); ++i) {
        const Value v = decode(f, t.get(i));
        u128 m = detail::mag128(v.i);
        bool neg = v.neg;
        int q = t.scale() - hs;
        if (sq) {
            uint32_t c = t.bscale(i / cols, (i % cols) / blk);
            int64_t is = qu_dec(*sq, c);
            m *= u128(is < 0 ? -is : is); neg ^= (c & sq->sign) != 0 && is != 0; q -= scale_h;
        }
        const Result r = encode_key(dst, make_key(m, q + hd - scale + 1), neg);
        y.set(i, r.code); y.flags |= r.flags;
    }
    return y;
}

// ---------------------------------------------------------------- unpacking into integer lattices
// Lattice I = (-1)^S * K: int16 for MF4/MF6/MF8 (|I| <= 1184), int32 for MF16.
// src points at the byte where the first element starts (bit position is a multiple of 8). The SIMD loaders read up to 16 bytes
// past the last full group of 32 elements: src must lie in a Tensor row (rows are padded and the allocation has 64 bytes of slack)
// or in a buffer with that much slack.
namespace detail {
inline const int16_t* lut16(Format f) { // I by code for formats up to 8 bits wide
    static std::array<std::vector<int16_t>, 8> tab;
    static std::once_flag once;
    std::call_once(once, [] {
        for (int i = 0; i < 6; ++i) {
            const QU& q = kQU[i];
            tab[size_t(i)].resize(size_t(1) << q.w);
            for (uint32_t c = 0; c < (1u << q.w); ++c) tab[size_t(i)][c] = int16_t(qu_dec(q, c));
        }
    });
    return tab[size_t(int(f))].data();
}
} // detail

// Exactly n elements are read (ceil(n W / 8) bytes) and written.
inline void unpack_i16_scalar(Format f, const uint8_t* src, size_t n, int16_t* dst) {
    if (qu(f).w > 8) throw std::invalid_argument("MF4/MF6/MF8 only");
    const int16_t* lut = detail::lut16(f);
    switch (bits_of(f)) {
    case 4: {
        size_t i = 0;
        for (; i + 2 <= n; i += 2) { uint8_t b = src[i / 2]; dst[i] = lut[b & 15]; dst[i + 1] = lut[b >> 4]; }
        if (i < n) dst[i] = lut[src[i / 2] & 15];
    } break;
    case 6: {
        size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            const uint8_t* p = src + i / 4 * 3;
            uint32_t w = uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16;
            dst[i] = lut[w & 63]; dst[i + 1] = lut[(w >> 6) & 63]; dst[i + 2] = lut[(w >> 12) & 63]; dst[i + 3] = lut[w >> 18];
        }
        if (i < n) {                                                   // 1..3 codes: only the bytes that hold them
            const uint8_t* p = src + i / 4 * 3;
            uint32_t w = 0;
            for (size_t b = 0; b < (6 * (n - i) + 7) / 8; ++b) w |= uint32_t(p[b]) << (8 * b);
            for (size_t j = 0; i + j < n; ++j) dst[i + j] = lut[(w >> (6 * j)) & 63];
        }
    } break;
    default: for (size_t i = 0; i < n; ++i) dst[i] = lut[src[i]];
    }
}

#if defined(__AVX2__)
namespace detail { namespace simd {
// pshufb tables, duplicated into both register halves.
struct Ctx {
    __m128i lut4;           // MF4: int8 I by 4-bit code
    __m256i alo, ahi, dd;   // MF6/MF8: A[G] (low, high byte) and D[G] for G < 16
};
inline Ctx make_ctx(Format f) {
    const QU& q = qu(f);
    alignas(16) int8_t l4[16] = {}; alignas(16) uint8_t alo[16] = {}, ahi[16] = {}, dd[16] = {};
    if (q.w == 4) for (uint32_t c = 0; c < 16; ++c) l4[c] = int8_t(qu_dec(q, c));
    else for (int g = 0; g < q.nG && g < 16; ++g) { alo[g] = uint8_t(q.A[g]); ahi[g] = uint8_t(q.A[g] >> 8); dd[g] = uint8_t(q.D[g]); }
    auto dup = [](const uint8_t* t) { return _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(t))); };
    return {_mm_load_si128(reinterpret_cast<const __m128i*>(l4)), dup(alo), dup(ahi), dup(dd)};
}
// 16 codes in 16-bit lanes -> I (int16). K = A[G] + J*D[G], sign from the top code bit.
template <int W>
inline __m256i fin16(const Ctx& k, __m256i c) {
    constexpr int logR = W == 6 ? 2 : 3;
    const __m256i mag = _mm256_and_si256(c, _mm256_set1_epi16((1 << (W - 1)) - 1));
    const __m256i G = _mm256_srli_epi16(mag, logR);
    const __m256i J = _mm256_and_si256(mag, _mm256_set1_epi16((1 << logR) - 1));
    const __m256i iL = _mm256_or_si256(G, _mm256_set1_epi16(int16_t(0xFF00)));
    __m256i A = _mm256_shuffle_epi8(k.alo, iL);
    if (W == 8) A = _mm256_or_si256(A, _mm256_shuffle_epi8(k.ahi, _mm256_or_si256(_mm256_slli_epi16(G, 8), _mm256_set1_epi16(0x00FF))));
    const __m256i K = _mm256_add_epi16(A, _mm256_mullo_epi16(J, _mm256_shuffle_epi8(k.dd, iL)));
    const __m256i s = _mm256_srai_epi16(_mm256_slli_epi16(c, 16 - W), 15);
    return _mm256_sub_epi16(_mm256_xor_si256(K, s), s);
}
// 16 six-bit codes from 12 bytes: a two-byte word per code, shift by multiplication, narrow to 6 bits.
inline __m256i codes6x16(const uint8_t* p) {
    const __m256i v = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))),
                                              _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 6)), 1);
    const __m256i sh = _mm256_setr_epi8(0, 1, 0, 1, 1, 2, 2, 3, 3, 4, 3, 4, 4, 5, 5, 6,
                                        0, 1, 0, 1, 1, 2, 2, 3, 3, 4, 3, 4, 4, 5, 5, 6);
    const __m256i mul = _mm256_setr_epi16(1024, 16, 64, 256, 1024, 16, 64, 256, 1024, 16, 64, 256, 1024, 16, 64, 256);
    return _mm256_srli_epi16(_mm256_mullo_epi16(_mm256_shuffle_epi8(v, sh), mul), 10);
}
// 32 codes -> two registers of 16 int16 values, natural element order.
template <int W> inline void load32(const Ctx& k, const uint8_t* p, __m256i& v0, __m256i& v1);
template <> inline void load32<4>(const Ctx& k, const uint8_t* p, __m256i& v0, __m256i& v1) {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)), m = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_and_si128(raw, m), hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m);
    v0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(k.lut4, _mm_unpacklo_epi8(lo, hi)));
    v1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(k.lut4, _mm_unpackhi_epi8(lo, hi)));
}
template <> inline void load32<6>(const Ctx& k, const uint8_t* p, __m256i& v0, __m256i& v1) {
    v0 = fin16<6>(k, codes6x16(p)); v1 = fin16<6>(k, codes6x16(p + 12));
}
template <> inline void load32<8>(const Ctx& k, const uint8_t* p, __m256i& v0, __m256i& v1) {
    v0 = fin16<8>(k, _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))));
    v1 = fin16<8>(k, _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16))));
}
template <int W> inline void unpack_run(const Ctx& k, const uint8_t* p, size_t n, int16_t* dst) {
    for (size_t i = 0; i + 32 <= n; i += 32) {
        __m256i a, b;
        load32<W>(k, p + i * W / 8, a, b);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), a);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 16), b);
    }
}
// 32 codes -> one register of 32 int8 values (lattices with |I| <= 127: MF4-Q/U, MF6-U), natural order.
template <int W> inline __m256i load32i8(const Ctx& k, const uint8_t* p);
template <> inline __m256i load32i8<4>(const Ctx& k, const uint8_t* p) {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)), m = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_and_si128(raw, m), hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m);
    return _mm256_set_m128i(_mm_shuffle_epi8(k.lut4, _mm_unpackhi_epi8(lo, hi)),
                            _mm_shuffle_epi8(k.lut4, _mm_unpacklo_epi8(lo, hi)));
}
template <> inline __m256i load32i8<6>(const Ctx& k, const uint8_t* p) {
    const __m256i a = fin16<6>(k, codes6x16(p)), b = fin16<6>(k, codes6x16(p + 12));
    return _mm256_permute4x64_epi64(_mm256_packs_epi16(a, b), 0xD8);
}
template <int W> inline void unpack_run8(const Ctx& k, const uint8_t* p, size_t n, int8_t* dst) {
    for (size_t i = 0; i < n; i += 32)
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), load32i8<W>(k, p + i * W / 8));
}
}} // detail::simd
#endif

// True when every lattice integer fits int8: MF4-Q, MF4-U, MF6-U. Such formats run on int8 dot products.
inline bool is_i8(Format f) { return is_qu(f) && qu(f).kmax <= 127; }
inline void unpack_i8(Format f, const uint8_t* src, size_t n, int8_t* dst) {
    size_t body = 0;
#if defined(__AVX2__)
    body = n & ~size_t(31);
    const auto k = detail::simd::make_ctx(f);
    if (bits_of(f) == 4) detail::simd::unpack_run8<4>(k, src, body, dst);
    else detail::simd::unpack_run8<6>(k, src, body, dst);
#endif
    if (body < n) {
        std::vector<int16_t> tmp(n - body);
        unpack_i16_scalar(f, src + body * size_t(bits_of(f)) / 8, n - body, tmp.data());
        for (size_t i = 0; i < tmp.size(); ++i) dst[body + i] = int8_t(tmp[i]);
    }
}

// For MF4/MF6/MF8: n elements, the source starts on a byte boundary. Natural order.
inline void unpack_i16(Format f, const uint8_t* src, size_t n, int16_t* dst) {
#if defined(__AVX2__)
    const int w = bits_of(f);
    if (is_qu(f) && w <= 8) {
        const size_t body = n & ~size_t(31);
        const auto k = detail::simd::make_ctx(f);
        if (w == 4) detail::simd::unpack_run<4>(k, src, body, dst);
        else if (w == 6) detail::simd::unpack_run<6>(k, src, body, dst);
        else detail::simd::unpack_run<8>(k, src, body, dst);
        if (body < n) unpack_i16_scalar(f, src + body * size_t(w) / 8, n - body, dst + body);
        return;
    }
#endif
    unpack_i16_scalar(f, src, n, dst);
}
inline void unpack_i32(Format f, const uint8_t* src, size_t n, int32_t* dst) {
    const QU& q = qu(f);
    if (q.w == 16) { for (size_t i = 0; i < n; ++i) { uint16_t c; std::memcpy(&c, src + 2 * i, 2); dst[i] = qu_dec(q, c); } return; }
    std::vector<int16_t> tmp(n);
    unpack_i16(f, src, n, tmp.data());
    for (size_t i = 0; i < n; ++i) dst[i] = tmp[i];
}
} // namespace mf
#endif // MF_QUANT_HPP
