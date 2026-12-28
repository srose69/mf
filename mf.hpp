// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Ivan K. (Simple Rose)
// MF | core: formats, codecs, packed tensor, exact epilogue, reference GEMM
// C++17, GCC / Clang with __int128, and nvcc (MF_HD functions run on the device).
// Usage: #include "mf.hpp"; the rest: quant.hpp, gemv.hpp, gemm.hpp, *.cuh.
//
// Semantics: exact accumulation, a single RN-TZ rounding into the destination format.
//   D = Q_dst(alpha * A * B^T + beta * C),  A: M x K, B: N x K, D, C: M x N, row-major.
// B is stored as N x K, so K is contiguous in both operands.
//
// Tensor element: 2^scale * dec(code) * 2^-h [* S_b], where
//   scale  - integer exponent of the whole tensor, -160 .. +160;
//   S_b    - optional block multiplier: one MF16-U code per `block` elements of a row,
//            S_b = dec(MF16-U, code) * 2^-13. Blocks run along cols; block=0 means no blocks.
// Block arithmetic is exact too: sum_b (Isa*Isb) * (sum_k Ia*Ib), no bits lost.
//
// Q/U are encoded and decoded arithmetically; values are never converted to float.
// Special inputs: an FP infinity saturates to the largest code (flag OF), an FP NaN becomes code 0 (flag NV).
// No code of an MF format is an infinity or a NaN, so decoded values are always finite.
#ifndef MF_CORE_HPP
#define MF_CORE_HPP
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#if !defined(__SIZEOF_INT128__)
#error "MF requires a compiler with 128-bit integer support"
#endif
#if defined(__CUDACC__)
#define MF_HD __host__ __device__
#else
#define MF_HD
#endif
#define MF_INL MF_HD inline

namespace mf {
using std::uint8_t; using std::uint16_t; using std::uint32_t; using std::uint64_t;
using std::int8_t; using std::int16_t; using std::int32_t; using std::int64_t; using std::size_t;
using u128 = unsigned __int128;
using i128 = __int128;

enum class Source : uint8_t { FP16, BF16, FP32 };
enum class Format : uint8_t {
    MF4_Q, MF4_U, MF6_Q, MF6_U, MF8_Q, MF8_U, MF16_Q, MF16_U,
    Count, Same = Count
};
enum Flag : unsigned { NV = 1, OF = 2, NX = 4, UF = 8 };
inline constexpr int auto_scale = 1000;
inline constexpr int min_scale = -160, max_scale = 160;
struct Result { uint32_t code; unsigned flags; };

constexpr bool is_qu(Format f) { return f <= Format::MF16_U; }
constexpr int bits_of(Format f) {
    switch (f) {
    case Format::MF4_Q: case Format::MF4_U: return 4;
    case Format::MF6_Q: case Format::MF6_U: return 6;
    case Format::MF8_Q: case Format::MF8_U: return 8;
    default: return 16;
    }
}
inline const char* name(Format f) {
    static const char* n[] = {"MF4-Q", "MF4-U", "MF6-Q", "MF6-U", "MF8-Q", "MF8-U", "MF16-Q", "MF16-U"};
    return int(f) < int(Format::Count) ? n[int(f)] : "?";
}

// ---------------------------------------------------------------- Q/U
// code = S1 | G*R + J, K = A[G] + J*D[G], X = (-1)^S1 * K * 2^-h.
struct QU {
    int w, h, logR, nG;
    int32_t A[32], D[32];
    int32_t kmax;
    uint32_t sign;
};
namespace detail {
template <int N>
constexpr QU make_qu(int w, int h, int logR, const int32_t (&d)[N]) {
    QU q{};
    q.w = w; q.h = h; q.logR = logR; q.nG = N; q.sign = 1u << (w - 1);
    int32_t a = 0;
    for (int g = 0; g < N; ++g) { q.A[g] = a; q.D[g] = d[g]; a += (int32_t(1) << logR) * d[g]; }
    q.kmax = a - d[N - 1];
    return q;
}
// Profile U: step D = 1 in the first H/2 + 1 ranges, 2 above (lattice integer K(m) = m + max(0, m - m0)).
// Profile Q: any positive integer step table, compiled in here (one example per width; MF4/6/8: the tables fitted to the
// mixture M1 of the paper, MF16: powers of two), used to exercise the table-driven decode.
inline constexpr int32_t D_MF4Q[] = {1, 2, 5, 12};
inline constexpr int32_t D_MF4U[] = {1, 1, 1, 2};
inline constexpr int32_t D_MF6Q[] = {1, 2, 2, 3, 4, 7, 12, 28};
inline constexpr int32_t D_MF6U[] = {1, 1, 1, 1, 1, 2, 2, 2};
inline constexpr int32_t D_MF8Q[] = {1, 1, 1, 2, 2, 2, 3, 3, 4, 5, 6, 8, 11, 16, 27, 64};
inline constexpr int32_t D_MF8U[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2};
inline constexpr int32_t D_MF16Q[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2,
    2, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4};
inline constexpr int32_t D_MF16U[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2};
} // detail
inline constexpr QU kQU[8] = {
    detail::make_qu(4, 2, 1, detail::D_MF4Q), detail::make_qu(4, 1, 1, detail::D_MF4U),
    detail::make_qu(6, 5, 2, detail::D_MF6Q), detail::make_qu(6, 3, 2, detail::D_MF6U),
    detail::make_qu(8, 8, 3, detail::D_MF8Q), detail::make_qu(8, 5, 3, detail::D_MF8U),
    detail::make_qu(16, 14, 10, detail::D_MF16Q), detail::make_qu(16, 13, 10, detail::D_MF16U)};
static_assert(kQU[0].kmax == 28 && kQU[1].kmax == 8 && kQU[2].kmax == 208 && kQU[3].kmax == 42 &&
              kQU[4].kmax == 1184 && kQU[5].kmax == 182 && kQU[6].kmax == 87036 &&
              kQU[7].kmax == 48126, "Kmax of the step tables");
inline const QU& qu(Format f) {
    if (!is_qu(f)) throw std::invalid_argument("not a Q/U format");
    return kQU[int(f)];
}
// h of the MF16-U lattice used for block scales.
inline constexpr int scale_h = 13;
inline constexpr Format scale_format = Format::MF16_U;
static_assert(scale_h == kQU[7].h, "block scale exponent equals the lattice exponent of its format");

MF_INL int32_t qu_mag(const QU& q, uint32_t code) {
    uint32_t m = code & (q.sign - 1), g = m >> q.logR, j = m & ((1u << q.logR) - 1);
    return q.A[g] + int32_t(j) * q.D[g];
}
MF_INL int32_t qu_dec(const QU& q, uint32_t code) {
    int32_t k = qu_mag(q, code);
    return (code & q.sign) ? -k : k;
}

// |x| in units of the target lattice 2^-h: twice = floor(2|x|), sticky = nonzero remainder.
struct Key { uint64_t twice; bool sticky; };
MF_INL unsigned bit_width(u128 v) {
    uint64_t hi = uint64_t(v >> 64), lo = uint64_t(v);
    if (hi) return 128u - unsigned(__builtin_clzll(hi));
    return lo ? 64u - unsigned(__builtin_clzll(lo)) : 0u;
}
// Saturating the key is safe: every grid has Kmax < 2^17 (the largest is MF16-Q, 87036).
MF_INL Key make_key(u128 x, int shift) {
    if (!x) return {0, false};
    if (shift >= 0) {
        if (shift >= 64 || x > (u128(UINT64_MAX) >> shift)) return {UINT64_MAX, true};
        return {uint64_t(x << shift), false};
    }
    int n = -shift;
    if (n >= 128) return {0, true};
    u128 a = x >> n;
    if (a > UINT64_MAX) return {UINT64_MAX, true};
    return {uint64_t(a), x != (a << n)};
}
// Rounding of a key: nearest node, ties go to the smaller magnitude. A value that rounds to magnitude 0 keeps its sign (-0, flag UF).
MF_INL Result qu_encode(const QU& q, Key k, bool neg) {
    const uint32_t sgn = neg ? q.sign : 0u;
    const uint64_t kmax2 = 2ull * uint64_t(q.kmax);
    if (k.twice > kmax2 || (k.twice == kmax2 && k.sticky)) return {sgn | (q.sign - 1), OF | NX};
    int lo = 0, hi = q.nG - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (2ull * uint64_t(q.A[mid]) <= k.twice) lo = mid; else hi = mid - 1;
    }
    const uint64_t rem2 = k.twice - 2ull * uint64_t(q.A[lo]), d2 = 2ull * uint64_t(q.D[lo]);
    uint64_t j = rem2 / d2, r2 = rem2 - j * d2;
    const bool up = r2 > uint64_t(q.D[lo]) || (r2 == uint64_t(q.D[lo]) && k.sticky);
    const uint32_t mag = (uint32_t(lo) << q.logR) + uint32_t(j) + (up ? 1u : 0u);
    const bool inexact = k.sticky || r2 != 0;
    return {sgn | mag, inexact ? (NX | (mag ? 0u : unsigned(UF))) : 0u};
}
// Exact rational |x| = P/T in units of 2^-h. Requires P, T < 2^124.
MF_INL Result qu_encode_ratio(const QU& q, u128 P, u128 T, bool neg) {
    if (P > u128(q.kmax) * T) return {(neg ? q.sign : 0u) | (q.sign - 1), OF | NX};
    u128 n = P << 1;
    return qu_encode(q, Key{uint64_t(n / T), (n % T) != 0}, neg);
}

// ---------------------------------------------------------------- FP inputs and outputs
enum Kind : uint8_t { Finite, Inf, NaN };
struct Input { uint32_t m; int q; bool neg; Kind kind; };
MF_INL Input split(uint32_t u, Source t) {
    const int f = t == Source::FP16 ? 10 : t == Source::BF16 ? 7 : 23;
    const int bias = t == Source::FP16 ? 15 : 127;
    const int sb = t == Source::FP32 ? 31 : 15;
    const uint32_t emax = (1u << (sb - f)) - 1;
    uint32_t e = (u >> f) & emax, m = u & ((1u << f) - 1);
    bool neg = ((u >> sb) & 1) != 0;
    if (e == emax) return {0, 0, neg, m ? NaN : Inf};
    return {m + (e ? (1u << f) : 0u), int(e > 1 ? e : 1) - bias - f, neg, Finite};
}
// RNE rounding into FP16/BF16/FP32: value = m * 2^q.
MF_INL Result out_float(u128 m, bool neg, int q, Source t) {
    const int f = t == Source::FP16 ? 10 : t == Source::BF16 ? 7 : 23;
    const int bias = t == Source::FP16 ? 15 : 127;
    const uint32_t s = neg ? (t == Source::FP32 ? 0x80000000u : 0x8000u) : 0u;
    const uint32_t infinity = uint32_t(2 * bias + 1) << f;
    if (!m) return {s, 0};
    int e = int(bit_width(m)) - 1 + q;
    if (e < 1 - bias) e = 1 - bias;
    if (e > bias) return {s | infinity, OF | NX};
    Key k = make_key(m, q - e + f + 1);
    uint32_t z = uint32_t(k.twice >> 1);
    unsigned fl = (k.twice & 1) || k.sticky ? unsigned(NX) : 0u;
    if ((k.twice & 1) && (k.sticky || (z & 1))) ++z;
    if (z == (2u << f)) { z >>= 1; ++e; }
    if (e > bias) return {s | infinity, OF | NX};
    if (z < (1u << f)) return {s | z, fl ? unsigned(UF | NX) : 0u};
    return {s | (uint32_t(e + bias) << f) | (z - (1u << f)), fl};
}

// ---------------------------------------------------------------- values
struct Value { int64_t i = 0; bool neg = false; };
// Common interface: integer lattice 2^-h, decode (always finite), encode, results for special inputs.
inline int lattice_h(Format f) { return qu(f).h; }
inline Value decode(Format f, uint32_t code) {
    const QU& q = qu(f);
    return {qu_dec(q, code), (code & q.sign) != 0};
}
inline Result encode_key(Format f, Key k, bool neg) { return qu_encode(qu(f), k, neg); }
// Result for an FP infinity (saturation, flag OF) or NaN (code 0, flag NV) at the input.
inline Result special_result(Format f, Kind k, bool neg) {
    const QU& q = qu(f);
    if (k == NaN) return {0, NV};
    return {(neg ? q.sign : 0u) | (q.sign - 1), OF};
}

namespace detail {
inline int checked_scale(int s) {
    if (s < min_scale || s > max_scale) throw std::invalid_argument("scale outside [-160,160]");
    return s;
}
inline size_t count(size_t m, size_t n) {
    if (n && m > std::numeric_limits<size_t>::max() / n) throw std::length_error("shape overflow");
    return m * n;
}
inline Format checked_format(Format f) {
    if (!is_qu(f)) throw std::invalid_argument("tensor format must be one of the eight Q/U formats");
    return f;
}
} // detail

// Single word: FP -> MF and MF -> FP (MF value = decode * 2^scale).
inline Result convert(uint32_t word, Source from, Format to, int scale = 0) {
    Input v = split(word, from);
    detail::checked_scale(scale);
    if (v.kind != Finite) return special_result(to, v.kind, v.neg);
    return encode_key(to, make_key(v.m, v.q + lattice_h(to) - scale + 1), v.neg);
}
inline Result convert(uint32_t code, Format from, Source to, int scale = 0) {
    Value v = decode(from, code);
    int q = detail::checked_scale(scale) - lattice_h(from);
    return out_float(u128(v.i < 0 ? -v.i : v.i), v.neg, q, to);
}

// ---------------------------------------------------------------- Tensor
template <class T, size_t Al = 64>
struct AlignedAlloc {
    using value_type = T;
    AlignedAlloc() = default;
    template <class U> AlignedAlloc(const AlignedAlloc<U, Al>&) {}
    template <class U> struct rebind { using other = AlignedAlloc<U, Al>; };
    T* allocate(size_t n) { return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t(Al))); }
    void deallocate(T* p, size_t) { ::operator delete(p, std::align_val_t(Al)); }
    template <class U> bool operator==(const AlignedAlloc<U, Al>&) const { return true; }
    template <class U> bool operator!=(const AlignedAlloc<U, Al>&) const { return false; }
};
template <class T> using aligned_vector = std::vector<T, AlignedAlloc<T, 64>>;
constexpr size_t round_up(size_t v, size_t m) { return (v + m - 1) / m * m; }

// Memory layout (the quantizer emits exactly this, kernels rely on it):
//   - data() is 64-byte aligned; every row starts at a multiple of 16 bytes: row_bytes() = round_up(pcols*W/8, 16);
//   - pcols() = cols rounded up to a multiple of 32 (and of the block size); elements in [cols, pcols) are zero
//     codes (lattice 0), so kernels always process whole 32-element groups and need no K-tail code;
//   - block scale rows are padded to a multiple of 8 uint16 (16 bytes): bs_stride().
// The dense bit stream (rows back to back) is dense_bytes() / from_dense_bytes().
class Tensor {
    size_t rows_ = 0, cols_ = 0, num_ = 0, nblk_ = 0, pcols_ = 0, rowb_ = 0, bsstride_ = 0;
    Format fmt_ = Format::MF8_Q;
    int scale_ = 0, width_ = 8, block_ = 0;
    aligned_vector<uint8_t> data_;  // rows * row_bytes + 64 zero bytes (SIMD over-reads stay inside)
    aligned_vector<uint16_t> bs_;   // MF16-U codes of the block scales, rows * bs_stride
public:
    unsigned flags = 0;
    Tensor() = default;
    Tensor(size_t rows, size_t cols, Format fmt, int scale = 0, int block = 0)
        : rows_(rows), cols_(cols), num_(detail::count(rows, cols)), fmt_(detail::checked_format(fmt)),
          scale_(detail::checked_scale(scale)), width_(bits_of(fmt)), block_(block) {
        if (block < 0) throw std::invalid_argument("block");
        size_t unit = 32;
        if (block) {
            if (block % 8) throw std::invalid_argument("block must be a multiple of 8");
            nblk_ = (cols + size_t(block) - 1) / size_t(block);
            bsstride_ = round_up(nblk_, 8);
            bs_.assign(detail::count(rows, bsstride_), 0);
            unit = size_t(block) % 32 ? size_t(block) * 32 / std::gcd(size_t(block), size_t(32)) : size_t(block);
        }
        pcols_ = round_up(cols, unit);
        rowb_ = round_up(pcols_ * size_t(width_) / 8, 16);
        data_.assign(detail::count(rows, rowb_) + 64, 0);
    }
    // Dense stream: ceil(rows*cols*W/8) bytes, unused high bits of the last byte are zero.
    static Tensor from_dense_bytes(size_t rows, size_t cols, Format f, const std::vector<uint8_t>& bytes, int scale = 0) {
        Tensor t(rows, cols, f, scale);
        const size_t n = t.num_ * size_t(t.width_);
        if (bytes.size() != n / 8 + (n % 8 ? 1 : 0)) throw std::invalid_argument("byte count");
        if (n % 8 && (bytes.back() >> (n % 8))) throw std::invalid_argument("nonzero padding");
        for (size_t i = 0; i < t.num_; ++i) {
            size_t bit = i * size_t(t.width_), j = bit >> 3;
            uint32_t v = uint32_t(bytes[j]) | (j + 1 < bytes.size() ? uint32_t(bytes[j + 1]) << 8 : 0u) |
                         (j + 2 < bytes.size() ? uint32_t(bytes[j + 2]) << 16 : 0u);
            t.set(i, (v >> (bit & 7)) & ((1u << t.width_) - 1));
        }
        return t;
    }
    std::vector<uint8_t> dense_bytes() const {
        const size_t n = num_ * size_t(width_);
        std::vector<uint8_t> out(n / 8 + (n % 8 ? 1 : 0), 0);
        uint64_t buf = 0; int have = 0; size_t o = 0;
        for (size_t i = 0; i < num_; ++i) {
            buf |= uint64_t(get(i)) << have; have += width_;
            while (have >= 8) { out[o++] = uint8_t(buf); buf >>= 8; have -= 8; }
        }
        if (have) out[o] = uint8_t(buf);
        return out;
    }
    size_t rows() const { return rows_; }
    size_t cols() const { return cols_; }
    size_t size() const { return num_; }
    size_t pcols() const { return pcols_; }
    size_t row_bytes() const { return rowb_; }
    size_t storage_bytes() const { return rows_ * rowb_; }
    Format format() const { return fmt_; }
    int scale() const { return scale_; }
    int width() const { return width_; }
    int block() const { return block_; }
    size_t blocks_per_row() const { return nblk_; }
    size_t bs_stride() const { return bsstride_; }
    const uint8_t* data() const { return data_.data(); }
    uint8_t* data() { return data_.data(); }
    const uint8_t* row(size_t r) const { return data_.data() + r * rowb_; }
    uint8_t* row(size_t r) { return data_.data() + r * rowb_; }
    const uint16_t* block_scales() const { return bs_.data(); }
    uint16_t* block_scales() { return bs_.data(); }
    const uint16_t* block_scales_row(size_t r) const { return bs_.data() + r * bsstride_; }
    uint16_t bscale(size_t r, size_t b) const { return bs_[r * bsstride_ + b]; }
    void set_bscale(size_t r, size_t b, uint16_t code) { bs_[r * bsstride_ + b] = code; }
    uint32_t get(size_t r, size_t k) const {
        if (r >= rows_ || k >= cols_) throw std::out_of_range("MF element");
        size_t bit = r * rowb_ * 8 + k * size_t(width_), j = bit >> 3;
        uint32_t v = uint32_t(data_[j]) | uint32_t(data_[j + 1]) << 8 | uint32_t(data_[j + 2]) << 16;
        return (v >> (bit & 7)) & ((1u << width_) - 1);
    }
    void set(size_t r, size_t k, uint32_t code) {
        if (r >= rows_ || k >= cols_ || code >= (1u << width_)) throw std::out_of_range("MF element/code");
        size_t bit = r * rowb_ * 8 + k * size_t(width_), j = bit >> 3;
        unsigned s = unsigned(bit & 7);
        uint32_t mask = ((1u << width_) - 1) << s, x = code << s;
        for (int b = 0; b < 3; ++b) {
            uint32_t mb = (mask >> (8 * b)) & 255, xb = (x >> (8 * b)) & 255;
            if (mb) data_[j + size_t(b)] = uint8_t((data_[j + size_t(b)] & ~mb) | xb);
        }
    }
    uint32_t get(size_t i) const { // flat row-major index
        if (i >= num_) throw std::out_of_range("MF element");
        return get(i / cols_, i % cols_);
    }
    void set(size_t i, uint32_t code) {
        if (i >= num_) throw std::out_of_range("MF element");
        set(i / cols_, i % cols_, code);
    }
};

class Scalar { // finite BLAS coefficient m * 2^q
    int32_t m_; int q_;
public:
    Scalar(int32_t m = 1, int q = 0) : m_(m), q_(detail::checked_scale(q)) {}
    static Scalar from(uint32_t bits, Source s) {
        Input v = split(bits, s);
        if (v.kind != Finite) throw std::invalid_argument("nonfinite BLAS coefficient");
        return Scalar(v.neg ? -int32_t(v.m) : int32_t(v.m), v.q);
    }
    static Scalar fp16(uint16_t b) { return from(b, Source::FP16); }
    static Scalar bf16(uint16_t b) { return from(b, Source::BF16); }
    static Scalar fp32(float f) { uint32_t b; std::memcpy(&b, &f, 4); return from(b, Source::FP32); }
    int32_t m() const { return m_; }
    int q() const { return q_; }
};
enum class Kernel { Auto, Reference };
struct Options {
    Format out = Format::Same; // Same = format of A
    int scale = 0;             // output exponent, independent of A and B
    Scalar alpha{1}, beta{1};
    Kernel kernel = Kernel::Auto;
};

// ---------------------------------------------------------------- exact epilogue
namespace detail {
// Unsigned number on the grid 2^-base. Covers q in [-640, 704) and 160 significant bits.
struct Wide {
    static constexpr int base = 640, words = 24;
    std::array<uint64_t, words> a{};
    Wide(u128 v, int32_t factor, int q) {
        uint64_t m = uint64_t(factor < 0 ? -int64_t(factor) : int64_t(factor));
        u128 p = u128(uint64_t(v)) * m;
        u128 t = (v >> 64) * m + (p >> 64);
        uint64_t chunk[3] = {uint64_t(p), uint64_t(t), uint64_t(t >> 64)};
        int j = (q + base) / 64, s = (q + base) % 64;
        for (int i = 0; i < 3; i++) {
            a[size_t(j + i)] |= chunk[i] << s;
            if (s) a[size_t(j + i + 1)] |= chunk[i] >> (64 - s);
        }
    }
    int compare(const Wide& b) const {
        for (int i = words - 1; i >= 0; --i) if (a[size_t(i)] != b.a[size_t(i)]) return a[size_t(i)] > b.a[size_t(i)] ? 1 : -1;
        return 0;
    }
    void combine(const Wide& b, bool minus) {
        uint64_t carry = minus;
        for (size_t i = 0; i < size_t(words); ++i) {
            u128 t = u128(a[i]) + (minus ? ~b.a[i] : b.a[i]) + carry;
            a[i] = uint64_t(t); carry = uint64_t(t >> 64);
        }
    }
    Key get_key(int shift) const {
        int pos = base - shift, j = pos / 64, s = pos % 64;
        bool sticky = false;
        for (int i = 0; i < j; i++) sticky |= a[size_t(i)] != 0;
        uint64_t v = a[size_t(j)] >> s;
        if (s) {
            sticky |= (a[size_t(j)] << (64 - s)) != 0;
            v |= a[size_t(j + 1)] << (64 - s);
            if ((a[size_t(j + 1)] >> s) != 0) return {UINT64_MAX, true};
        }
        for (int i = j + 1 + (s != 0); i < words; i++) if (a[size_t(i)]) return {UINT64_MAX, true};
        return {v, sticky};
    }
};
inline u128 mag128(i128 x) { return x < 0 ? u128(0) - u128(x) : u128(x); }
} // detail

// Dot product result: the exact sum and its sign (the sign of a zero sum is negative only if every product is -0).
struct Dot { i128 sum = 0; bool neg = false; };

// D = Q_dst(alpha*dot*2^qdot + beta*C[idx]). use_dot: the product term is present (alpha != 0, K > 0).
inline Result finish(const Dot& d, int qdot, const Options& opt, Format dst, const Tensor* c,
                     size_t idx, bool use_dot) {
    Value v; const bool use_c = c && opt.beta.m() != 0;
    if (use_c) v = decode(c->format(), c->get(idx));
    bool sd = d.neg ^ (opt.alpha.m() < 0), sc = v.neg ^ (opt.beta.m() < 0);
    const uint32_t zero_neg = qu(dst).sign;
    if (!d.sum && !v.i) {
        bool nz = use_dot ? (sd && (!use_c || sc)) : (use_c && sc);
        return {nz ? zero_neg : 0u, 0};
    }
    const int shift = lattice_h(dst) - opt.scale + 1;
    const int qa = qdot + opt.alpha.q();
    if (!v.i && (opt.alpha.m() == 1 || opt.alpha.m() == -1))
        return encode_key(dst, make_key(detail::mag128(d.sum), qa + shift), sd);
    detail::Wide x(detail::mag128(d.sum), opt.alpha.m(), qa);
    if (v.i) {
        detail::Wide y(detail::mag128(v.i), opt.beta.m(), c->scale() - lattice_h(c->format()) + opt.beta.q());
        if (sd == sc) x.combine(y, false);
        else {
            int order = x.compare(y);
            if (!order) return {0, 0};
            if (order < 0) { std::swap(x, y); sd = sc; }
            x.combine(y, true);
        }
    }
    return encode_key(dst, x.get_key(shift), sd);
}

// ---------------------------------------------------------------- reference GEMM
// Slow and literal: any format and block size. The reference for the fast paths, and their fallback.
namespace ref {
struct Mat {
    size_t rows = 0, cols = 0, nb = 0;
    int q = 0, block = 0;
    std::vector<int64_t> data;       // integer lattice I
    std::vector<uint8_t> meta;       // bit 0 = sign (zeros too)
    std::vector<int64_t> bs;         // block scale lattice, rows x nb
    std::vector<uint8_t> bsneg;
    Mat(const Tensor& t) : rows(t.rows()), cols(t.cols()), nb(t.blocks_per_row()), block(t.block()),
        data(t.size()), meta(t.size()) {
        q = t.scale() - lattice_h(t.format()) - (block ? scale_h : 0);
        for (size_t i = 0; i < rows; ++i) for (size_t k = 0; k < cols; ++k) {
            Value v = decode(t.format(), t.get(i * cols + k));
            data[i * cols + k] = v.i; meta[i * cols + k] = uint8_t(v.neg);
        }
        if (block) {
            const QU& sq = qu(scale_format);
            bs.resize(rows * nb); bsneg.resize(rows * nb);
            for (size_t i = 0; i < rows * nb; ++i) {
                uint32_t c = t.bscale(i / nb, i % nb);
                bs[i] = qu_dec(sq, c); bsneg[i] = (c & sq.sign) != 0;
            }
        }
    }
    bool sign(size_t row, size_t k) const { // element sign including the block scale sign
        bool s = meta[row * cols + k] & 1;
        return block ? (s ^ bsneg[row * nb + k / size_t(block)]) : s;
    }
};
// -0 if every product is zero and negative (sign rule of zero sums).
inline bool minus_zero(const Mat& a, size_t row, const Mat& b, size_t col) {
    if (!a.cols) return false;
    for (size_t k = 0; k < a.cols; ++k) {
        if (a.data[row * a.cols + k] && b.data[col * b.cols + k]) return false;
        if (!(a.sign(row, k) ^ b.sign(col, k))) return false;
    }
    return true;
}
inline Dot dot(const Mat& a, size_t row, const Mat& b, size_t col) {
    i128 acc = 0;
    const size_t n = a.cols, ai = row * n, bi = col * n;
    if (a.block) {
        const size_t blk = size_t(a.block);
        for (size_t k0 = 0, bb = 0; k0 < n; k0 += blk, ++bb) {
            i128 part = 0;
            for (size_t k = k0; k < std::min(n, k0 + blk); ++k) part += i128(a.data[ai + k]) * b.data[bi + k];
            acc += part * (a.bs[row * a.nb + bb] * b.bs[col * b.nb + bb]);
        }
    } else {
        for (size_t k = 0; k < n; ++k) acc += i128(a.data[ai + k]) * b.data[bi + k];
    }
    return {acc, acc < 0 || (!acc && minus_zero(a, row, b, col))};
}
inline void check_gemm(const Tensor& A, const Tensor& B, const Tensor* C) {
    if (A.cols() != B.cols() || (C && (C->rows() != A.rows() || C->cols() != B.rows())))
        throw std::invalid_argument("GEMM dimensions");
    if (A.cols() > UINT32_MAX) throw std::length_error("K > 2^32-1");
    if (A.block() != B.block() || (A.block() && A.cols() != B.cols()))
        throw std::invalid_argument("blocked operands must share the block size");
}
// Exact dot of every output element.
inline Tensor gemm(const Tensor& A, const Tensor& B, const Options& opt = {}, const Tensor* C = nullptr) {
    check_gemm(A, B, C);
    const size_t m = A.rows(), n = B.rows(), k = A.cols();
    Format f = opt.out == Format::Same ? A.format() : opt.out;
    Tensor y(m, n, f, opt.scale);
    if (!y.size()) return y;
    Mat a(A), b(B);
    const bool used = opt.alpha.m() != 0 && k != 0;
    std::vector<uint32_t> codes(y.size());
    unsigned flags = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:flags)
#endif
    for (long long i = 0; i < (long long)m; ++i) for (size_t j = 0; j < n; ++j) {
        Dot d = used ? dot(a, size_t(i), b, j) : Dot{};
        Result r = finish(d, a.q + b.q, opt, f, C, size_t(i) * n + j, used);
        codes[size_t(i) * n + j] = r.code; flags |= r.flags;
    }
    for (size_t i = 0; i < codes.size(); ++i) y.set(i, codes[i]);
    y.flags = flags;
    return y;
}
// FP output: A*B^T is rounded once (alpha = 1, no C).
inline unsigned gemm_float(const Tensor& A, const Tensor& B, Source to, uint32_t* out) {
    check_gemm(A, B, nullptr);
    Mat a(A), b(B);
    unsigned flags = 0;
    for (size_t i = 0; i < A.rows(); ++i) for (size_t j = 0; j < B.rows(); ++j) {
        Dot d = dot(a, i, b, j);
        Result r = out_float(detail::mag128(d.sum), d.neg, a.q + b.q, to);
        out[i * B.rows() + j] = r.code; flags |= r.flags;
    }
    return flags;
}
} // ref
} // namespace mf
#endif // MF_CORE_HPP
