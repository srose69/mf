// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// MF | core: formats, codecs, packed tensor, exact epilogue, reference GEMM
// C++17, GCC / Clang with __int128, and nvcc (MF_HD functions run on the
// device). Usage: #include "mf/core/mf.hpp" (namespace mf::core); the rest:
// quant.hpp, gemv.hpp, gemm.hpp, *.cuh.
//
// Semantics: exact accumulation, a single RN-TZ rounding into the destination
// format.
//   D = Q_dst(alpha * A * B^T + beta * C),  A: M x K, B: N x K, D, C: M x N,
//   row-major.
// B is stored as N x K, so K is contiguous in both operands.
//
// Tensor element: 2^scale * dec(code) * 2^-h [* S_b], where
//   scale  - integer exponent of the whole tensor, -160 .. +160;
//   S_b    - optional block multiplier: one MF16-U code per `block` elements of
//   a row,
//            S_b = dec(MF16-U, code) * 2^-13. Blocks run along cols; block=0
//            means no blocks.
// Block arithmetic is exact too: sum_b (Isa*Isb) * (sum_k Ia*Ib), no bits lost.
//
// Q/U are encoded and decoded arithmetically; values are never converted to
// float. Special inputs: an FP infinity saturates to the largest code (flag
// OF), an FP NaN becomes code 0 (flag NV). No code of an MF format is an
// infinity or a NaN, so decoded values are always finite.
#ifndef MF_CORE_MF_HPP_
#define MF_CORE_MF_HPP_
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

namespace mf::core {
using std::int16_t;
using std::int32_t;
using std::int64_t;
using std::int8_t;
using std::size_t;
using std::uint16_t;
using std::uint32_t;
using std::uint64_t;
using std::uint8_t;
__extension__ using u128 =
    unsigned __int128;  // a GNU extension (GCC, Clang, nvcc): the exact sums
                        // need 128 bits
__extension__ using i128 = __int128;

enum class Source : uint8_t { kFP16, kBF16, kFP32 };
enum class Format : uint8_t {
  kMF4Q,
  kMF4U,
  kMF6Q,
  kMF6U,
  kMF8Q,
  kMF8U,
  kMF16Q,
  kMF16U,
  kCount,
  kSame = kCount
};
enum Flag : unsigned {
  kNv = 1,
  kOf = 2,
  kNx = 4,
  kUf = 8
};  // NOLINT(performance-enum-size): unsigned, so that OF | NX is the unsigned
    // of Result::flags
inline constexpr int kAutoScale = 1000;
inline constexpr int kMinScale = -160, kMaxScale = 160;
struct Result {
  uint32_t code;
  unsigned flags;
};

constexpr bool IsQu(Format f) { return f <= Format::kMF16U; }
constexpr int BitsOf(Format f) {
  switch (f) {
    case Format::kMF4Q:
    case Format::kMF4U:
      return 4;
    case Format::kMF6Q:
    case Format::kMF6U:
      return 6;
    case Format::kMF8Q:
    case Format::kMF8U:
      return 8;
    default:
      return 16;
  }
}
inline const char* Name(Format f) {
  static const char* n[] = {"MF4-Q", "MF4-U", "MF6-Q",  "MF6-U",
                            "MF8-Q", "MF8-U", "MF16-Q", "MF16-U"};
  return int(f) < int(Format::kCount) ? n[int(f)] : "?";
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
template <size_t kN>
constexpr QU MakeQu(int w, int h, int logR, const int32_t (&d)[kN]) {
  QU q{};
  q.w = w;
  q.h = h;
  q.logR = logR;
  q.nG = int(kN);
  q.sign = 1u << (w - 1);
  int32_t a = 0;
  for (size_t g = 0; g < kN; ++g) {
    q.A[g] = a;
    q.D[g] = d[g];
    a += (int32_t(1) << logR) * d[g];
  }
  q.kmax = a - d[kN - 1];
  return q;
}
// Profile U: step D = 1 in the first H/2 + 1 ranges, 2 above (lattice integer
// K(m) = m + max(0, m - m0)). Profile Q: any positive integer step table,
// compiled in here (one example per width; MF4/6/8: the tables fitted to the
// mixture M1 of the paper, MF16: powers of two), used to exercise the
// table-driven decode.
inline constexpr int32_t kDMF4Q[] = {1, 2, 5, 12};
inline constexpr int32_t kDMF4U[] = {1, 1, 1, 2};
inline constexpr int32_t kDMF6Q[] = {1, 2, 2, 3, 4, 7, 12, 28};
inline constexpr int32_t kDMF6U[] = {1, 1, 1, 1, 1, 2, 2, 2};
inline constexpr int32_t kDMF8Q[] = {1, 1, 1, 2, 2,  2,  3,  3,
                                     4, 5, 6, 8, 11, 16, 27, 64};
inline constexpr int32_t kDMF8U[] = {1, 1, 1, 1, 1, 1, 1, 1,
                                     1, 2, 2, 2, 2, 2, 2, 2};
inline constexpr int32_t kDMF16Q[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2,
                                      2, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4,
                                      4, 4, 4, 4, 4, 4, 4, 4, 4, 4};
inline constexpr int32_t kDMF16U[] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                                      1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2,
                                      2, 2, 2, 2, 2, 2, 2, 2, 2, 2};
}  // namespace detail
inline constexpr QU kQU[8] = {detail::MakeQu(4, 2, 1, detail::kDMF4Q),
                              detail::MakeQu(4, 1, 1, detail::kDMF4U),
                              detail::MakeQu(6, 5, 2, detail::kDMF6Q),
                              detail::MakeQu(6, 3, 2, detail::kDMF6U),
                              detail::MakeQu(8, 8, 3, detail::kDMF8Q),
                              detail::MakeQu(8, 5, 3, detail::kDMF8U),
                              detail::MakeQu(16, 14, 10, detail::kDMF16Q),
                              detail::MakeQu(16, 13, 10, detail::kDMF16U)};
static_assert(kQU[0].kmax == 28 && kQU[1].kmax == 8 && kQU[2].kmax == 208 &&
                  kQU[3].kmax == 42 && kQU[4].kmax == 1184 &&
                  kQU[5].kmax == 182 && kQU[6].kmax == 87036 &&
                  kQU[7].kmax == 48126,
              "Kmax of the step tables");
inline const QU& Qu(Format f) {
  if (!IsQu(f)) throw std::invalid_argument("not a Q/U format");
  return kQU[int(f)];
}
// h of the MF16-U lattice used for block scales.
inline constexpr int kScaleH = 13;
inline constexpr Format kScaleFormat = Format::kMF16U;
static_assert(kScaleH == kQU[7].h,
              "block scale exponent equals the lattice exponent of its format");

MF_INL int32_t QuMag(const QU& q, uint32_t code) {
  const uint32_t m = code & (q.sign - 1), g = m >> q.logR,
                 j = m & ((1u << q.logR) - 1);
  return q.A[g] + int32_t(j) * q.D[g];
}
MF_INL int32_t QuDec(const QU& q, uint32_t code) {
  const int32_t k = QuMag(q, code);
  return (code & q.sign) ? -k : k;
}

// |x| in units of the target lattice 2^-h: twice = floor(2|x|), sticky =
// nonzero remainder.
struct Key {
  uint64_t twice;
  bool sticky;
};
MF_INL unsigned BitWidth(u128 v) {
  const uint64_t hi = uint64_t(v >> 64), lo = uint64_t(v);
  if (hi) return 128u - unsigned(__builtin_clzll(hi));
  return lo ? 64u - unsigned(__builtin_clzll(lo)) : 0u;
}
// Saturating the key is safe: every grid has Kmax < 2^17 (the largest is
// MF16-Q, 87036).
MF_INL Key MakeKey(u128 x, int shift) {
  if (!x) return {0, false};
  if (shift >= 0) {
    if (shift >= 64 || x > (u128(UINT64_MAX) >> shift))
      return {UINT64_MAX, true};
    return {uint64_t(x << shift), false};
  }
  const int n = -shift;
  if (n >= 128) return {0, true};
  const u128 a = x >> n;
  if (a > UINT64_MAX) return {UINT64_MAX, true};
  return {uint64_t(a), x != (a << n)};
}
// Rounding of a key: nearest node, ties go to the smaller magnitude. A value
// that rounds to magnitude 0 keeps its sign (-0, flag UF).
MF_INL Result QuEncode(const QU& q, Key k, bool neg) {
  const uint32_t sgn = neg ? q.sign : 0u;
  const uint64_t kmax2 = 2 * uint64_t(q.kmax);
  if (k.twice > kmax2 || (k.twice == kmax2 && k.sticky))
    return {sgn | (q.sign - 1), kOf | kNx};
  int lo = 0, hi = q.nG - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (2 * uint64_t(q.A[mid]) <= k.twice)
      lo = mid;
    else
      hi = mid - 1;
  }
  const uint64_t rem2 = k.twice - 2 * uint64_t(q.A[lo]),
                 d2 = 2 * uint64_t(q.D[lo]);
  const uint64_t j = rem2 / d2, r2 = rem2 - j * d2;
  const bool up =
      r2 > uint64_t(q.D[lo]) || (r2 == uint64_t(q.D[lo]) && k.sticky);
  const uint32_t mag = (uint32_t(lo) << q.logR) + uint32_t(j) + (up ? 1u : 0u);
  const bool inexact = k.sticky || r2 != 0;
  return {sgn | mag, inexact ? (kNx | (mag ? 0u : unsigned(kUf))) : 0u};
}
// Exact rational |x| = P/T in units of 2^-h. Requires P, T < 2^124.
MF_INL Result QuEncodeRatio(const QU& q, u128 P, u128 T, bool neg) {
  if (P > u128(q.kmax) * T)
    return {(neg ? q.sign : 0u) | (q.sign - 1), kOf | kNx};
  const u128 n = P << 1;
  return QuEncode(q, Key{uint64_t(n / T), (n % T) != 0}, neg);
}

// ---------------------------------------------------------------- FP inputs
// and outputs
enum Kind : uint8_t { kFinite, kInf, kNaN };
struct Input {
  uint32_t m;
  int q;
  bool neg;
  Kind kind;
};
MF_INL Input Split(uint32_t u, Source t) {
  const int f = t == Source::kFP16 ? 10 : t == Source::kBF16 ? 7 : 23;
  const int bias = t == Source::kFP16 ? 15 : 127;
  const int sb = t == Source::kFP32 ? 31 : 15;
  const uint32_t emax = (1u << (sb - f)) - 1;
  const uint32_t e = (u >> f) & emax, m = u & ((1u << f) - 1);
  const bool neg = ((u >> sb) & 1) != 0;
  if (e == emax) return {0, 0, neg, m ? kNaN : kInf};
  return {m + (e ? (1u << f) : 0u), int(e > 1 ? e : 1) - bias - f, neg,
          kFinite};
}
// RNE rounding into FP16/BF16/FP32: value = m * 2^q.
MF_INL Result OutFloat(u128 m, bool neg, int q, Source t) {
  const int f = t == Source::kFP16 ? 10 : t == Source::kBF16 ? 7 : 23;
  const int bias = t == Source::kFP16 ? 15 : 127;
  const uint32_t s = neg ? (t == Source::kFP32 ? 0x80000000u : 0x8000u) : 0u;
  const uint32_t infinity = uint32_t(2 * bias + 1) << f;
  if (!m) return {s, 0};
  int e = int(BitWidth(m)) - 1 + q;
  if (e < 1 - bias) e = 1 - bias;
  if (e > bias) return {s | infinity, kOf | kNx};
  const Key k = MakeKey(m, q - e + f + 1);
  uint32_t z = uint32_t(k.twice >> 1);
  const unsigned fl = (k.twice & 1) || k.sticky ? unsigned(kNx) : 0u;
  if ((k.twice & 1) && (k.sticky || (z & 1))) ++z;
  if (z == (2u << f)) {
    z >>= 1;
    ++e;
  }
  if (e > bias) return {s | infinity, kOf | kNx};
  if (z < (1u << f)) return {s | z, fl ? kUf | kNx : 0u};
  return {s | (uint32_t(e + bias) << f) | (z - (1u << f)), fl};
}

// ---------------------------------------------------------------- values
struct Value {
  int64_t i = 0;
  bool neg = false;
};
// Common interface: integer lattice 2^-h, decode (always finite), encode,
// results for special inputs.
inline int LatticeH(Format f) { return Qu(f).h; }
inline Value Decode(Format f, uint32_t code) {
  const QU& q = Qu(f);
  return {QuDec(q, code), (code & q.sign) != 0};
}
inline Result EncodeKey(Format f, Key k, bool neg) {
  return QuEncode(Qu(f), k, neg);
}
// Result for an FP infinity (saturation, flag OF) or NaN (code 0, flag NV) at
// the input.
inline Result SpecialResult(Format f, Kind k, bool neg) {
  const QU& q = Qu(f);
  if (k == kNaN) return {0, kNv};
  return {(neg ? q.sign : 0u) | (q.sign - 1), kOf};
}

namespace detail {
inline int CheckedScale(int s) {
  if (s < kMinScale || s > kMaxScale)
    throw std::invalid_argument("scale outside [-160,160]");
  return s;
}
inline size_t Count(size_t m, size_t n) {
  if (n && m > std::numeric_limits<size_t>::max() / n)
    throw std::length_error("shape overflow");
  return m * n;
}
inline Format CheckedFormat(Format f) {
  if (!IsQu(f))
    throw std::invalid_argument(
        "tensor format must be one of the eight Q/U formats");
  return f;
}
}  // namespace detail

// Single word: FP -> MF and MF -> FP (MF value = decode * 2^scale).
inline Result Convert(uint32_t word, Source from, Format to, int scale = 0) {
  const Input v = Split(word, from);
  detail::CheckedScale(scale);
  if (v.kind != kFinite) return SpecialResult(to, v.kind, v.neg);
  return EncodeKey(to, MakeKey(v.m, v.q + LatticeH(to) - scale + 1), v.neg);
}
inline Result Convert(uint32_t code, Format from, Source to, int scale = 0) {
  const Value v = Decode(from, code);
  const int q = detail::CheckedScale(scale) - LatticeH(from);
  return OutFloat(u128(v.i < 0 ? -v.i : v.i), v.neg, q, to);
}

// ---------------------------------------------------------------- Tensor
template <class T, size_t kAl = 64>
struct AlignedAlloc {
  using value_type = T;
  AlignedAlloc() = default;
  // cppcheck-suppress noExplicitConstructor ; the converting constructor
  // between the rebound allocators is required of an allocator
  template <class U>
  AlignedAlloc(const AlignedAlloc<U, kAl>& /*unused*/) {}
  template <class U>
  struct rebind {
    using other = AlignedAlloc<U, kAl>;
  };
  T* allocate(size_t n) {
    return static_cast<T*>(
        ::operator new(n * sizeof(T), std::align_val_t(kAl)));
  }
  void deallocate(T* p, size_t /*unused*/) {
    ::operator delete(p, std::align_val_t(kAl));
  }
  template <class U>
  bool operator==(const AlignedAlloc<U, kAl>& /*unused*/) const {
    return true;
  }
  template <class U>
  bool operator!=(const AlignedAlloc<U, kAl>& /*unused*/) const {
    return false;
  }
};
template <class T>
using AlignedVector = std::vector<T, AlignedAlloc<T, 64>>;
constexpr size_t RoundUp(size_t v, size_t m) { return (v + m - 1) / m * m; }

// Memory layout (the quantizer emits exactly this, kernels rely on it):
//   - Data() is 64-byte aligned; every row starts at a multiple of 16 bytes:
//     RowBytes() = RoundUp(pcols*W/8, 16);
//   - Pcols() = cols rounded up to a multiple of 32 (and of the block size);
//     elements in [cols, pcols) are zero codes (lattice 0), so kernels always
//     process whole 32-element groups and need no K-tail code;
//   - block scale rows are padded to a multiple of 8 uint16 (16 bytes):
//     BsStride().
// The dense bit stream (rows back to back) is DenseBytes() / FromDenseBytes().
class Tensor {
  size_t rows_ = 0, cols_ = 0, num_ = 0, nblk_ = 0, pcols_ = 0, rowb_ = 0,
         bsstride_ = 0;
  Format fmt_ = Format::kMF8Q;
  int scale_ = 0, width_ = 8, block_ = 0;
  AlignedVector<uint8_t>
      data_;  // rows * RowBytes() + 64 zero bytes (SIMD over-reads stay inside)
  AlignedVector<uint16_t>
      bs_;  // MF16-U codes of the block scales, rows * BsStride()
 public:
  unsigned flags = 0;
  Tensor() = default;
  Tensor(size_t rows, size_t cols, Format fmt, int scale = 0, int block = 0)
      : rows_(rows),
        cols_(cols),
        num_(detail::Count(rows, cols)),
        fmt_(detail::CheckedFormat(fmt)),
        scale_(detail::CheckedScale(scale)),
        width_(BitsOf(fmt)),
        block_(block) {
    if (block < 0) throw std::invalid_argument("block");
    size_t unit = 32;
    if (block) {
      if (block % 8)
        throw std::invalid_argument("block must be a multiple of 8");
      nblk_ = (cols + size_t(block) - 1) / size_t(block);
      bsstride_ = RoundUp(nblk_, 8);
      bs_.assign(detail::Count(rows, bsstride_), 0);
      unit = size_t(block) % 32
                 ? size_t(block) * 32 / std::gcd(size_t(block), size_t(32))
                 : size_t(block);
    }
    pcols_ = RoundUp(cols, unit);
    rowb_ = RoundUp(pcols_ * size_t(width_) / 8, 16);
    data_.assign(detail::Count(rows, rowb_) + 64, 0);
  }
  // Dense stream: ceil(rows*cols*W/8) bytes, unused high bits of the last byte
  // are zero.
  static Tensor FromDenseBytes(size_t rows, size_t cols, Format f,
                               const std::vector<uint8_t>& bytes,
                               int scale = 0) {
    Tensor t(rows, cols, f, scale);
    const size_t n = t.num_ * size_t(t.width_);
    if (bytes.size() != n / 8 + (n % 8 ? 1 : 0))
      throw std::invalid_argument("byte count");
    if (n % 8 && (bytes.back() >> (n % 8)))
      throw std::invalid_argument("nonzero padding");
    for (size_t i = 0; i < t.num_; ++i) {
      const size_t bit = i * size_t(t.width_), j = bit >> 3;
      const uint32_t v =
          uint32_t(bytes[j]) |
          (j + 1 < bytes.size() ? uint32_t(bytes[j + 1]) << 8 : 0u) |
          (j + 2 < bytes.size() ? uint32_t(bytes[j + 2]) << 16 : 0u);
      t.Set(i, (v >> (bit & 7)) & ((1u << t.width_) - 1));
    }
    return t;
  }
  [[nodiscard]] std::vector<uint8_t> DenseBytes() const {
    const size_t n = num_ * size_t(width_);
    std::vector<uint8_t> out(n / 8 + (n % 8 ? 1 : 0), 0);
    uint64_t buf = 0;
    int have = 0;
    size_t o = 0;
    for (size_t i = 0; i < num_; ++i) {
      buf |= uint64_t(Get(i)) << have;
      have += width_;
      while (have >= 8) {
        out[o++] = uint8_t(buf);
        buf >>= 8;
        have -= 8;
      }
    }
    if (have) out[o] = uint8_t(buf);
    return out;
  }
  [[nodiscard]] size_t Rows() const { return rows_; }
  [[nodiscard]] size_t Cols() const { return cols_; }
  [[nodiscard]] size_t Size() const { return num_; }
  [[nodiscard]] size_t Pcols() const { return pcols_; }
  [[nodiscard]] size_t RowBytes() const { return rowb_; }
  [[nodiscard]] size_t StorageBytes() const { return rows_ * rowb_; }
  [[nodiscard]] Format format() const { return fmt_; }
  [[nodiscard]] int Scale() const { return scale_; }
  [[nodiscard]] int Width() const { return width_; }
  [[nodiscard]] int Block() const { return block_; }
  [[nodiscard]] size_t BlocksPerRow() const { return nblk_; }
  [[nodiscard]] size_t BsStride() const { return bsstride_; }
  [[nodiscard]] const uint8_t* Data() const { return data_.data(); }
  uint8_t* Data() { return data_.data(); }
  [[nodiscard]] const uint8_t* Row(size_t r) const {
    return data_.data() + r * rowb_;
  }
  uint8_t* Row(size_t r) { return data_.data() + r * rowb_; }
  [[nodiscard]] const uint16_t* BlockScales() const { return bs_.data(); }
  uint16_t* BlockScales() { return bs_.data(); }
  [[nodiscard]] const uint16_t* BlockScalesRow(size_t r) const {
    return bs_.data() + r * bsstride_;
  }
  [[nodiscard]] uint16_t Bscale(size_t r, size_t b) const {
    return bs_[r * bsstride_ + b];
  }
  void SetBscale(size_t r, size_t b, uint16_t code) {
    bs_[r * bsstride_ + b] = code;
  }
  [[nodiscard]] uint32_t Get(size_t r, size_t k) const {
    if (r >= rows_ || k >= cols_) throw std::out_of_range("MF element");
    const size_t bit = r * rowb_ * 8 + k * size_t(width_), j = bit >> 3;
    const uint32_t v = uint32_t(data_[j]) | uint32_t(data_[j + 1]) << 8 |
                       uint32_t(data_[j + 2]) << 16;
    return (v >> (bit & 7)) & ((1u << width_) - 1);
  }
  void Set(size_t r, size_t k, uint32_t code) {
    if (r >= rows_ || k >= cols_ || code >= (1u << width_))
      throw std::out_of_range("MF element/code");
    const size_t bit = r * rowb_ * 8 + k * size_t(width_), j = bit >> 3;
    const unsigned s = unsigned(bit & 7);
    const uint32_t mask = ((1u << width_) - 1) << s, x = code << s;
    for (int b = 0; b < 3; ++b) {
      const uint32_t mb = (mask >> (8 * b)) & 255, xb = (x >> (8 * b)) & 255;
      if (mb) data_[j + size_t(b)] = uint8_t((data_[j + size_t(b)] & ~mb) | xb);
    }
  }
  [[nodiscard]] uint32_t Get(size_t i) const {  // flat row-major index
    if (i >= num_) throw std::out_of_range("MF element");
    return Get(i / cols_, i % cols_);
  }
  void Set(size_t i, uint32_t code) {
    if (i >= num_) throw std::out_of_range("MF element");
    Set(i / cols_, i % cols_, code);
  }
};

class Scalar {  // finite BLAS coefficient m * 2^q
  int32_t m_;
  int q_;

 public:
  explicit Scalar(int32_t m = 1, int q = 0)
      : m_(m), q_(detail::CheckedScale(q)) {}
  static Scalar From(uint32_t bits, Source s) {
    const Input v = Split(bits, s);
    if (v.kind != kFinite)
      throw std::invalid_argument("nonfinite BLAS coefficient");
    return Scalar(v.neg ? -int32_t(v.m) : int32_t(v.m), v.q);
  }
  static Scalar Fp16(uint16_t b) { return From(b, Source::kFP16); }
  static Scalar Bf16(uint16_t b) { return From(b, Source::kBF16); }
  static Scalar Fp32(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    return From(b, Source::kFP32);
  }
  [[nodiscard]] int32_t M() const { return m_; }
  [[nodiscard]] int Q() const { return q_; }
};
enum class Kernel : uint8_t { kAuto, kReference };
struct Options {
  Format out = Format::kSame;  // Same = format of A
  int scale = 0;               // output exponent, independent of A and B
  Scalar alpha{1}, beta{1};
  Kernel kernel = Kernel::kAuto;
};

// ---------------------------------------------------------------- exact
// epilogue
namespace detail {
// Unsigned number on the grid 2^-base. Covers q in [-640, 704) and 160
// significant bits.
struct Wide {
  static constexpr int kBase = 640;
  static constexpr size_t kWords = 24;
  std::array<uint64_t, kWords> a{};
  Wide(u128 v, int32_t factor, int q) {
    const uint64_t m =
        uint64_t(factor < 0 ? -int64_t(factor) : int64_t(factor));
    const u128 p = u128(uint64_t(v)) * m;
    const u128 t = (v >> 64) * m + (p >> 64);
    const uint64_t chunk[3] = {uint64_t(p), uint64_t(t), uint64_t(t >> 64)};
    const size_t pos = size_t(q) + size_t(kBase), j = pos / 64,
                 s = pos % 64;  // q >= -640 (the range of the grid): the sum
                                // modulo 2^64 is q + base >= 0
    for (size_t i = 0; i < 3; i++) {
      a[j + i] |= chunk[i] << s;
      if (s) a[j + i + 1] |= chunk[i] >> (64 - s);
    }
  }
  [[nodiscard]] int Compare(const Wide& b) const {
    for (size_t i = kWords; i-- > 0;)
      if (a[i] != b.a[i]) return a[i] > b.a[i] ? 1 : -1;
    return 0;
  }
  void Combine(const Wide& b, bool minus) {
    uint64_t carry = minus;
    for (size_t i = 0; i < kWords; ++i) {
      const u128 t = u128(a[i]) + (minus ? ~b.a[i] : b.a[i]) + carry;
      a[i] = uint64_t(t);
      carry = uint64_t(t >> 64);
    }
  }
  // The value in units of 2^shift (shift <= base), truncated, with a sticky bit
  // for the bits below; UINT64_MAX when it needs more than 64 bits.
  [[nodiscard]] Key GetKey(int shift) const {
    const size_t pos = size_t(kBase - shift), j = pos / 64, s = pos % 64;
    bool sticky = false;
    for (size_t i = 0; i < j; i++) sticky |= a[i] != 0;
    uint64_t v = a[j] >> s;
    if (s) {
      sticky |= (a[j] << (64 - s)) != 0;
      v |= a[j + 1] << (64 - s);
      if ((a[j + 1] >> s) != 0) return {UINT64_MAX, true};
    }
    for (size_t i = j + 1 + (s != 0); i < kWords; i++)
      if (a[i]) return {UINT64_MAX, true};
    return {v, sticky};
  }
};
inline u128 Mag128(i128 x) { return x < 0 ? u128(0) - u128(x) : u128(x); }
}  // namespace detail

// Dot product result: the exact sum and its sign (the sign of a zero sum is
// negative only if every product is -0).
struct Dot {
  i128 sum = 0;
  bool neg = false;
};

// D = Q_dst(alpha*dot*2^qdot + beta*C[idx]). use_dot: the product term is
// present (alpha != 0, K > 0).
inline Result Finish(const Dot& d, int qdot, const Options& opt, Format dst,
                     const Tensor* c, size_t idx, bool use_dot) {
  Value v;
  int qc = 0;
  const bool use_c = c && opt.beta.M() != 0;
  if (use_c) {
    v = Decode(c->format(), c->Get(idx));
    qc = c->Scale() - LatticeH(c->format());
    if (c->Block()) {  // blocked C: the element times the scale of its block,
                       // 2^-kScaleH lower (as in ref::Mat)
      const size_t k = idx % c->Cols();
      const Value s = Decode(
          kScaleFormat, c->Bscale(idx / c->Cols(), k / size_t(c->Block())));
      v.i *= s.i;
      v.neg ^= s.neg;
      qc -= kScaleH;
    }
  }
  bool sd = d.neg ^ (opt.alpha.M() < 0), sc = v.neg ^ (opt.beta.M() < 0);
  const uint32_t zero_neg = Qu(dst).sign;
  if (!d.sum && !v.i) {
    const bool nz = use_dot ? (sd && (!use_c || sc)) : (use_c && sc);
    return {nz ? zero_neg : 0u, 0};
  }
  const int shift = LatticeH(dst) - opt.scale + 1;
  const int qa = qdot + opt.alpha.Q();
  if (!v.i && (opt.alpha.M() == 1 || opt.alpha.M() == -1))
    return EncodeKey(dst, MakeKey(detail::Mag128(d.sum), qa + shift), sd);
  detail::Wide x(detail::Mag128(d.sum), opt.alpha.M(), qa);
  if (v.i) {
    detail::Wide y(detail::Mag128(v.i), opt.beta.M(), qc + opt.beta.Q());
    if (sd == sc)
      x.Combine(y, false);
    else {
      const int order = x.Compare(y);
      if (!order) return {0, 0};
      if (order < 0) {
        std::swap(x, y);
        sd = sc;
      }
      x.Combine(y, true);
    }
  }
  return EncodeKey(dst, x.GetKey(shift), sd);
}

// ---------------------------------------------------------------- reference
// GEMM Slow and literal: any format and block size. The reference for the fast
// paths, and their fallback.
namespace ref {
struct Mat {
  size_t rows = 0, cols = 0, nb = 0;
  int q = 0, block = 0;
  std::vector<int64_t> data;  // integer lattice I
  std::vector<uint8_t> meta;  // bit 0 = sign (zeros too)
  std::vector<int64_t> bs;    // block scale lattice, rows x nb
  std::vector<uint8_t> bsneg;
  explicit Mat(const Tensor& t)
      : rows(t.Rows()),
        cols(t.Cols()),
        nb(t.BlocksPerRow()),
        block(t.Block()),
        data(t.Size()),
        meta(t.Size()) {
    q = t.Scale() - LatticeH(t.format()) - (block ? kScaleH : 0);
    for (size_t i = 0; i < rows; ++i)
      for (size_t k = 0; k < cols; ++k) {
        const Value v = Decode(t.format(), t.Get(i * cols + k));
        data[i * cols + k] = v.i;
        meta[i * cols + k] = uint8_t(v.neg);
      }
    if (block) {
      const QU& sq = Qu(kScaleFormat);
      bs.resize(rows * nb);
      bsneg.resize(rows * nb);
      for (size_t i = 0; i < rows * nb; ++i) {
        const uint32_t c = t.Bscale(i / nb, i % nb);
        bs[i] = QuDec(sq, c);
        bsneg[i] = (c & sq.sign) != 0;
      }
    }
  }
  [[nodiscard]] bool Sign(size_t row, size_t k)
      const {  // element sign including the block scale sign
    const bool s = meta[row * cols + k] & 1;
    return block ? (s ^ bsneg[row * nb + k / size_t(block)]) : s;
  }
};
// -0 if every product is zero and negative (sign rule of zero sums).
inline bool MinusZero(const Mat& a, size_t row, const Mat& b, size_t col) {
  if (!a.cols) return false;
  for (size_t k = 0; k < a.cols; ++k) {
    if (a.data[row * a.cols + k] && b.data[col * b.cols + k]) return false;
    if (!(a.Sign(row, k) ^ b.Sign(col, k))) return false;
  }
  return true;
}
inline Dot DotProduct(const Mat& a, size_t row, const Mat& b, size_t col) {
  i128 acc = 0;
  const size_t n = a.cols, ai = row * n, bi = col * n;
  if (a.block) {
    const size_t blk = size_t(a.block);
    for (size_t k0 = 0, bb = 0; k0 < n; k0 += blk, ++bb) {
      i128 part = 0;
      for (size_t k = k0; k < std::min(n, k0 + blk); ++k)
        part += i128(a.data[ai + k]) * b.data[bi + k];
      acc += part * i128(a.bs[row * a.nb + bb] *
                         b.bs[col * b.nb +
                              bb]);  // two MF16 scale lattice integers: < 2^32
    }
  } else {
    for (size_t k = 0; k < n; ++k) acc += i128(a.data[ai + k]) * b.data[bi + k];
  }
  return {acc, acc < 0 || (!acc && MinusZero(a, row, b, col))};
}
inline void CheckGemm(const Tensor& A, const Tensor& B, const Tensor* C) {
  if (A.Cols() != B.Cols() ||
      (C && (C->Rows() != A.Rows() || C->Cols() != B.Rows())))
    throw std::invalid_argument("GEMM dimensions");
  if (A.Cols() > UINT32_MAX) throw std::length_error("K > 2^32-1");
  if (A.Block() != B.Block())
    throw std::invalid_argument("blocked operands must share the block size");
}
// Exact dot of every output element.
inline Tensor Gemm(const Tensor& A, const Tensor& B, const Options& opt = {},
                   const Tensor* C = nullptr) {
  CheckGemm(A, B, C);
  const size_t m = A.Rows(), n = B.Rows(), k = A.Cols();
  const Format f = opt.out == Format::kSame ? A.format() : opt.out;
  Tensor y(m, n, f, opt.scale);
  if (!y.Size()) return y;
  const Mat a(A), b(B);
  const bool used = opt.alpha.M() != 0 && k != 0;
  std::vector<uint32_t> codes(y.Size());
  unsigned flags = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(| : flags)
#endif
  for (size_t i = 0; i < m; ++i)
    for (size_t j = 0; j < n; ++j) {
      const Dot d = used ? DotProduct(a, i, b, j) : Dot{};
      const Result r = Finish(d, a.q + b.q, opt, f, C, i * n + j, used);
      codes[i * n + j] = r.code;
      flags |= r.flags;
    }
  for (size_t i = 0; i < codes.size(); ++i) y.Set(i, codes[i]);
  y.flags = flags;
  return y;
}
// FP output: A*B^T is rounded once (alpha = 1, no C).
inline unsigned GemmFloat(const Tensor& A, const Tensor& B, Source to,
                          uint32_t* out) {
  CheckGemm(A, B, nullptr);
  const Mat a(A), b(B);
  unsigned flags = 0;
  for (size_t i = 0; i < A.Rows(); ++i)
    for (size_t j = 0; j < B.Rows(); ++j) {
      const Dot d = DotProduct(a, i, b, j);
      const Result r = OutFloat(detail::Mag128(d.sum), d.neg, a.q + b.q, to);
      out[i * B.Rows() + j] = r.code;
      flags |= r.flags;
    }
  return flags;
}
}  // namespace ref
}  // namespace mf::core
#endif  // MF_CORE_MF_HPP_
