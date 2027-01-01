// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// SiLU and SwiGLU of MF-A tensors (MF8-A, MF16-A) into MF16-A on AVX2: the
// chain of kernels/reference/sigmoid.hpp on eight lanes, and the one rounding
// of kernels/reference/functions.hpp (RoundAll) after it, bit for bit the same
// codes and scale bytes as the reference.
//
// A block of 32 elements goes through the chain (the exponential of the gate,
// the reciprocal, the products with the sigmoid and with up) as four vectors
// of words: every number is a 32-bit mantissa with its top bit set, an
// exponent, and a sign. The block's largest number sets the scale byte, and
// the codes follow from the words without a division: the integer part of the
// number shifted to the lattice of the byte, divided by mu through the
// multiplication by ceil(2^25 / mu), and the rounding to the nearest node (the
// second pass above the knee of MF16). Tables are read by gathers; no lane
// takes a branch on its data. The branches are on what a block has in common:
// the exponents of its scale bytes.
//
// With an output scale given the tensor is read once. With
// kAutoOutputScale the output scale is the exponent of the largest result of
// the tensor: a first pass finds it, the second rounds. The first pass runs the
// chain only for the elements that can hold the largest result, chosen by the
// top bit of |gate up| (the result is within one bit of it, and at least half
// of the product for a gate that is not negative), so it costs a fraction of
// the chain and finds exactly the exponent of the reference.
//
// A block whose gate exponent is above zero (an element of 2 or more, beyond
// the range of the chain of the exponential) is computed by the reference, an
// element at a time.
#ifndef MF_KERNELS_CPU_INTEL_MATH_SWIGLU_HPP_
#define MF_KERNELS_CPU_INTEL_MATH_SWIGLU_HPP_

#include <immintrin.h>

#include <algorithm>
#include <bit>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "kernels/cpu/intel/common/intrinsics.hpp"
#include "kernels/cpu/intel/common/words.hpp"
#include "kernels/reference/function_tables.hpp"
#include "kernels/reference/sigmoid.hpp"
#include "mf/formats/mf16.hpp"
#include "mf/formats/mf16a.hpp"
#include "mf/formats/mf8a.hpp"
#include "mf/out.hpp"

namespace mf::intel {

namespace detail {

// The exponent of a zero number: below every exponent of a result.
constexpr int32_t kZeroExponent = -(1 << 30);

// Eight numbers: the value of a lane is (+/-) mantissa 2^exponent, with the
// top bit of the mantissa set, or zero (the mantissa 0).
struct WordNumbers {
  __m256i mantissa;
  __m256i exponent;
  __m256i negative;  // All ones for a negative number.
};

// Returns the words of `v` shifted by `count` (zero for 32 or more).
inline __m256i ShiftLeftBy(__m256i v, int count) {
  return _mm256_sll_epi32(v, _mm_cvtsi32_si128(count));
}
inline __m256i ShiftRightBy(__m256i v, int count) {
  return _mm256_srl_epi32(v, _mm_cvtsi32_si128(count));
}

// Returns the low word of (high : low) >> t for t >= 0.
// A count outside 0 .. 31 (negative counts included) shifts everything out,
// so the three terms cover t below 32, from 32 and from 64 without a branch.
inline __m256i ShiftWide(__m256i low, __m256i high, int t) {
  return _mm256_or_si256(
      _mm256_or_si256(ShiftRightBy(low, t), ShiftLeftBy(high, 32 - t)),
      ShiftRightBy(high, t - 32));
}

// Returns the table entries at the indices `index`.
inline __m256i Gather(const uint32_t* table, __m256i index) {
  return _mm256_i32gather_epi32(reinterpret_cast<const int*>(table), index, 4);
}
inline __m256i Gather(const int32_t* table, __m256i index) {
  return _mm256_i32gather_epi32(table, index, 4);
}

// Returns the product of two numbers `a` and `b` (mantissas with the top bit
// set, or zero) as a mantissa and the count that the exponents add: the
// exponent of the product is exponent_a + exponent_b + count. This is
// Multiplied of reference/functions.hpp: the mantissa is the high word, or
// the high word shifted by one when it is below 2^31.
struct Multiple {
  __m256i mantissa;
  __m256i count;
};

[[gnu::always_inline]] inline Multiple Multiplied(__m256i a, __m256i b) {
  const Products p = MulUnsigned(a, b);
  const __m256i base = _mm256_set1_epi64x(31);
  const __m256i count_even =
      _mm256_add_epi64(base, _mm256_srli_epi64(p.even, 63));
  const __m256i count_odd =
      _mm256_add_epi64(base, _mm256_srli_epi64(p.odd, 63));
  const __m256i even = _mm256_srlv_epi64(p.even, count_even);
  const __m256i odd = _mm256_srlv_epi64(p.odd, count_odd);
  return {
      _mm256_blend_epi32(even, _mm256_slli_epi64(odd, 32), 0xAA),
      _mm256_blend_epi32(count_even, _mm256_slli_epi64(count_odd, 32), 0xAA)};
}

// Returns 2^f - 1 with 32 fractional bits for the fractions `f` (the
// reference's Exp2Fraction).
[[gnu::always_inline]] inline __m256i Exp2Fraction(__m256i f) {
  const __m256i a = Gather(reference::kExp2Coarse, _mm256_srli_epi32(f, 24));
  const __m256i b = Gather(
      reference::kExp2Fine,
      _mm256_and_si256(_mm256_srli_epi32(f, 16), _mm256_set1_epi32(255)));
  const __m256i g =
      MulHi(_mm256_and_si256(f, _mm256_set1_epi32(0xFFFF)),
            _mm256_set1_epi32(static_cast<int32_t>(reference::kLn2)));
  const __m256i t = _mm256_add_epi32(_mm256_add_epi32(a, b), MulHi(a, b));
  return SaturatedAdd(SaturatedAdd(t, g), MulHi(t, g));
}

// Returns u = 1 / (1 + f) - 1 with 32 fractional bits for the fractions `f`
// (the reference's ReciprocalOffset: a quadratic in the offset from the centre
// of the interval of the top nine bits, read from a row of four words).
[[gnu::always_inline]] inline __m256i ReciprocalOffset(__m256i f) {
  const int32_t* table = &reference::kReciprocalPolynomial[0][0];
  const __m256i row =
      _mm256_and_si256(_mm256_srli_epi32(f, 21), _mm256_set1_epi32(~3));
  const __m256i a0 = Gather(table, row);
  const __m256i a1 = Gather(table + 1, row);
  const __m256i a2 = Gather(table + 2, row);
  const __m256i t =
      _mm256_xor_si256(_mm256_slli_epi32(f, 9), _mm256_set1_epi32(INT32_MIN));
  return _mm256_add_epi32(
      a0, MulHiSigned(t, _mm256_add_epi32(a1, MulHiSigned(t, a2))));
}

// Returns sigmoid(x) as numbers for the kVectors vectors of x = (+/-) a
// 2^exponent, a the integers below 2^20 (not 0), exponent <= 0: e^-|x| from
// the exponential chain, its reciprocal 1 / (1 + e^-|x|), and for a negative
// x the product of the two.
//
// The vectors do not depend on each other. The chain of one is long (about
// 200 cycles of latency for the 300 instructions) and the window of the core
// holds less than two of them, so the steps are written as one loop over the
// vectors each: the instructions of the vectors meet in the window.
template <size_t kVectors>
[[gnu::always_inline]] inline void Sigmoid(
    const __m256i (&a)[kVectors], const __m256i (&negative)[kVectors],
    int exponent, __m256i (&mantissa)[kVectors],
    __m256i (&result_exponent)[kVectors]) {
  const __m256i zero = _mm256_setzero_si256();
  const __m256i top = _mm256_set1_epi32(INT32_MIN);
  // The product a log2(e) as two words, with a unit of 2^-31 (the integer a
  // 2^exponent times log2(e) 2^31).
  const __m256i c0 =
      _mm256_set1_epi32(static_cast<int32_t>(reference::kLog2e[0]));
  const __m256i c1 =
      _mm256_set1_epi32(static_cast<int32_t>(reference::kLog2e[1]));
  // The exponent is beyond the domain (2^14 or more) when the high word has
  // 14 - q - 32 bits or more, q = exponent - 31.
  const int limit = 13 - exponent;
  const int32_t below_limit =
      limit < 31 ? static_cast<int32_t>((uint32_t{1} << limit) - 1) : INT32_MAX;
  // The integer part and the fraction of -z: z = (high : low) 2^(exponent -
  // 31), cut at the shift s = 31 - exponent.
  const int s = 31 - exponent;
  __m256i beyond[kVectors], k[kVectors], f[kVectors];
#pragma GCC unroll 4
  for (size_t v = 0; v < kVectors; ++v) {
    const Products p = MulUnsigned(a[v], c0);
    const __m256i carried = MulHi(a[v], c1);
    const __m256i low = _mm256_add_epi32(LowWords(p), carried);
    const __m256i high =
        _mm256_sub_epi32(HighWords(p), LessUnsigned(low, carried));
    beyond[v] = _mm256_cmpgt_epi32(high, _mm256_set1_epi32(below_limit));
    __m256i whole, fraction;
    if (s > 32 && s < 64) {
      // The cut lies inside the high word: the integer part is that word
      // shifted down, the fraction is the low word shifted down with the low
      // bits of the high word above them.
      whole = ShiftRightBy(high, s - 32);
      fraction =
          _mm256_or_si256(ShiftRightBy(low, s - 32), ShiftLeftBy(high, 64 - s));
    } else {
      whole = ShiftWide(low, high, s);
      fraction = _mm256_or_si256(ShiftWide(low, high, s - 32),
                                 ShiftLeftBy(low, 32 - s));
    }
    const __m256i has_fraction = _mm256_xor_si256(
        _mm256_cmpeq_epi32(fraction, zero), _mm256_set1_epi32(-1));
    // k = -whole - (fraction != 0), f = -fraction.
    k[v] = _mm256_add_epi32(_mm256_sub_epi32(zero, whole), has_fraction);
    f[v] = _mm256_sub_epi32(zero, fraction);
  }
  __m256i y[kVectors];
#pragma GCC unroll 4
  for (size_t v = 0; v < kVectors; ++v) y[v] = Exp2Fraction(f[v]);
  // u = e^-|x| = m 2^(k - 31), and the fraction of 1 + u: the mantissa
  // shifted by -k - 1, all ones when the shift is negative (u rounded up to
  // 1), zero beyond the domain.
  __m256i u_mantissa[kVectors], u_exponent[kVectors], u_fraction[kVectors];
#pragma GCC unroll 4
  for (size_t v = 0; v < kVectors; ++v) {
    u_mantissa[v] = _mm256_andnot_si256(
        beyond[v], _mm256_or_si256(top, _mm256_srli_epi32(y[v], 1)));
    u_exponent[v] = _mm256_sub_epi32(k[v], _mm256_set1_epi32(31));
    const __m256i shift =
        _mm256_sub_epi32(_mm256_sub_epi32(zero, k[v]), _mm256_set1_epi32(1));
    u_fraction[v] = _mm256_andnot_si256(
        beyond[v], _mm256_or_si256(_mm256_srlv_epi32(u_mantissa[v], shift),
                                   _mm256_srai_epi32(shift, 31)));
  }
  __m256i offset[kVectors];
#pragma GCC unroll 4
  for (size_t v = 0; v < kVectors; ++v)
    offset[v] = ReciprocalOffset(u_fraction[v]);
    // The reciprocal 1 + offset as a number: the offset's word, or half of
    // 2^32 + offset when the offset is not negative.
#pragma GCC unroll 4
  for (size_t v = 0; v < kVectors; ++v) {
    const __m256i not_negative =
        _mm256_cmpgt_epi32(offset[v], _mm256_set1_epi32(-1));
    const __m256i r_mantissa = _mm256_blendv_epi8(
        offset[v], _mm256_add_epi32(top, _mm256_srli_epi32(offset[v], 1)),
        not_negative);
    const __m256i r_exponent = _mm256_blendv_epi8(
        _mm256_set1_epi32(-32), _mm256_set1_epi32(-31), not_negative);
    const Multiple product = Multiplied(u_mantissa[v], r_mantissa);
    const __m256i product_exponent = _mm256_add_epi32(
        _mm256_add_epi32(u_exponent[v], r_exponent), product.count);
    mantissa[v] = _mm256_blendv_epi8(r_mantissa, product.mantissa, negative[v]);
    result_exponent[v] =
        _mm256_blendv_epi8(r_exponent, product_exponent, negative[v]);
  }
}

// Returns the lattice integer K of the codes of width kWidth (8 or 16) in
// the words `codes`, and the sign as a mask.
template <int kWidth>
inline void DecodeCodes(__m256i codes, __m256i* k, __m256i* negative) {
  constexpr int32_t kKnee = kWidth == 16 ? 17408 : 72;
  *negative = _mm256_srai_epi32(_mm256_slli_epi32(codes, 32 - kWidth), 31);
  const __m256i magnitude =
      _mm256_and_si256(codes, _mm256_set1_epi32((1 << (kWidth - 1)) - 1));
  // K = m + max(0, m - knee) = max(m, 2 m - knee).
  *k = _mm256_max_epi32(magnitude,
                        _mm256_sub_epi32(_mm256_slli_epi32(magnitude, 1),
                                         _mm256_set1_epi32(kKnee)));
}

// Returns the eight codes at `p` as words.
template <int kWidth>
inline __m256i LoadCodes(const uint8_t* p) {
  if constexpr (kWidth == 16) {
    return _mm256_cvtepu16_epi32(Load128(p));
  } else {
    return _mm256_cvtepu8_epi32(Load64(p));
  }
}

// The parameters of a block that its elements share: the integer
// multipliers mu of the scale bytes and the exponents of their lattice
// integers.
struct BlockScales {
  uint32_t gate_mu;
  int gate_exponent;
  uint32_t up_mu;
  int up_exponent;
};

// The factors of eight elements: the lattice integers a = |gate| mu and
// b = |up| mu (b is 1 for SiLU), and the signs as masks.
struct Operands {
  __m256i a;
  __m256i b;
  __m256i gate_negative;
  __m256i up_negative;
};

// Returns the factors of the eight elements whose codes are at `gate` and
// `up` (the up codes are ignored when `kHasUp` is false).
template <int kGateWidth, int kUpWidth, bool kHasUp>
[[gnu::always_inline]] inline Operands DecodeOperands(const uint8_t* gate,
                                                      const uint8_t* up,
                                                      const BlockScales& s) {
  Operands o{};
  __m256i gate_k;
  DecodeCodes<kGateWidth>(LoadCodes<kGateWidth>(gate), &gate_k,
                          &o.gate_negative);
  o.a = _mm256_mullo_epi32(gate_k, _mm256_set1_epi32(int32_t(s.gate_mu)));
  o.b = _mm256_set1_epi32(1);
  o.up_negative = _mm256_setzero_si256();
  if constexpr (kHasUp) {
    __m256i up_k;
    DecodeCodes<kUpWidth>(LoadCodes<kUpWidth>(up), &up_k, &o.up_negative);
    o.b = _mm256_mullo_epi32(up_k, _mm256_set1_epi32(int32_t(s.up_mu)));
  }
  return o;
}

// The product a b of two factors as the multiply of the two normalized to 32
// bits (a 2^(32 - la) and b 2^(32 - lb), la and lb their numbers of bits): the
// mantissa and the count of the multiply, and la + lb. The exponent of the
// product a b 2^e is e + la + lb - 64 + count.
struct FactorProduct {
  Multiple product;
  __m256i la_lb;
};

[[gnu::always_inline]] inline FactorProduct MultipliedFactors(__m256i a,
                                                              __m256i b) {
  const __m256i la = BitWidth(a), lb = BitWidth(b);
  const __m256i thirty_two = _mm256_set1_epi32(32);
  const __m256i a_normal =
      _mm256_sllv_epi32(a, _mm256_sub_epi32(thirty_two, la));
  const __m256i b_normal =
      _mm256_sllv_epi32(b, _mm256_sub_epi32(thirty_two, lb));
  return {Multiplied(a_normal, b_normal), _mm256_add_epi32(la, lb)};
}

// Returns the exponent of the top bit of a b 2^(gate + up exponents) for the
// eight elements of `o` (kZeroExponent where a or b is 0), and in
// `nonnegative` the lanes whose gate is not negative and whose product is not
// zero. The result of the chain of such an element is at least half of the
// product, and any result is below twice it: the exponent of the top bit of
// the result is within 1 of this one.
[[gnu::always_inline]] inline __m256i ProductTop(const Operands& o,
                                                 const BlockScales& s,
                                                 __m256i* nonnegative) {
  const FactorProduct n = MultipliedFactors(o.a, o.b);
  // The top bit of a b is bit la + lb - 2 + (the carry of the product), and
  // the count is 31 plus the carry.
  const __m256i top =
      _mm256_add_epi32(_mm256_add_epi32(n.la_lb, n.product.count),
                       _mm256_set1_epi32(s.gate_exponent + s.up_exponent - 33));
  const __m256i zero = _mm256_setzero_si256();
  const __m256i is_zero = _mm256_or_si256(_mm256_cmpeq_epi32(o.a, zero),
                                          _mm256_cmpeq_epi32(o.b, zero));
  *nonnegative = _mm256_andnot_si256(_mm256_or_si256(o.gate_negative, is_zero),
                                     _mm256_set1_epi32(-1));
  return _mm256_blendv_epi8(top, _mm256_set1_epi32(kZeroExponent), is_zero);
}

// Computes x sigmoid(x) up of the kVectors vectors of eight consecutive
// elements as numbers: `gate` and `up` point to their codes (the up codes are
// ignored when `kHasUp` is false, and up is 1). The exponent of the gate is at
// most 0.
template <int kGateWidth, int kUpWidth, bool kHasUp, size_t kVectors>
[[gnu::always_inline]] inline void SwiGluWords(const uint8_t* gate,
                                               const uint8_t* up,
                                               const BlockScales& s,
                                               WordNumbers (&n)[kVectors]) {
  Operands o[kVectors];
  __m256i a[kVectors], gate_negative[kVectors];
#pragma GCC unroll 4
  for (size_t v = 0; v < kVectors; ++v) {
    o[v] = DecodeOperands<kGateWidth, kUpWidth, kHasUp>(
        gate + v * static_cast<size_t>(kGateWidth),
        kHasUp ? up + v * static_cast<size_t>(kUpWidth) : nullptr, s);
    a[v] = o[v].a;
    gate_negative[v] = o[v].gate_negative;
  }
  __m256i sigma_mantissa[kVectors], sigma_exponent[kVectors];
  Sigmoid(a, gate_negative, s.gate_exponent, sigma_mantissa, sigma_exponent);
  const __m256i zero = _mm256_setzero_si256();
#pragma GCC unroll 4
  for (size_t v = 0; v < kVectors; ++v) {
    // a b as a number: the two normalized to 32 bits, multiplied.
    const __m256i b = o[v].b;
    const FactorProduct ab = MultipliedFactors(a[v], b);
    const Multiple first = ab.product;
    const Multiple second = Multiplied(first.mantissa, sigma_mantissa[v]);
    // exponent(a b) = gate + up exponents + la + lb - 64 + first.count.
    __m256i exponent = _mm256_add_epi32(
        ab.la_lb, _mm256_set1_epi32(s.gate_exponent + s.up_exponent - 64));
    exponent = _mm256_add_epi32(exponent, first.count);
    exponent = _mm256_add_epi32(exponent, sigma_exponent[v]);
    exponent = _mm256_add_epi32(exponent, second.count);
    // A zero factor gives a zero first product and so a zero second one.
    const __m256i is_zero = _mm256_cmpeq_epi32(second.mantissa, zero);
    n[v].mantissa = _mm256_andnot_si256(is_zero, second.mantissa);
    n[v].exponent =
        _mm256_blendv_epi8(exponent, _mm256_set1_epi32(kZeroExponent), is_zero);
    n[v].negative = _mm256_andnot_si256(
        is_zero, _mm256_xor_si256(gate_negative[v], o[v].up_negative));
  }
}

// What a block fixes for the rounding of its numbers into codes: the scale
// byte (the multiplier mu = 8 + i and the exponent x of its nodes) and the
// output scale 2^ko, as the vectors that the lanes read.
//
// A number m 2^e (m of 32 bits with the top bit set) is the node position
// V = m 2^-u / mu with u = x - 16 + ko - e. Written with A = floor(m 2^-(u-1))
// (twice the integer part of V mu) and z = 1 when the bits of m below it are
// not all zero, the nearest node, a tie going to the smaller, is
//   floor((A + mu - 1 + z) / (2 mu))                  below the knee,
// and above it, where the nodes are two apart (the test is A + z above
// (2 knee + 1) mu),
//   floor((h + mu - 1 + z') / (2 mu)) + knee / 2      with h = A >> 1 and
//                                                     z' = z or (A & 1).
// The division is the high word of a product with ceil(2^32 / (2 mu)), exact
// for numerators below 2^23 (A is below 2^22: u is at least 11, a number with
// u below it is beyond the top node).
struct RoundingBlock {
  __m256i offset;  // x - 17 + ko, so that u - 1 = offset - e.
  __m256i mu;
  __m256i above_bound;  // (2 knee + 2) mu - 1.
  __m256i inverse;      // ceil(2^32 / (2 mu)).
};

// The multipliers ceil(2^32 / (2 mu)) of the division by 2 mu, mu = 8 .. 15.
struct RoundingInverses {
  uint32_t value[8];
};

constexpr RoundingInverses MakeRoundingInverses() {
  RoundingInverses inverses{};
  for (uint32_t i = 0; i < 8; ++i) {
    const uint64_t twice = 2 * uint64_t{8 + i};
    inverses.value[i] =
        static_cast<uint32_t>(((uint64_t{1} << 32) + twice - 1) / twice);
  }
  return inverses;
}

inline constexpr RoundingInverses kRoundingInverses = MakeRoundingInverses();

inline RoundingBlock RoundingOf(uint32_t byte, int ko) {
  const uint32_t mu = 8 + (byte & 7);
  return {_mm256_set1_epi32(static_cast<int>(byte >> 3) - 17 + ko),
          _mm256_set1_epi32(static_cast<int32_t>(mu)),
          _mm256_set1_epi32(static_cast<int32_t>((2 * 17408 + 2) * mu - 1)),
          _mm256_set1_epi32(
              static_cast<int32_t>(kRoundingInverses.value[byte & 7]))};
}

// Returns the MF16-A codes (sign in bit 15) of the numbers `n` of a block
// rounded by `b`, in the low 16 bits of the words: the nearest node,
// saturating at the top node, as Mf16aCode.
[[gnu::always_inline]] inline __m256i RoundedCodes(const WordNumbers& n,
                                                   const RoundingBlock& b) {
  constexpr int32_t kKnee = 17408;
  const __m256i zero = _mm256_setzero_si256();
  const __m256i one = _mm256_set1_epi32(1);
  const __m256i w = _mm256_sub_epi32(b.offset, n.exponent);  // u - 1.
  // A, and z - 1 (all ones where the bits of m below A are zero).
  const __m256i a = _mm256_srlv_epi32(n.mantissa, w);
  const __m256i low =
      _mm256_sllv_epi32(n.mantissa, _mm256_sub_epi32(_mm256_set1_epi32(32), w));
  const __m256i no_low = _mm256_cmpeq_epi32(low, zero);
  const __m256i below = _mm256_add_epi32(_mm256_add_epi32(a, b.mu), no_low);
  const __m256i above = _mm256_cmpgt_epi32(below, b.above_bound);
  // Above the knee: h = A >> 1 and z' - 1, zero where A is odd.
  const __m256i half = _mm256_srli_epi32(a, 1);
  const __m256i no_low_even =
      _mm256_and_si256(no_low, _mm256_sub_epi32(_mm256_and_si256(a, one), one));
  const __m256i high =
      _mm256_add_epi32(_mm256_add_epi32(half, b.mu), no_low_even);
  const __m256i numerator = _mm256_blendv_epi8(below, high, above);
  const Products p = MulUnsigned(numerator, b.inverse);
  __m256i index = _mm256_add_epi32(
      HighWords(p), _mm256_and_si256(above, _mm256_set1_epi32(kKnee / 2)));
  index = _mm256_min_epi32(index, _mm256_set1_epi32(32767));
  // A number with u below 11 is past the top node.
  const __m256i past = _mm256_cmpgt_epi32(_mm256_set1_epi32(10), w);
  index =
      _mm256_or_si256(index, _mm256_and_si256(past, _mm256_set1_epi32(32767)));
  const __m256i nonzero = _mm256_cmpgt_epi32(index, zero);
  return _mm256_or_si256(index,
                         _mm256_and_si256(_mm256_and_si256(n.negative, nonzero),
                                          _mm256_set1_epi32(0x8000)));
}

// Stores the low 16 bits of the eight words `codes` at `p`.
inline void StoreCodes(uint16_t* p, __m256i codes) {
  const __m256i packed = _mm256_packus_epi32(codes, codes);
  _mm_storeu_si128(
      reinterpret_cast<__m128i*>(p),
      _mm256_castsi256_si128(_mm256_permute4x64_epi64(packed, 0xD8)));
}

// Returns the scale byte of a block whose largest number is m 2^e under the
// output scale 2^ko (Mf16aNeed of the largest, whose magnitude is m 2^32 at
// the exponent e - 32).
//
// With V = m 2^t, t = e + 16 - ko, in the units of the scale byte 0, and
// C = ceil(V), the exponent x of the byte is the smallest with
// ceil(C 2^-x) <= 15 Kmax and its mantissa follows from that ceiling: the rule
// of Mf16aNeed on 64-bit words (V reaches the largest byte at 2^35).
inline uint32_t ScaleByteOf(uint32_t m, int32_t e, int ko) {
  const int t = e + 16 - ko;
  if (t >= 4) return 127;
  uint64_t c;
  if (t >= 0) {
    c = uint64_t{m} << t;
  } else if (t <= -33) {
    c = 1;
  } else {
    c = (uint64_t{m} + (uint64_t{1} << -t) - 1) >> -t;
  }
  const int length = std::bit_width(c);
  int x = length > 20 ? length - 20 : 0;
  if (c > (kMf16aTop << x)) ++x;
  if (x > 15) return 127;
  const uint32_t q = static_cast<uint32_t>((c + (uint64_t{1} << x) - 1) >> x);
  const uint32_t k = (q + kMf16Kmax - 1) / kMf16Kmax;  // 1 .. 15.
  return 8u * static_cast<uint32_t>(x) + (k > 8 ? k - 8 : 0u);
}

// The inputs of a kernel: the gate, and up unless it is SiLU.
template <int kGateWidth, int kUpWidth, bool kHasUp>
struct Inputs {
  // The operands of the caller, for the one call.
  // NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members)
  const ActView& gate;
  const ActView* up;

  // Returns the scales that the elements of block `block` of row `row` share.
  [[nodiscard]] BlockScales ScalesOf(size_t row, size_t block) const {
    BlockScales s{};
    const uint8_t g = gate.scale[row * gate.sstride + block];
    s.gate_mu = 8 + (g & 7u);
    s.gate_exponent = ((g >> 3) & 15) + gate.kx - (kGateWidth == 16 ? 16 : 5);
    s.up_mu = 1;
    s.up_exponent = 0;
    if constexpr (kHasUp) {
      const uint8_t u = up->scale[row * up->sstride + block];
      s.up_mu = 8 + (u & 7u);
      s.up_exponent = ((u >> 3) & 15) + up->kx - (kUpWidth == 16 ? 16 : 5);
    }
    return s;
  }

  // Returns the codes of element `col` of row `row` of the gate.
  [[nodiscard]] const uint8_t* GateCodes(size_t row, size_t col) const {
    return gate.codes + row * gate.stride + col * (kGateWidth / 8);
  }
  [[nodiscard]] const uint8_t* UpCodes(size_t row, size_t col) const {
    return kHasUp ? up->codes + row * up->stride + col * (kUpWidth / 8)
                  : nullptr;
  }

  // Computes the numbers `n` of the 32 elements of block `block` of row
  // `row`, whose scales are `s`: four vectors of the chain in one run of
  // instructions (the vectors do not depend on each other), or the reference
  // when the gate exponent of the block is above 0.
  void BlockNumbers(size_t row, size_t block, const BlockScales& s,
                    WordNumbers (&n)[4]) const {
    const size_t col = block * 32;
    if (s.gate_exponent <= 0) {
      SwiGluWords<kGateWidth, kUpWidth, kHasUp, 4>(GateCodes(row, col),
                                                   UpCodes(row, col), s, n);
      return;
    }
    for (size_t v = 0; v < 4; ++v) n[v] = ScalarNumbers(row, col + v * 8);
  }

  // Returns the factors of the eight elements from column `col`.
  [[nodiscard]] Operands OperandsAt(size_t row, size_t col,
                                    const BlockScales& s) const {
    return DecodeOperands<kGateWidth, kUpWidth, kHasUp>(GateCodes(row, col),
                                                        UpCodes(row, col), s);
  }

  // Returns the numbers of the eight elements from column `col`.
  [[nodiscard]] WordNumbers VectorNumbers(size_t row, size_t col,
                                          const BlockScales& s) const {
    if (s.gate_exponent > 0) return ScalarNumbers(row, col);
    WordNumbers n[1];
    SwiGluWords<kGateWidth, kUpWidth, kHasUp, 1>(GateCodes(row, col),
                                                 UpCodes(row, col), s, n);
    return n[0];
  }

  // Returns the numbers of the eight elements from column `col` computed by
  // the reference, an element at a time.
  [[nodiscard]] WordNumbers ScalarNumbers(size_t row, size_t col) const {
    alignas(32) uint32_t mantissa[8];
    alignas(32) int32_t exponent[8];
    alignas(32) int32_t negative[8];
    for (size_t k = 0; k < 8; ++k) {
      const reference::ElementValue g =
          reference::ElementOf(gate, row, col + k);
      // Assigned when kHasUp.
      // NOLINTNEXTLINE(misc-const-correctness)
      reference::ElementValue u{1, 0};
      // NOLINTNEXTLINE(misc-const-correctness)
      int up_exponent = 0;
      if constexpr (kHasUp) {
        u = reference::ElementOf(*up, row, col + k);
        up_exponent = u.x + up->kx - reference::Fraction(up->w);
      }
      const reference::detail::Number number = reference::detail::SwiGluElement(
          g.integer, g.x + gate.kx - reference::Fraction(gate.w), u.integer,
          up_exponent);
      mantissa[k] = static_cast<uint32_t>(number.magnitude >> 32);
      exponent[k] =
          number.magnitude == 0 ? kZeroExponent : number.exponent + 32;
      negative[k] = number.negative ? -1 : 0;
    }
    return {Load(mantissa), Load(exponent), Load(negative)};
  }
};

// Returns the largest exponent of a block of numbers, kZeroExponent when all
// are zero.
inline int32_t LargestExponent(const WordNumbers (&n)[4]) {
  return MaxLane(
      _mm256_max_epi32(_mm256_max_epi32(n[0].exponent, n[1].exponent),
                       _mm256_max_epi32(n[2].exponent, n[3].exponent)));
}

// Returns the largest mantissa among the numbers of the exponent `e`.
inline uint32_t LargestMantissa(const WordNumbers (&n)[4], int32_t e) {
  const __m256i ee = _mm256_set1_epi32(e);
  __m256i best = _mm256_setzero_si256();
  for (const WordNumbers& v : n) {
    best = _mm256_max_epu32(
        best, _mm256_and_si256(v.mantissa, _mm256_cmpeq_epi32(v.exponent, ee)));
  }
  return MaxLaneUnsigned(best);
}

// Returns the largest exponent of the results of the tensor, kZeroExponent
// when they are all zero. Only the elements that can hold the largest result
// go through the chain: the result of an element is within one bit of the top
// bit of the product |gate up| (at least half of it for a gate that is not
// negative), so an element whose product is more than 2 bits below the largest
// product of a non-negative gate seen so far by the thread, with a margin of a
// bit, cannot be the largest.
template <int kGateWidth, int kUpWidth, bool kHasUp>
inline int32_t TensorExponent(const Inputs<kGateWidth, kUpWidth, kHasUp>& in) {
  const ActView& gate = in.gate;
  int32_t largest = kZeroExponent;
#ifdef _OPENMP
#pragma omp parallel reduction(max : largest)
#endif
  {
    int32_t bound = kZeroExponent;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 8)
#endif
    for (size_t row = 0; row < gate.rows; ++row) {
      for (size_t block = 0; block < gate.cols / 32; ++block) {
        const BlockScales s = in.ScalesOf(row, block);
        __m256i top[4], nonnegative[4];
        __m256i best = _mm256_set1_epi32(kZeroExponent);
        for (size_t v = 0; v < 4; ++v) {
          const Operands o = in.OperandsAt(row, block * 32 + v * 8, s);
          top[v] = ProductTop(o, s, &nonnegative[v]);
          best = _mm256_max_epi32(
              best, _mm256_blendv_epi8(_mm256_set1_epi32(kZeroExponent), top[v],
                                       nonnegative[v]));
        }
        bound = std::max(bound, MaxLane(best));
        for (size_t v = 0; v < 4; ++v) {
          // The top bit of a result is at most 1 above that of its product,
          // and at least 1 below it for a gate that is not negative; the top
          // bit of the number of exponent e is e + 31. Without either bound
          // every nonzero element is a candidate.
          const int32_t from_bound =
              bound == kZeroExponent ? kZeroExponent : bound - 3;
          const int32_t from_result =
              largest == kZeroExponent ? kZeroExponent : largest + 31 - 2;
          const __m256i candidate = _mm256_cmpgt_epi32(
              top[v], _mm256_set1_epi32(std::max(from_bound, from_result)));
          if (_mm256_testz_si256(candidate, candidate)) continue;
          const WordNumbers n = in.VectorNumbers(row, block * 32 + v * 8, s);
          largest = std::max(largest, MaxLane(n.exponent));
        }
      }
    }
  }
  return largest;
}

// Computes the output of the row `row`.
template <int kGateWidth, int kUpWidth, bool kHasUp>
inline void RoundRow(const Inputs<kGateWidth, kUpWidth, kHasUp>& in, size_t row,
                     int ko, const Out& out) {
  const size_t cols = in.gate.cols;
  for (size_t block = 0; block < cols / 32; ++block) {
    const BlockScales s = in.ScalesOf(row, block);
    WordNumbers n[4];
    in.BlockNumbers(row, block, s, n);
    uint16_t* codes = out.code + row * out.ystride + block * 32;
    const int32_t e = LargestExponent(n);
    if (e == kZeroExponent) {
      for (size_t k = 0; k < 32; ++k) codes[k] = 0;
      out.scale[row * out.sstride + block] = 0;
      continue;
    }
    const uint32_t byte = ScaleByteOf(LargestMantissa(n, e), e, ko);
    out.scale[row * out.sstride + block] = static_cast<uint8_t>(byte);
    const RoundingBlock rounding = RoundingOf(byte, ko);
#pragma GCC unroll 4
    for (size_t v = 0; v < 4; ++v) {
      StoreCodes(codes + v * 8, RoundedCodes(n[v], rounding));
    }
  }
  for (size_t m = cols; m < out.ystride; ++m) {
    out.code[row * out.ystride + m] = 0;
  }
  for (size_t b = cols / 32; b < out.sstride; ++b) {
    out.scale[row * out.sstride + b] = 0;
  }
}

// Computes out = silu(gate) up, or silu(gate) without `up`, at the output
// scale `ko` (kAutoOutputScale: the largest exponent of the results).
template <int kGateWidth, int kUpWidth, bool kHasUp>
inline int Run(const ActView& gate, const ActView* up, int ko, const Out& out) {
  const Inputs<kGateWidth, kUpWidth, kHasUp> in{gate, up};
  if (ko == reference::kAutoOutputScale) {
    const int32_t largest = TensorExponent(in);
    // The top value of the scale 2^ko is 360945 2^ko, above 2^18; the largest
    // number is 2^(e + 32) at most.
    ko = largest == kZeroExponent ? 0 : largest + 14;
  }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 8)
#endif
  for (size_t row = 0; row < gate.rows; ++row) {
    RoundRow(in, row, ko, out);
  }
  return ko;
}

}  // namespace detail

// Computes out = silu(gate) up (the reference's SwiGlu into MF16-A): the
// shapes of the gate and up are the same. `ko` is the output scale
// (reference::kAutoOutputScale: the smallest that clips nothing); `scale`
// (may be null) receives it. Returns the flags, always 0.
inline unsigned SwiGlu(const ActView& gate, const ActView& up, int ko,
                       const Out& out, int* scale = nullptr) {
  reference::CheckSameShape(gate, up);
  int chosen = 0;
  if (gate.w == 16 && up.w == 16) {
    chosen = detail::Run<16, 16, true>(gate, &up, ko, out);
  } else if (gate.w == 16) {
    chosen = detail::Run<16, 8, true>(gate, &up, ko, out);
  } else if (up.w == 16) {
    chosen = detail::Run<8, 16, true>(gate, &up, ko, out);
  } else {
    chosen = detail::Run<8, 8, true>(gate, &up, ko, out);
  }
  if (scale != nullptr) *scale = chosen;
  return 0;
}

// Computes out = x sigmoid(x), SiLU, into MF16-A.
inline unsigned Silu(const ActView& x, int ko, const Out& out,
                     int* scale = nullptr) {
  const int chosen = x.w == 16 ? detail::Run<16, 16, false>(x, nullptr, ko, out)
                               : detail::Run<8, 8, false>(x, nullptr, ko, out);
  if (scale != nullptr) *scale = chosen;
  return 0;
}

}  // namespace mf::intel

#endif  // MF_KERNELS_CPU_INTEL_MATH_SWIGLU_HPP_
