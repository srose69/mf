// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The scalar reference of the elementwise functions of a layer on MF-A tensors
// (MF8-A, MF16-A): exp2, exp, log2 and pow, written as the integer arithmetic
// of the lattice, with no floating-point type and no libm. The result is
// MF16-A, by the rule of the output of a product (formats/mf16a.hpp), and is
// the same bits on every device. Every function is one fixed chain of 32-bit
// integer operations on every element (additions, small multiplies, the high
// word of a 32 x 32 product, table reads), with no branch on the data except
// the domain, so a kernel is the same chain on every lane: mul.hi.u32 on a CUDA
// device, vpmuludq on AVX2.
//
// An element is x = K mu 2^e: the lattice integer K of its code (linear, below
// 2^16) times the scale of its block, mu 2^x with mu = 8 + i the three bits of
// the scale byte and x its exponent. The functions read the bits as a
// fixed-point number: the integer part of the argument of exp2 is the exponent
// of the result, the exponent of the argument of log2 is the integer part of
// the result, and what is left is the fraction F of a mantissa 1 + F or of a
// power 2^F, which small tables take to a remainder below 2^-16 (exp2) or 2^-18
// (log2). The logarithm of an element is a sum, so log2 takes the exponent
// from the byte and from the length of K and adds log2(mu / 8) from a table of
// eight; the product K mu is formed only for the argument of exp2. Neither
// function has a square, a division or a loop:
//
//   exp2(F), F = j1 / 256 + j2 / 65536 + r:  2^F = T1[j1] T2[j2] (1 + g),
//     g = r ln 2 < 2^-16.5. With the tables as the fractions a = T1 - 1,
//     b = T2 - 1 (0.32 fixed point) t = a + b + a b is T - 1, and 2^F - 1 =
//     t + g + t g. Two multiplies deep: a b and g start together, then t g.
//     The dropped term g^2 / 2 is below 2^-34; the truncations of the five
//     steps add up to 2^-29.5 at most.
//   log2(1 + F): u1 = (1 + F) c1[j1] lies within 2^-6 of 1, u2 = u1 c2[j2]
//     within 2^-12 and u3 = u2 c3[j3] within 2^-18, where c2 = 1 + (64 - j2) /
//     2^12 and c3 = 1 + (64 - j3) / 2^18: the multiply by c2 and c3 is a
//     multiply by a small integer. Each stage keeps only the remainder
//     r = u - 1 (32 fractional bits, signed) and adds the logarithm of its
//     reciprocal from a table: log2(1 + F) = L1[j1] + L2[j2] + L3[j3] + r3 /
//     ln 2; the dropped term r3^2 / (2 ln 2) is below 2^-36. The fraction is a
//     fixed-point word whose roundings add up to 2^-28 absolute: right for a
//     result of 1 or more, which is every argument outside [1/2, 2).
//   log2(x), x in [1/2, 2): the staged chain would lose the small results, so
//     u = x - 1 is taken exactly (an integer d, as x = v 2^e with v below
//     2^20), and log2(1 + u) = u g(u), g(u) = log2(1 + u) / u: a table of 192
//     intervals of 2^-7 with a polynomial of degree 3 in the offset from the
//     centre (Horner, three multiplies) gives g in Q30, and the product u g is
//     taken with both words, so the relative error is that of g alone.
//   exp(x) = 2^(x log2 e): the product V C of the integer V of the argument
//     and log2 e in two words (the second adds its high word to the first, a
//     unit of 2^-31) is a 52-bit integer of two words, so the fraction of the
//     exponent keeps 2^-30 whatever the size of x; its integer part and its
//     fraction are shifts of the two words, and the rest is exp2.
//   pow(x, y) = 2^(y log2 x): log2 x is a number of a 32-bit mantissa m, so
//     the product w m of the integer w of y is exact in two words, and its
//     error is that of log2 x times |z|, z = y log2 x: 2^-28.8 |z|. The
//     exponent z is shifted out of the two words as for exp.
//
// The result is a normalized 32-bit mantissa. Over every argument the relative
// error of exp2 is below 2^-29.7, of exp below 2^-29.5, of log2 below 2^-28.8,
// and of pow below 2^-28.8 |z| (2^-29.1 for |z| below 1, 2^-24.5 at 16, 2^-18.5
// at 1000; it grows as the logarithm of the power does), all below the 2^-16 of
// the half step of MF16-A at the largest code of a block as long as |z| is
// below 2^10. The result differs from the correctly rounded one by a code
// (never by more: the error is below 1.02 u) in the rare cases that a node lies
// within the error: measured on tensors of a wide family of distributions
// (normal, uniform, heavy tailed, outliers, blocks of different scales,
// arguments next to 1 and to the powers of two, both widths of the input), in 1
// element of 10^4 at most. The one exception is the argument so small that 1 +
// x lies on a tie of the output grid on the coarse grid of MF8-A, where the
// exact value is the tie plus x^2 / 2, below what 32 bits tell: the
// exponential of an argument of 2^-17 or less. (The tables are
// function_tables.hpp.)
//
// The rounding into MF16-A needs no search for the length of a number: the
// results are left-aligned (bit 63 of the magnitude set), so the top of a
// number is its exponent plus 64, the largest number of a block is the largest
// pair (exponent, magnitude), and the scale byte, which is monotone in the
// magnitude, is taken once per block from it.
//
// The domains. 2^z of z = 2^14 or more (the exponential of x from 11356) is the
// largest value of the output scale (kSaturated), of z = -2^14 or less zero;
// every result inside the domain is rounded as it is, whatever its exponent.
// log2 of zero is the largest negative value (kSaturated), of a negative value
// zero (kInvalid). pow of a negative base is zero (kInvalid); of the base zero
// it is zero for a positive power, 1 for the power 0 and the largest value
// (kSaturated) for a negative one; of any other base to the power 0 it is 1.
#ifndef MF_KERNELS_REFERENCE_FUNCTIONS_HPP_
#define MF_KERNELS_REFERENCE_FUNCTIONS_HPP_

#include <algorithm>
#include <bit>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "kernels/reference/function_tables.hpp"
#include "kernels/reference/ops.hpp"
#include "kernels/reference/pair.hpp"
#include "mf/base.hpp"
#include "mf/formats/mf16a.hpp"
#include "mf/out.hpp"

namespace mf::reference {

// The output scale that the functions choose from the results.
constexpr int kAutoOutputScale = INT32_MIN;

// The flags of a function: an element outside its domain, and a result that was
// set to the largest value.
constexpr unsigned kInvalid = 1, kSaturated = 2;

namespace detail {

// The exponent of a number that stands for a result beyond the domain (the
// largest value of the output scale whatever it is). A result inside the
// domain, 2^z with |z| below 2^14, has the exponent below 2^14, so none of
// them reaches it and every one is rounded as it is.
constexpr int kSaturatedExponent = 1 << 15;

// A number (+/-) magnitude 2^exponent, left-aligned: bit 63 of the magnitude is
// set, or the magnitude is zero.
struct Number {
  uint64_t magnitude;
  int exponent;
  bool negative;
};

// Returns the number m 2^exponent of a 32-bit mantissa with its top bit set.
inline Number Aligned(uint32_t m, int exponent, bool negative) {
  return {uint64_t{m} << 32, exponent - 32, negative};
}

// Returns the number m 2^exponent of a 64-bit integer, left-aligned; zero for
// m = 0.
inline Number NumberOf(uint64_t m, int exponent, bool negative) {
  if (m == 0) return {0, 0, false};
  const int lead = std::countl_zero(m);
  return {m << lead, exponent - lead, negative};
}

// Returns the number of the largest value of the output scale, of a sign.
inline Number Largest(bool negative) {
  return {uint64_t{1} << 63, kSaturatedExponent, negative};
}

// Returns whether a number stands for a result beyond the domain.
inline bool IsSaturated(const Number& n) {
  return n.magnitude != 0 && n.exponent >= kSaturatedExponent;
}

// Returns the magnitude of the lattice integer of an element (below 2^20).
inline uint32_t Magnitude(int64_t v) { return uint32_t(v < 0 ? -v : v); }

// Returns the exponent of the top bit of a number plus one, INT_MIN for zero.
inline int TopOf(const Number& n) {
  return n.magnitude == 0 ? INT_MIN : n.exponent + 64;
}

// Returns whether a is larger than b in magnitude.
inline bool Larger(const Number& a, const Number& b) {
  return a.exponent != b.exponent ? a.exponent > b.exponent
                                  : a.magnitude > b.magnitude;
}

// Returns the high 32 bits of the 32 x 32 bit product.
inline uint32_t MulHi(uint32_t a, uint32_t b) {
  return uint32_t((uint64_t{a} * b) >> 32);
}

// Returns the high 32 bits of the product of an unsigned and a signed word.
inline int32_t MulHiMixed(uint32_t a, int32_t b) {
  return int32_t((int64_t{a} * b) >> 32);
}

// Returns the same rounded to the nearest integer (ties up): half the error of
// MulHiMixed, which cuts.
inline int32_t MulHiMixedNearest(uint32_t a, int32_t b) {
  return int32_t((int64_t{a} * b + (int64_t{1} << 31)) >> 32);
}

// Returns the high 32 bits of the signed 32 x 32 bit product.
inline int32_t MulHiSigned(int32_t a, int32_t b) {
  return int32_t((int64_t{a} * b) >> 32);
}

// Returns (1 + u) (1 + e) - 1 for u and e with 32 fractional bits (signed): the
// product of two factors kept as the offsets from 1, so the factor itself (up
// to 1 and a little above, 33 bits) never leaves the word. The offset saturates
// at -1/2, the word's end: a factor within a step of 1/2 may round below it.
inline int32_t Compounded(int32_t u, int32_t e) {
  const int64_t sum =
      int64_t{u} + e + ((int64_t{u} * e + (int64_t{1} << 31)) >> 32);
  return int32_t(std::max<int64_t>(sum, INT32_MIN));
}

// A two-word unsigned integer: the product of two words, or a value that does
// not fit one.
struct Wide {
  uint32_t high, low;
};

// Returns the full product of two words.
inline Wide MulWide(uint32_t a, uint32_t b) { return {MulHi(a, b), a * b}; }

// Returns the number of bits of `v`, 0 for zero, as an int (the standard
// library of GCC 12, the host compiler of nvcc, returns the type of `v`).
template <class T>
inline int BitWidth(T v) {
  return static_cast<int>(std::bit_width(v));
}

// Returns the number of bits of w, 0 for zero.
inline int BitsOf(Wide w) {
  return w.high != 0 ? 32 + BitWidth(w.high) : BitWidth(w.low);
}

// Returns the low 32 bits of w >> s.
inline uint32_t ShiftRight(Wide w, int s) {
  if (s >= 64) return 0;
  if (s >= 32) return w.high >> (s - 32);
  if (s == 0) return w.low;
  return (w.low >> s) | (w.high << (32 - s));
}

// Returns the number w 2^exponent of a two-word integer, to 32 bits.
inline Number Normalized(Wide w, int exponent, bool negative) {
  const int bits = BitsOf(w);
  const uint32_t mantissa =
      bits <= 32 ? w.low << (32 - bits) : ShiftRight(w, bits - 32);
  return Aligned(mantissa, exponent + bits - 32, negative);
}

// Returns the product of two numbers of 32-bit mantissas, left-aligned, cut to
// 32 bits (the low word of the product decides one bit of a halving).
inline Number Multiplied(const Number& a, const Number& b) {
  const uint32_t x = uint32_t(a.magnitude >> 32);
  const uint32_t y = uint32_t(b.magnitude >> 32);
  const uint32_t high = MulHi(x, y), low = x * y;
  const bool whole = high >= 0x80000000u;
  const uint32_t mantissa = whole ? high : (high << 1) | (low >> 31);
  return Aligned(mantissa,
                 (a.exponent + 32) + (b.exponent + 32) + (whole ? 32 : 31),
                 a.negative != b.negative);
}

// ---------------------------------------------------------------- 2^z

// Splits z = (+/-) w 2^q into the integer part `k` and the fraction `f` (32
// bits) of its floor; returns false for a magnitude of 2^14 or more.
inline bool SplitFixed(Wide w, int q, bool negative, int* k, uint32_t* f) {
  *k = 0;
  *f = 0;
  if (w.high == 0 && w.low == 0) return true;
  if (BitsOf(w) + q > 14) return false;
  uint32_t whole, fraction;
  if (q >= 0) {
    // BitsOf(w) + q <= 14 bounds q.
    // NOLINTNEXTLINE(clang-analyzer-core.BitwiseShift)
    whole = w.low << q;
    fraction = 0;
  } else {
    const int s = -q;
    whole = ShiftRight(w, s);
    // s is 1 .. 31 in the second branch.
    // NOLINTNEXTLINE(clang-analyzer-core.BitwiseShift)
    fraction = s >= 32 ? ShiftRight(w, s - 32) : w.low << (32 - s);
  }
  if (negative) {
    *k = -int(whole) - (fraction != 0 ? 1 : 0);
    *f = 0u - fraction;
  } else {
    *k = int(whole);
    *f = fraction;
  }
  return true;
}

// Returns 2^f - 1 with 32 fractional bits for the fraction f of 32 bits (the
// largest value, a result within the error of 2, is 2^32 - 1).
inline uint32_t Exp2Fraction(uint32_t f) {
  const uint32_t a = kExp2Coarse[f >> 24], b = kExp2Fine[(f >> 16) & 255];
  const uint32_t g = MulHi(f & 0xFFFFu, kLn2);  // r ln 2 in units of 2^-32.
  const uint32_t t = a + b + MulHi(a, b);
  const uint32_t sum = t + g;
  const uint32_t y = sum + MulHi(t, g);
  return (sum < t || y < sum) ? UINT32_MAX : y;
}

// Returns the number of the result of an argument beyond the domain: the
// largest value for a positive one (and sets the flag), zero for a negative.
inline Number Beyond(bool negative, unsigned* flags) {
  if (negative) return {0, 0, false};
  *flags |= kSaturated;
  return {uint64_t{1} << 63, kSaturatedExponent, false};
}

// Returns 2^z for z = (+/-) w 2^q as a number; beyond the domain (|z| of 2^14
// or more) the number of Beyond and its flag.
inline Number PowerOfTwo(Wide w, int q, bool negative, unsigned* flags) {
  int k;
  uint32_t f;
  if (!SplitFixed(w, q, negative, &k, &f)) return Beyond(negative, flags);
  // The mantissa 1.31 of 2^k (1 + y): the top bit set, the bits of y below.
  return Aligned(0x80000000u | (Exp2Fraction(f) >> 1), k - 31, false);
}

// Returns e^x for x = (+/-) v 2^exponent as a number: 2^(x log2 e), with
// log2 e in two words so that the product has the 2^-30 of the fraction
// whatever the size of x (below 2^14). The product V C, V below 2^20, is a
// 52-bit integer of two words, with a unit of 2^-31 (the word of the fraction
// of C adds its high word to the low word of the other).
inline Number ExpElement(uint32_t v, int exponent, bool negative,
                         unsigned* flags) {
  if (v == 0) return PowerOfTwo({0, 0}, 0, false, flags);
  if (exponent > 0) {  // The integer part has no bits to spare below.
    if (BitWidth(v) + exponent > 14) return Beyond(negative, flags);
    v <<= exponent;
    exponent = 0;
  }
  Wide y = MulWide(v, kLog2e[0]);
  const uint32_t low = MulHi(v, kLog2e[1]);
  y.low += low;
  y.high += y.low < low ? 1u : 0u;
  return PowerOfTwo(y, exponent - 31, negative, flags);
}

// ---------------------------------------------------------------- log2

// The three stages that take 1 + f to 1 + r3, |r3| < 2^-18, by multiplying with
// c1 (a table of 10 bits), c2 = 1 + d2 2^-12 and c3 = 1 + d3 2^-18 (small
// integers d2 and d3): (1 + f) c1 c2 c3 = 1 + r3. The log2 and the reciprocal
// are both built on it.
struct Reduction {
  unsigned j1, j2, j3;
  int32_t d2, d3, r3;  // r3 has 32 fractional bits.
};

inline Reduction Reduce(uint32_t f) {
  const unsigned j1 = f >> 26;
  // r1 = (1 + f) c1 - 1, |r1| < 2^-6.
  const int32_t r1 =
      kLog2Residual1[j1] + int32_t(MulHi(f & 0x3FFFFFFu, kLog2Scale1[j1]));
  const unsigned j2 = unsigned((r1 + (1 << 26)) >> 20);
  const int32_t d2 = 64 - int32_t(j2);
  // r2 = r1 + d2 2^-12 + r1 d2 2^-12, in [-2^-14, 2^-12).
  const int32_t r2 = r1 + d2 * (1 << 20) + (((r1 >> 5) * d2) >> 7);
  const unsigned j3 = unsigned((r2 + (1 << 20)) >> 14);
  const int32_t d3 = 64 - int32_t(j3);
  // r3 = r2 + d3 2^-18 + r2 d3 2^-18, |r3| < 2^-18.
  const int32_t r3 = r2 + d3 * (1 << 14) + ((r2 * d3) >> 18);
  return {j1, j2, j3, d2, d3, r3};
}

// Returns log2(1 + f) with 31 fractional bits, modulo 2^32, for the fraction f
// (32 bits): the sum is below 2^32 once log2(mu / 8) is added.
inline uint32_t Log2Fraction(uint32_t f) {
  const Reduction r = Reduce(f);
  const int32_t linear = (r.r3 * kInvLn2) >> 16;
  return kLog2Table1[r.j1] + uint32_t(kLog2Table2[r.j2]) +
         uint32_t(kLog2Table3[r.j3]) + uint32_t(linear >> 1);
}

// Returns u = 1 / (1 + f) - 1 with 32 fractional bits, in [-1/2, 0], for the
// fraction f (32 bits): a quadratic in the offset t from the centre of the
// interval of the top nine bits of f (Horner, two multiplies). The reciprocal
// 1 + u, between 1/2 and 1, keeps 32 fractional bits (at 1/2 a word of the
// fraction of 1 + u alone would keep 31).
inline int32_t ReciprocalOffset(uint32_t f) {
  // t = (f - c) 512 in [-1/2, 1/2): the low 23 bits of f, centred.
  const int32_t t = int32_t((f << 9) ^ 0x80000000u);
  const int32_t* a = kReciprocalPolynomial[f >> 23];
  return a[0] + MulHiSigned(t, a[1] + MulHiSigned(t, a[2]));
}

// Returns 1 / (1 + f) as a number, for the fraction f (32 bits).
inline Number ReciprocalOf(uint32_t f) {
  return NumberOf(uint64_t((int64_t{1} << 32) + ReciprocalOffset(f)), -32,
                  false);
}

// Returns the fraction of 1 + u (32 bits, cut) for a number u below 1: u
// itself. Zero for a u below 2^-32 or beyond the domain, all ones for a u that
// rounded up to 1.
inline uint32_t FractionOfNumber(const Number& u) {
  const uint32_t mantissa = uint32_t(u.magnitude >> 32);
  const int shift = -(u.exponent + 32) - 32;  // u = mantissa 2^-(32 + shift).
  if (mantissa == 0 || shift >= 32) return 0;
  return shift < 0 ? 0xFFFFFFFFu : mantissa >> shift;
}

// Returns the fraction f (32 bits) of the mantissa 1 + f of v > 0.
inline uint32_t FractionOf(uint32_t v) {
  return (v << (32 - BitWidth(v))) << 1;
}

// Returns the number of an integer `whole` and a fraction of 31 bits, negated
// when `negative`.
inline Number PackLog(bool negative, uint32_t whole, uint32_t fraction) {
  if (whole > 0) {
    const int bits = BitWidth(whole);
    return Aligned((whole << (32 - bits)) | (fraction >> (bits - 1)), bits - 32,
                   negative);
  }
  if (fraction == 0) return {0, 0, false};
  const int lz = std::countl_zero(fraction);
  return Aligned(fraction << lz, -31 - lz, negative);
}

// Returns log2(x) for x = v 2^exponent in [1/2, 2), x != 1, with the relative
// precision of a float: x - 1 = d 2^exponent is an exact integer d (v is below
// 2^20), so u = x - 1 is a 31-bit fixed-point number with no rounding, and
// log2(1 + u) = u g(u) has the relative error of g alone, which a table of 192
// intervals with a polynomial of degree 3 in the offset from the centre gives
// to 2^-29 (the absolute error of log2 in the fraction of the staged chain
// would be a large part of a small result).
inline Number Log1pElement(uint32_t v, int exponent) {
  const int32_t d = int32_t(v) - (int32_t{1} << (-exponent & 31));
  if (d == 0) return {0, 0, false};
  // The exponent is -19 .. 0 for x in [1/2, 2).
  // NOLINTNEXTLINE(clang-analyzer-core.BitwiseShift)
  const int32_t u = d * (int32_t{1} << (31 + exponent));  // Q31, -1/2 <= u < 1.
  const uint32_t j = (uint32_t(u) + (1u << 30)) >> 24;
  // The offset from the centre of the interval, |t| <= 1/2 in Q32.
  const int32_t t =
      int32_t(uint32_t(u) - ((j << 24) + (1u << 23) - (1u << 30))) * 256;
  const int32_t* c = kLog1pCoefficients[j];
  int32_t p = c[2];
  p = c[1] + MulHiSigned(t, p);
  p = c[0] + MulHiSigned(t, p);
  const uint32_t g = kLog1pA0[j] + uint32_t(MulHiSigned(t, p));  // Q30.
  const uint32_t magnitude = u < 0 ? 0u - uint32_t(u) : uint32_t(u);
  const int lead = std::countl_zero(magnitude);
  // The product of the two words, normalized with its low word so that no bit
  // is lost: the high word is 2^29 .. 2^31, so 1 to 3 leading zeros.
  const uint32_t normalized = magnitude << lead;
  const uint32_t high = MulHi(normalized, g), low = normalized * g;
  const int lead_product = std::countl_zero(high);
  const uint32_t mantissa =
      (high << lead_product) | (low >> (32 - lead_product));
  return Aligned(mantissa, -29 - lead - lead_product, u < 0);
}

// Returns log2 of the element K (8 + i) 2^exponent, K > 0. The exponent of the
// result is the exponent of the byte, the length of K and 3 (the top bit of
// mu), and the fractions of log2(K) and log2(mu / 8) add up, their carry going
// into the exponent by the addition itself. An element within [1/2, 2) goes
// to Log1pElement, whose result is a small number of full relative precision.
inline Number Log2Element(uint32_t k, unsigned i, int exponent) {
  const uint32_t v = k * (8 + i);  // The integer of the element, below 2^20.
  const int length = BitWidth(v) + exponent;  // 2^(length-1) <= x < 2^length
  if (length == 0 || length == 1) return Log1pElement(v, exponent);
  const int bits = BitWidth(k);
  const uint32_t f = (k << (32 - bits)) << 1;  // The bits of K below the top.
  const uint32_t sum = Log2Fraction(f) + kLog2Mu[i];
  const int whole = exponent + bits + 2 + int(sum >> 31);
  const uint32_t fraction = sum & 0x7FFFFFFFu;
  if (whole >= 0) return PackLog(false, uint32_t(whole), fraction);
  // A negative result: -(whole + fraction) = (-whole - 1) + (1 - fraction).
  if (fraction == 0) return PackLog(true, uint32_t(-whole), 0);
  return PackLog(true, uint32_t(-whole) - 1, (1u << 31) - fraction);
}

// Returns x^y for x = K (8 + i) 2^xe and y = (+/-) w 2^ye as a number: 2^z with
// z = y log2(x). log2(x) is a number of a 32-bit mantissa m, so the product
// w m is exact in two words, and the error of z is that of log2(x) (a relative
// 2^-28.8) times |z|: the result is right to 2^-28.8 |z|. A base below zero is
// out of the domain (zero, flag), a base of zero is 0 for a positive power, 1
// for the power 0 and the largest value for a negative one.
inline Number PowElement(int64_t k, unsigned i, int xe, int64_t y, int ye,
                         unsigned* flags) {
  if (k < 0) {
    *flags |= kInvalid;
    return {0, 0, false};
  }
  if (k == 0) {
    if (y > 0) return {0, 0, false};
    if (y < 0) return Beyond(false, flags);
    return PowerOfTwo({0, 0}, 0, false, flags);
  }
  const Number logarithm = Log2Element(uint32_t(k), i, xe);
  if (logarithm.magnitude == 0 || y == 0) {
    return PowerOfTwo({0, 0}, 0, false, flags);
  }
  const uint32_t mantissa = uint32_t(logarithm.magnitude >> 32);
  const Wide z = MulWide(uint32_t(y < 0 ? -y : y), mantissa);
  return PowerOfTwo(z, ye + logarithm.exponent + 32,
                    logarithm.negative != (y < 0), flags);
}

// ---------------------------------------------------------------- rounding

// Rounds the numbers of one block of at most 32 into MF16-A codes and the scale
// byte, as the output of a product of the output scale 2^ko: the byte is the
// smallest that clips nothing, taken from the largest number alone (the byte
// is monotone in the magnitude), and the codes are the nearest nodes of the
// numbers themselves, each at its own exponent.
inline void RoundBlock(const Number* v, size_t count, int ko, uint16_t* codes,
                       uint8_t* scale) {
  const Number* largest = nullptr;
  for (size_t k = 0; k < count; ++k) {
    if (v[k].magnitude != 0 && (largest == nullptr || Larger(v[k], *largest)))
      largest = &v[k];
  }
  if (largest == nullptr) {
    for (size_t k = 0; k < count; ++k) codes[k] = 0;
    *scale = 0;
    return;
  }
  const uint32_t byte =
      Mf16aNeed(u128{largest->magnitude}, largest->exponent + 13 - ko + 3);
  for (size_t k = 0; k < count; ++k) {
    const i128 magnitude = i128(v[k].magnitude);
    codes[k] = Mf16aCode(v[k].negative ? -magnitude : magnitude,
                         v[k].exponent + 13 - ko, byte);
  }
  *scale = uint8_t(byte);
}

// Returns the output scale for `values`: `ko`, or for kAutoOutputScale the
// smallest that leaves no finite value above the top of the scale of the
// largest block. `any_saturated` receives whether some value stands for a
// result beyond the domain.
inline int ChooseScale(const std::vector<Number>& values, int ko,
                       bool* any_saturated) {
  int top = INT_MIN;
  bool saturated = false;
  const size_t count = values.size();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(max : top) \
    reduction(|| : saturated)
#endif
  for (size_t i = 0; i < count; ++i) {
    if (IsSaturated(values[i])) {
      saturated = true;
    } else {
      top = std::max(top, TopOf(values[i]));
    }
  }
  *any_saturated = saturated;
  // The top value of the scale 2^ko is 360945 2^ko, above 2^18.
  if (ko == kAutoOutputScale) return top == INT_MIN ? 0 : top - 18;
  return ko;
}

// Returns the number of a saturated value under the output scale 2^ko: far
// above the top of the scale, so it rounds to the largest node of its block
// whatever the others are.
inline Number Clipped(const Number& n, int ko) {
  return {uint64_t{1} << 63, ko + 40 - 63, n.negative};
}

// Rounds the rows x cols numbers `values` into the pair `out` (MF16x2-A) with
// the output scale 2^ko of its hi plane, once, by the rule of RoundToPair, and
// returns the scale.
inline int RoundAll(const std::vector<Number>& values, size_t rows, size_t cols,
                    int ko, const PairOut& out) {
  bool any_saturated = false;
  ko = ChooseScale(values, ko, &any_saturated);
  std::vector<Exact> exact(values.size());
  const size_t count = values.size();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (size_t i = 0; i < count; ++i) {
    const Number n =
        IsSaturated(values[i]) ? Clipped(values[i], ko) : values[i];
    const i128 magnitude = i128(n.magnitude);
    exact[i] = {n.negative ? -magnitude : magnitude, n.exponent};
  }
  RoundToPair(exact, rows, cols, ko, out);
  return ko;
}

// Rounds the rows x cols numbers `values` into `out` with the output scale 2^ko
// (kAutoOutputScale: the smallest that leaves no finite value above the top of
// the scale of the largest block) and returns the scale.
inline int RoundAll(const std::vector<Number>& values, size_t rows, size_t cols,
                    int ko, const Out& out) {
  bool any_saturated = false;
  ko = ChooseScale(values, ko, &any_saturated);
  std::vector<Number> fixed;
  if (any_saturated) {
    fixed = values;
    std::ranges::transform(fixed, fixed.begin(), [ko](const Number& n) {
      return IsSaturated(n) ? Clipped(n, ko) : n;
    });
  }
  const std::vector<Number>& v = any_saturated ? fixed : values;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (size_t n = 0; n < rows; ++n) {
    for (size_t b = 0; b * 32 < cols; ++b) {
      const size_t first = b * 32, count = std::min<size_t>(32, cols - first);
      RoundBlock(&v[n * cols + first], count, ko,
                 out.code + n * out.ystride + first,
                 out.scale + n * out.sstride + b);
    }
    for (size_t m = cols; m < out.ystride; ++m)
      out.code[n * out.ystride + m] = 0;
    for (size_t b = (cols + 31) / 32; b < out.sstride; ++b)
      out.scale[n * out.sstride + b] = 0;
  }
  return ko;
}

}  // namespace detail

// The operations below write out = f(x) elementwise into `out`: an MF16-A
// tensor (Out) or a pair of them (PairOut, MF16x2-A), the result rounded once
// with the output scale 2^ko (kAutoOutputScale: the smallest that clips
// nothing). They return the flags; `scale` (may be null) receives the output
// scale.

// Computes out = 2^x.
template <class Target>
inline unsigned Exp2(const ActView& x, int ko, const Target& out,
                     int* scale = nullptr) {
  using detail::Number;
  std::vector<Number> result(x.rows * x.cols, Number{0, 0, false});
  unsigned flags = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(| : flags)
#endif
  for (size_t n = 0; n < x.rows; ++n) {
    for (size_t m = 0; m < x.cols; ++m) {
      const ElementValue v = ElementOf(x, n, m);
      result[n * x.cols + m] =
          detail::PowerOfTwo({0, detail::Magnitude(v.integer)},
                             v.x + x.kx - Fraction(x.w), v.integer < 0, &flags);
    }
  }
  const int chosen = detail::RoundAll(result, x.rows, x.cols, ko, out);
  if (scale != nullptr) *scale = chosen;
  return flags;
}

// Computes out = e^x.
template <class Target>
inline unsigned Exp(const ActView& x, int ko, const Target& out,
                    int* scale = nullptr) {
  using detail::Number;
  std::vector<Number> result(x.rows * x.cols, Number{0, 0, false});
  unsigned flags = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(| : flags)
#endif
  for (size_t n = 0; n < x.rows; ++n) {
    for (size_t m = 0; m < x.cols; ++m) {
      const ElementValue v = ElementOf(x, n, m);
      result[n * x.cols + m] =
          detail::ExpElement(detail::Magnitude(v.integer),
                             v.x + x.kx - Fraction(x.w), v.integer < 0, &flags);
    }
  }
  const int chosen = detail::RoundAll(result, x.rows, x.cols, ko, out);
  if (scale != nullptr) *scale = chosen;
  return flags;
}

// Computes out = x^y (the same shape).
template <class Target>
inline unsigned Pow(const ActView& x, const ActView& y, int ko,
                    const Target& out, int* scale = nullptr) {
  using detail::Number;
  CheckSameShape(x, y);
  std::vector<Number> result(x.rows * x.cols, Number{0, 0, false});
  unsigned flags = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(| : flags)
#endif
  for (size_t n = 0; n < x.rows; ++n) {
    for (size_t m = 0; m < x.cols; ++m) {
      const uint8_t byte = x.scale[n * x.sstride + m / 32];
      const ElementValue v = ElementOf(y, n, m);
      result[n * x.cols + m] =
          detail::PowElement(SignedK(x.w, x.Code(n, m)), byte & 7u,
                             ((byte >> 3) & 15) + x.kx - Fraction(x.w),
                             v.integer, v.x + y.kx - Fraction(y.w), &flags);
    }
  }
  const int chosen = detail::RoundAll(result, x.rows, x.cols, ko, out);
  if (scale != nullptr) *scale = chosen;
  return flags;
}

// Computes out = log2(x).
template <class Target>
inline unsigned Log2(const ActView& x, int ko, const Target& out,
                     int* scale = nullptr) {
  using detail::Number;
  std::vector<Number> result(x.rows * x.cols, Number{0, 0, false});
  unsigned flags = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(| : flags)
#endif
  for (size_t n = 0; n < x.rows; ++n) {
    for (size_t m = 0; m < x.cols; ++m) {
      const uint8_t byte = x.scale[n * x.sstride + m / 32];
      const int64_t k = SignedK(x.w, x.Code(n, m));
      Number& y = result[n * x.cols + m];
      if (k == 0) {
        flags |= kSaturated;
        y = detail::Largest(true);
        continue;
      }
      if (k < 0) {
        flags |= kInvalid;
        continue;
      }
      y = detail::Log2Element(uint32_t(k), byte & 7u,
                              ((byte >> 3) & 15) + x.kx - Fraction(x.w));
    }
  }
  const int chosen = detail::RoundAll(result, x.rows, x.cols, ko, out);
  if (scale != nullptr) *scale = chosen;
  return flags;
}

}  // namespace mf::reference

#endif  // MF_KERNELS_REFERENCE_FUNCTIONS_HPP_
