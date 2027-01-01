// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The chain of sigmoid, SiLU and SwiGLU on the device: the 32-bit arithmetic of
// kernels/reference/functions.hpp and sigmoid.hpp (additions, small multiplies,
// the high word of a 32 x 32 product, table reads), step for step, so that the
// result of an element is the number of the reference bit for bit. The tables
// are those of function_tables.cuh.
//
// A number is m 2^e with a 32-bit mantissa m whose top bit is set (m = 0 is
// zero): the reference keeps it left-aligned in 64 bits and every step reads
// the high word only.
//
// With u = e^-|x| (a power of two times 1 + y from two tables) the sigmoid is
// 1 / (1 + u) for x >= 0 and u / (1 + u) below; the reciprocal is a quadratic
// per interval of the fraction of 1 + u, read from a table.
#ifndef MF_KERNELS_CUDA_MATH_SWIGLU_CUH_
#define MF_KERNELS_CUDA_MATH_SWIGLU_CUH_

#include <cstdint>

#include "kernels/cuda/common/portability.cuh"
#include "kernels/cuda/math/function_tables.cuh"

namespace mf::cuda::kernels {

// A number (+/-) m 2^e, m of 32 bits with the top bit set, or zero.
struct Num {
  uint32_t m;
  int e;
  bool negative;
};

// An unsigned integer of two words.
struct Pair32 {
  uint32_t high, low;
};

MF_DEVICE Pair32 MulWide32(uint32_t a, uint32_t b) {
  return Pair32{__umulhi(a, b), a * b};
}

// Returns the number of bits of `v`, 0 for zero.
MF_DEVICE int Width(uint32_t v) { return 32 - __clz(static_cast<int>(v)); }

MF_DEVICE int WidthOf(Pair32 w) {
  return w.high != 0 ? 32 + Width(w.high) : Width(w.low);
}

// Returns the low 32 bits of w >> s.
MF_DEVICE uint32_t ShiftRightLow(Pair32 w, int s) {
  if (s >= 64) return 0;
  if (s >= 32) return w.high >> (s - 32);
  if (s == 0) return w.low;
  return (w.low >> s) | (w.high << (32 - s));
}

// Returns the number w 2^exponent of a two-word integer, to 32 bits.
MF_DEVICE Num Normalized(Pair32 w, int exponent, bool negative) {
  const int bits = WidthOf(w);
  const uint32_t mantissa =
      bits <= 32 ? w.low << (32 - bits) : ShiftRightLow(w, bits - 32);
  return Num{mantissa, exponent + bits - 32, negative};
}

// Returns the product of two numbers cut to 32 bits.
MF_DEVICE Num Multiplied(const Num& a, const Num& b) {
  // The product is below 2^64 and at least 2^62: its top 32 bits, or the 32
  // bits below the first one when it is below 2^63.
  const uint32_t high = __umulhi(a.m, b.m), low = a.m * b.m;
  const uint32_t whole = high >> 31;
  return Num{__funnelshift_l(low, high, 1u ^ whole),
             a.e + b.e + 31 + static_cast<int>(whole),
             a.negative != b.negative};
}

// The tables that the chains read at an index that depends on the data, in
// shared memory (a copy of function_tables.cuh per block): 2^(j / 256) - 1 and
// 2^(j / 65536) - 1, and the rows of the polynomial of the reciprocal.
struct ChainTables {
  uint32_t exp2_coarse[256];
  uint32_t exp2_fine[256];
  int4 reciprocal[512];
};

// Copies the tables into `t`: every thread of the block takes some words; the
// caller synchronizes the block before it reads them.
MF_DEVICE void LoadChainTables(ChainTables& t) {
  for (unsigned i = threadIdx.x; i < 256; i += blockDim.x) {
    t.exp2_coarse[i] = tables::kExp2Coarse[i];
    t.exp2_fine[i] = tables::kExp2Fine[i];
  }
  for (unsigned i = threadIdx.x; i < 512; i += blockDim.x) {
    t.reciprocal[i] = make_int4(tables::kReciprocalPolynomial[i][0],
                                tables::kReciprocalPolynomial[i][1],
                                tables::kReciprocalPolynomial[i][2], 0);
  }
}

// Returns the product of the low 16 bits of `a` and `b`: one multiply of 16
// bits, where the compiler would multiply the words.
MF_DEVICE uint32_t Product16(uint32_t a, uint32_t b) {
  uint32_t result;
  asm("{ .reg .u16 x, y; cvt.u16.u32 x, %1; cvt.u16.u32 y, %2;"
      " mul.wide.u16 %0, x, y; }"
      : "=r"(result)
      : "r"(a), "r"(b));
  return result;
}

// Returns the product of the high 16 bits of `a` and the low 16 bits of `b`.
MF_DEVICE uint32_t Product16High(uint32_t a, uint32_t b) {
  uint32_t result;
  asm("{ .reg .u16 x, y, z; mov.b32 {z, x}, %1; cvt.u16.u32 y, %2;"
      " mul.wide.u16 %0, x, y; }"
      : "=r"(result)
      : "r"(a), "r"(b));
  return result;
}

// Returns the high word of the product of the low 16 bits of `a` and the word
// `c`: two multiplies of 16 bits.
MF_DEVICE uint32_t HighOf16By32(uint32_t a, uint32_t c) {
  return (Product16(a, c >> 16) + (Product16(a, c) >> 16)) >> 16;
}

// Returns 2^f - 1 with 32 fractional bits for the fraction f of 32 bits.
MF_DEVICE uint32_t Exp2Fraction(uint32_t f, const ChainTables& t) {
  const uint32_t a = t.exp2_coarse[f >> 24];
  const uint32_t b = t.exp2_fine[(f >> 16) & 255];
  const uint32_t g = HighOf16By32(f, tables::kLn2);
  const uint32_t partial = a + b + __umulhi(a, b);
  const uint32_t sum = partial + g;
  const uint32_t y = sum + __umulhi(partial, g);
  return (sum < partial || y < sum) ? UINT32_MAX : y;
}

// Returns e^-(v 2^exponent) for v > 0 as a number: 2^-(x log2 e) with log2 e in
// two words, so that the fraction keeps 2^-30 whatever the size of x. Zero
// beyond the domain (x of 2^14 or more).
MF_DEVICE Num ExpOfNegative(uint32_t v, int exponent, const ChainTables& t) {
  // A positive exponent moves into v (and is beyond the domain when v
  // 2^exponent reaches 2^14).
  const bool positive = exponent > 0;
  const bool beyond_high = positive && Width(v) + exponent > 14;
  v = positive ? v << min(exponent, 31) : v;
  exponent = positive ? 0 : exponent;
  // The product v log2(e) 2^31 of the two words of log2(e) (below 2^53).
  const unsigned long long y =
      static_cast<unsigned long long>(v) * tables::kLog2e[0] +
      __umulhi(v, tables::kLog2e[1]);
  // z = -y 2^q with q = exponent - 31 below -31: the integer part and the
  // fraction of the floor of z are the two words of y 2^(q + 32), a shift right
  // by s - 32 (the shift saturates: y is below 2^53).
  const int s = 31 - exponent;
  const bool beyond =
      beyond_high || 64 - __clzll(static_cast<long long>(y)) - s > 14;
  const unsigned long long z = s >= 32 ? y >> min(s - 32, 63) : y << 1;
  const uint32_t whole = static_cast<uint32_t>(z >> 32);
  const uint32_t fraction = static_cast<uint32_t>(z);
  const int k = -static_cast<int>(whole) - (fraction != 0 ? 1 : 0);
  const uint32_t f = 0u - fraction;
  return beyond ? Num{0, 0, false}
                : Num{0x80000000u | (Exp2Fraction(f, t) >> 1), k - 31, false};
}

// Returns 1 / (1 + f) - 1 with 32 fractional bits, in [-1/2, 0], for the
// fraction f (32 bits): a quadratic in the offset t from the centre of the
// interval of the top nine bits of f (Horner, two multiplies), the row of the
// interval read in one 16-byte load.
MF_DEVICE int32_t ReciprocalOffset(uint32_t f, const ChainTables& t) {
  const int32_t offset = static_cast<int32_t>((f << 9) ^ 0x80000000u);
  const int4 a = t.reciprocal[f >> 23];
  return a.x + __mulhi(offset, a.y + __mulhi(offset, a.z));
}

// Returns 1 / (1 + f) as a number.
MF_DEVICE Num ReciprocalOf(uint32_t f, const ChainTables& t) {
  // 1 + u = 2^32 + offset: at least 2^32 for a non-negative offset, and below
  // it as the word of the offset itself, whose top bit is set (the offset is
  // not below -1/2).
  const int32_t offset = ReciprocalOffset(f, t);
  const uint32_t word = static_cast<uint32_t>(offset);
  return offset >= 0 ? Num{0x80000000u | (word >> 1), -31, false}
                     : Num{word, -32, false};
}

// Returns the fraction of 1 + u (32 bits, cut) for a number u below 1.
MF_DEVICE uint32_t FractionOfNumber(const Num& u) {
  const int shift = -u.e - 32;
  if (u.m == 0 || shift >= 32) return 0;
  return shift < 0 ? 0xFFFFFFFFu : u.m >> shift;
}

// Returns e^-|x| as a number u for x = a 2^exponent, a != 0, and the fraction
// of 1 + u (FractionOfNumber of u), for an exponent from -32 to -1, where the
// product a log2(e) is cut at a shift of 0 to 31 bits of its high word: the
// integer part and the fraction of the exponent are two shifts of it, the
// domain is the size of the integer part, and the fraction of 1 + u is the
// mantissa of u shifted by the integer part less one (all ones when u is 1).
MF_DEVICE Num ExpOfNegativeNear(uint32_t a, int exponent, const ChainTables& t,
                                uint32_t* fraction_of_u) {
  // The product a log2(e) 2^31 of the two words of log2(e) (below 2^53).
  const uint32_t low_a = a * tables::kLog2e[0];
  const uint32_t high_a = __umulhi(a, tables::kLog2e[0]);
  const uint32_t carry_in = __umulhi(a, tables::kLog2e[1]);
  const uint32_t y_low = low_a + carry_in;
  const uint32_t y_high = high_a + (y_low < low_a ? 1u : 0u);
  // z = y >> count, count = -1 - exponent: the integer part and the fraction.
  const uint32_t count = static_cast<uint32_t>(-1 - exponent);
  const uint32_t whole = y_high >> count;
  const uint32_t fraction = __funnelshift_r(y_low, y_high, count);
  const bool beyond = (whole >> 14) != 0;
  // f = -fraction and k = -whole - (fraction != 0): one subtraction and the
  // borrow of it into the next.
  uint32_t f, negated_whole;
  asm("sub.cc.u32 %0, 0, %2; subc.u32 %1, 0, %3;"
      : "=r"(f), "=r"(negated_whole)
      : "r"(fraction), "r"(whole));
  const int k = static_cast<int>(negated_whole);
  const uint32_t exp2 = 0x80000000u | (Exp2Fraction(f, t) >> 1);
  const uint32_t mantissa = beyond ? 0u : exp2;
  // The fraction of 1 + u: the mantissa shifted by -k - 1 (a shift from 32 on
  // gives zero), all ones for u = 1 (k = 0, a negative shift, which the
  // funnel shift clamps to zero and the sign mask turns to ones).
  const int shift = -k - 1;
  *fraction_of_u =
      __funnelshift_rc(mantissa, 0u, static_cast<uint32_t>(shift)) |
      static_cast<uint32_t>(shift >> 31);
  return Num{mantissa, k - 31, false};
}

// Returns whether the exponent of the gate is one that ExpOfNegativeNear takes
// (the exponent is the same for the 32 elements of a block).
MF_DEVICE bool IsNearExponent(int exponent) {
  return exponent >= -32 && exponent <= -1;
}

// Returns |x sigmoid(x) up| of two elements as a number: x = (+/-) a 2^x_e with
// the sign `negative` and |up| = b 2^u_e (integers below 2^20); SiLU is the
// case b = 1. The sign of the result is that of x up, which the caller applies.
// This is the chain for an exponent that IsNearExponent, with no branch on the
// data.
MF_DEVICE Num SwiGluNear(uint32_t a, uint32_t b, bool negative, int x_e,
                         int u_e, const ChainTables& t) {
  uint32_t fraction;
  const Num u = ExpOfNegativeNear(a, x_e, t, &fraction);
  const Num r = ReciprocalOf(fraction, t);
  const Num product = Multiplied(u, r);
  const Num sigma{negative ? product.m : r.m, negative ? product.e : r.e,
                  false};
  // The exact product a b (below 2^40), normalized to 32 bits. A zero element
  // (a or b zero, or sigma beyond the domain) has the mantissa 0 all the way:
  // the exponent of such a number is not read.
  const uint32_t high = __umulhi(a, b), low = a * b;
  const bool wide = high != 0;
  const uint32_t top = wide ? high : low;
  const int lead = __clz(static_cast<int>(top));
  const Num scale{
      __funnelshift_l(wide ? low : 0u, top, static_cast<uint32_t>(lead)),
      x_e + u_e + 32 - lead - (wide ? 0 : 32), false};
  return Multiplied(scale, sigma);
}

// Returns the same for any exponent, by the general chain (out of line: the
// exponents of a block above 2^-1 or below 2^-32 are rare).
// static: nvcc keeps a noinline device function out of an anonymous namespace.
// NOLINTBEGIN(misc-use-anonymous-namespace)
[[maybe_unused]] static __device__ __noinline__ Num
SwiGluFar(uint32_t a, uint32_t b, bool negative, int x_e, int u_e,
          const ChainTables& t) {
  // NOLINTEND(misc-use-anonymous-namespace)
  if (a == 0 || b == 0) return Num{0, 0, false};
  const Num u = ExpOfNegative(a, x_e, t);
  const Num r = ReciprocalOf(FractionOfNumber(u), t);
  const Num sigma = negative ? Multiplied(u, r) : r;
  if (sigma.m == 0) return Num{0, 0, false};
  const unsigned long long product = static_cast<unsigned long long>(a) * b;
  const int lead = __clzll(static_cast<long long>(product));
  const Num scale{static_cast<uint32_t>((product << lead) >> 32),
                  x_e + u_e + 32 - lead, false};
  return Multiplied(scale, sigma);
}

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_MATH_SWIGLU_CUH_
