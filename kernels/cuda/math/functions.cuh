// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The chains of the functions of a layer on the device: the 32-bit arithmetic
// of kernels/reference/functions.hpp, roots.hpp and activations.hpp on the
// numbers of math/swiglu.cuh (a mantissa of 32 bits), step for step. The
// tables are those of function_tables.cuh.
//
// A step that cuts its operands to 32 bits in the reference cuts them here. A
// RESULT of more than 32 bits (1 + u above 1, the tanh series) keeps in the
// last bit of its mantissa whether any bit below was set (round to odd): every
// threshold of the rounding into MF16-A is a multiple of a higher power of two,
// so the codes and the scale byte are those of the exact result.
#ifndef MF_KERNELS_CUDA_MATH_FUNCTIONS_CUH_
#define MF_KERNELS_CUDA_MATH_FUNCTIONS_CUH_

#include <cstdint>

#include "kernels/cuda/common/portability.cuh"
#include "kernels/cuda/math/swiglu.cuh"

namespace mf::cuda::kernels {

// The flags of a chain, as those of the reference (kInvalid, kSaturated).
constexpr unsigned kChainInvalid = 1, kChainSaturated = 2;

// The exponent of a number that stands for a result beyond the domain: above
// that of every result, it rounds to the largest node of its block
// (kSaturatedExponent of the reference, for a 32-bit mantissa).
constexpr int kSaturatedNum = (1 << 15) + 32;

MF_DEVICE Num Zero() { return Num{0, 0, false}; }
MF_DEVICE Num One() { return Num{0x80000000u, -31, false}; }
MF_DEVICE Num Largest(bool negative) {
  return Num{0x80000000u, kSaturatedNum, negative};
}

// Returns the number v 2^exponent of a word.
MF_DEVICE Num NumOf(uint32_t v, int exponent, bool negative) {
  const int lead = __clz(static_cast<int>(v));
  return v == 0 ? Zero() : Num{v << lead, exponent - lead, negative};
}

// Returns w 2^exponent as a result: cut to 32 bits, the last bit set when a bit
// below it was (round to odd).
MF_DEVICE Num OddNormalized(Pair32 w, int exponent, bool negative) {
  const int bits = WidthOf(w);
  if (bits <= 32) return NumOf(w.low, exponent, negative);
  const uint32_t below = w.low << (64 - bits);
  return Num{ShiftRightLow(w, bits - 32) | (below != 0 ? 1u : 0u),
             exponent + bits - 32, negative};
}

// Returns (2^32 + u) 2^exponent for the signed word u >= -2^31; `odd` rounds
// the bit that does not fit to odd (a result), else it is cut (an operand).
MF_DEVICE Num OnePlus(int32_t u, int exponent, bool odd) {
  const uint32_t word = static_cast<uint32_t>(u);
  return u < 0 ? Num{word, exponent, false}
               : Num{0x80000000u | (word >> 1) | (odd ? word & 1u : 0u),
                     exponent + 1, false};
}

// Returns the high word of a u for an unsigned a and a signed u.
MF_DEVICE uint32_t MulHiMixed32(uint32_t a, int32_t u) {
  return __umulhi(a, static_cast<uint32_t>(u)) - (u < 0 ? a : 0u);
}

// Returns the fraction (32 bits) of the mantissa 1 + f of v > 0.
MF_DEVICE uint32_t FractionOf(uint32_t v) {
  return (v << __clz(static_cast<int>(v))) << 1;
}

// ---------------------------------------------------------------- 2^z

// Returns 2^z for z = (+/-) w 2^q; beyond |z| of 2^14 the largest value (and
// the flag) for a positive z, zero for a negative one.
MF_DEVICE Num PowerOfTwo(Pair32 w, int q, bool negative, const ChainTables& t,
                         unsigned& flags) {
  uint32_t whole = 0, fraction = 0;
  if ((w.high | w.low) != 0) {
    if (WidthOf(w) + q > 14) {
      if (negative) return Zero();
      flags |= kChainSaturated;
      return Largest(false);
    }
    if (q >= 0) {
      whole = w.low << q;
    } else {
      const int s = -q;
      whole = ShiftRightLow(w, s);
      fraction = s >= 32 ? ShiftRightLow(w, s - 32) : w.low << (32 - s);
    }
  }
  int k = static_cast<int>(whole);
  uint32_t f = fraction;
  if (negative) {
    k = -k - (fraction != 0 ? 1 : 0);
    f = 0u - fraction;
  }
  return Num{0x80000000u | (Exp2Fraction(f, t) >> 1), k - 31, false};
}

// Returns e^x for x = (+/-) v 2^exponent.
MF_DEVICE Num Exp(uint32_t v, int exponent, bool negative, const ChainTables& t,
                  unsigned& flags) {
  if (v == 0) return One();
  if (negative) return ExpOfNegative(v, exponent, t);
  if (exponent > 0) {
    if (Width(v) + exponent > 14) {
      flags |= kChainSaturated;
      return Largest(false);
    }
    v <<= exponent;
    exponent = 0;
  }
  Pair32 y = MulWide32(v, tables::kLog2e[0]);
  const uint32_t low = __umulhi(v, tables::kLog2e[1]);
  y.low += low;
  y.high += y.low < low ? 1u : 0u;
  return PowerOfTwo(y, exponent - 31, false, t, flags);
}

// ---------------------------------------------------------------- activations

// Returns sigmoid(x) for x = (+/-) v 2^exponent, v > 0.
MF_DEVICE Num Sigmoid(uint32_t v, int exponent, bool negative,
                      const ChainTables& t) {
  const Num u = ExpOfNegative(v, exponent, t);
  const Num r = ReciprocalOf(FractionOfNumber(u), t);
  return negative ? Multiplied(u, r) : r;
}

// Returns tanh(x) for x = (+/-) v 2^exponent, v > 0: x (1 + d(x^2)) with the
// series below 1/4, (1 - u) / (1 + u) with u = e^-2|x| above.
MF_DEVICE Num Tanh(uint32_t v, int exponent, bool negative,
                   const ChainTables& t) {
  if (Width(v) + exponent <= -2) {
    const Pair32 square = MulWide32(v, v);
    const int shift = 2 * exponent + 32;
    const int32_t x2 = static_cast<int32_t>(
        shift >= 0 ? square.low << shift : ShiftRightLow(square, -shift));
    const int32_t x4 = __mulhi(x2, x2), x8 = __mulhi(x4, x4);
    const int32_t odd = tables::kTanhSeries[0] +
                        __mulhi(tables::kTanhSeries[2], x4) +
                        __mulhi(tables::kTanhSeries[4], x8);
    const int32_t even = tables::kTanhSeries[1] +
                         __mulhi(tables::kTanhSeries[3], x4) +
                         __mulhi(tables::kTanhSeries[5], x8);
    const int32_t d = __mulhi(x2, odd) + __mulhi(x4, even);
    // v 2^32 - v |d|.
    const Pair32 p = MulWide32(v, static_cast<uint32_t>(-d));
    return OddNormalized(
        Pair32{v - p.high - (p.low != 0 ? 1u : 0u), 0u - p.low}, exponent - 32,
        negative);
  }
  const Num u = ExpOfNegative(v, exponent + 1, t);
  const uint32_t fraction = FractionOfNumber(u);
  const Num one_minus_u =
      fraction == 0 ? One() : NumOf(0u - fraction, -32, false);
  Num r = Multiplied(one_minus_u, ReciprocalOf(fraction, t));
  r.negative = negative;
  return r;
}

// Returns GELU(x) = x sigmoid(2 sqrt(2 / pi) x (1 + 0.044715 x^2)) for
// x = (+/-) v 2^exponent, v > 0.
MF_DEVICE Num Gelu(uint32_t v, int exponent, bool negative,
                   const ChainTables& t) {
  const Num x = NumOf(v, exponent, negative);
  if (Width(v) + exponent > 14) return negative ? Zero() : x;
  const Num cube = Multiplied(Normalized(MulWide32(v, v), 2 * exponent, false),
                              NumOf(tables::kGeluCubic, -32, false));
  // 1 + cube with 32 fractional bits: cube is its mantissa shifted by -e.
  const int shift = -cube.e;
  Pair32 fixed{1, 0};
  if (shift < 32) {
    fixed.high += cube.m >> shift;
    fixed.low = shift == 0 ? 0u : cube.m << (32 - shift);
  } else if (shift < 64) {
    fixed.low = cube.m >> (shift - 32);
  }
  const Num a = Multiplied(Multiplied(x, NumOf(tables::kGeluScale, -30, false)),
                           Normalized(fixed, -32, false));
  const Num sigma = Sigmoid(a.m, a.e, negative, t);
  return sigma.m == 0 ? Zero() : Multiplied(x, sigma);
}

// ---------------------------------------------------------------- quotient

// Returns a 2^a_exponent / (b 2^b_exponent) for the integers a, b > 0.
MF_DEVICE Num Quotient(uint32_t a, int a_exponent, uint32_t b, int b_exponent,
                       bool negative, const ChainTables& t) {
  const int32_t u = ReciprocalOffset(FractionOf(b), t);
  // a 2^32 + a u is exact in two words.
  const Pair32 product{a + MulHiMixed32(a, u), a * static_cast<uint32_t>(u)};
  return Normalized(product, a_exponent - b_exponent - (Width(b) - 1) - 32,
                    negative);
}

// ---------------------------------------------------------------- the stages
//
// (1 + f) c1 c2 c3 = 1 + r3 with |r3| < 2^-18 (Reduce of the reference), the
// base of log2 and of the roots. Their tables are read from shared memory.

struct ReductionTables {
  uint32_t scale1[64];
  int32_t residual1[64];
};

struct Reduction {
  uint32_t j1, j2, j3;
  int32_t r3;
};

MF_DEVICE Reduction Reduce(uint32_t f, const ReductionTables& t) {
  const uint32_t j1 = f >> 26;
  const int32_t r1 = t.residual1[j1] + static_cast<int32_t>(__umulhi(
                                           f & 0x3FFFFFFu, t.scale1[j1]));
  const uint32_t j2 = static_cast<uint32_t>(r1 + (1 << 26)) >> 20;
  const int32_t d2 = 64 - static_cast<int32_t>(j2);
  const int32_t r2 = r1 + d2 * (1 << 20) + (((r1 >> 5) * d2) >> 7);
  const uint32_t j3 = static_cast<uint32_t>(r2 + (1 << 20)) >> 14;
  const int32_t d3 = 64 - static_cast<int32_t>(j3);
  return Reduction{j1, j2, j3, r2 + d3 * (1 << 14) + ((r2 * d3) >> 18)};
}

MF_DEVICE void LoadReductionTables(ReductionTables& t) {
  for (unsigned i = threadIdx.x; i < 64; i += blockDim.x) {
    t.scale1[i] = tables::kLog2Scale1[i];
    t.residual1[i] = tables::kLog2Residual1[i];
  }
}

// ---------------------------------------------------------------- log2

struct LogTables {
  ReductionTables reduction;
  uint32_t log1[64];
  int32_t log2[128], log3[128];
  int4 log1p[192];  // a0 and the three coefficients of an interval.
};

MF_DEVICE void LoadLogTables(LogTables& t) {
  LoadReductionTables(t.reduction);
  for (unsigned i = threadIdx.x; i < 64; i += blockDim.x)
    t.log1[i] = tables::kLog2Table1[i];
  for (unsigned i = threadIdx.x; i < 128; i += blockDim.x) {
    t.log2[i] = tables::kLog2Table2[i];
    t.log3[i] = tables::kLog2Table3[i];
  }
  for (unsigned i = threadIdx.x; i < 192; i += blockDim.x) {
    t.log1p[i] = make_int4(
        static_cast<int>(tables::kLog1pA0[i]), tables::kLog1pCoefficients[i][0],
        tables::kLog1pCoefficients[i][1], tables::kLog1pCoefficients[i][2]);
  }
}

// Returns (whole + fraction 2^-31), negated when `negative`.
MF_DEVICE Num PackLog(bool negative, uint32_t whole, uint32_t fraction) {
  if (whole > 0) {
    const int bits = Width(whole);
    return Num{
        __funnelshift_l(fraction << 1, whole, static_cast<uint32_t>(32 - bits)),
        bits - 32, negative};
  }
  return NumOf(fraction, -31, negative);
}

// Returns log2(x) for x = v 2^exponent in [1/2, 2): u g(u) with u = x - 1.
MF_DEVICE Num Log1p(uint32_t v, int exponent, const LogTables& t) {
  const int32_t d = static_cast<int32_t>(v) - (int32_t{1} << -exponent);
  if (d == 0) return Zero();
  const int32_t u = d * (int32_t{1} << (31 + exponent));
  const uint32_t j = (static_cast<uint32_t>(u) + (1u << 30)) >> 24;
  const int32_t offset =
      static_cast<int32_t>(static_cast<uint32_t>(u) -
                           ((j << 24) + (1u << 23) - (1u << 30))) *
      256;
  const int4 c = t.log1p[j];
  int32_t p = c.w;
  p = c.z + __mulhi(offset, p);
  p = c.y + __mulhi(offset, p);
  const uint32_t g =
      static_cast<uint32_t>(c.x) + static_cast<uint32_t>(__mulhi(offset, p));
  const uint32_t magnitude = static_cast<uint32_t>(u < 0 ? -u : u);
  const int lead = __clz(static_cast<int>(magnitude));
  const uint32_t normalized = magnitude << lead;
  const uint32_t high = __umulhi(normalized, g), low = normalized * g;
  const int lead_product = __clz(static_cast<int>(high));
  return Num{__funnelshift_l(low, high, static_cast<uint32_t>(lead_product)),
             -29 - lead - lead_product, u < 0};
}

// Returns log2 of K (8 + i) 2^exponent, K > 0.
MF_DEVICE Num Log2(uint32_t k, uint32_t i, int exponent, const LogTables& t) {
  const uint32_t v = k * (8 + i);
  const int length = Width(v) + exponent;
  if (length == 0 || length == 1) return Log1p(v, exponent, t);
  const int bits = Width(k);
  const Reduction r = Reduce(FractionOf(k), t.reduction);
  const int32_t linear = (r.r3 * tables::kInvLn2) >> 16;
  const uint32_t sum = t.log1[r.j1] + static_cast<uint32_t>(t.log2[r.j2]) +
                       static_cast<uint32_t>(t.log3[r.j3]) +
                       static_cast<uint32_t>(linear >> 1) + tables::kLog2Mu[i];
  const int whole = exponent + bits + 2 + static_cast<int>(sum >> 31);
  const uint32_t fraction = sum & 0x7FFFFFFFu;
  if (whole >= 0) return PackLog(false, static_cast<uint32_t>(whole), fraction);
  if (fraction == 0) return PackLog(true, static_cast<uint32_t>(-whole), 0);
  return PackLog(true, static_cast<uint32_t>(-whole) - 1,
                 (1u << 31) - fraction);
}

struct PowTables {
  LogTables log;
  ChainTables exp;
};

// Returns x^y = 2^(y log2 x) for x = (+/-) K (8 + i) 2^xe and
// y = (+/-) w 2^ye.
MF_DEVICE Num Pow(uint32_t k, bool x_negative, uint32_t i, int xe, uint32_t w,
                  bool y_negative, int ye, const PowTables& t,
                  unsigned& flags) {
  if (x_negative) {
    flags |= kChainInvalid;
    return Zero();
  }
  if (k == 0) {
    if (w == 0) return One();
    if (!y_negative) return Zero();
    flags |= kChainSaturated;
    return Largest(false);
  }
  const Num log = Log2(k, i, xe, t.log);
  if (log.m == 0 || w == 0) return One();
  return PowerOfTwo(MulWide32(w, log.m), ye + log.e, log.negative != y_negative,
                    t.exp, flags);
}

// ---------------------------------------------------------------- roots

struct RootTables {
  ReductionTables reduction;
  int2 rsqrt1[64];
  int32_t sqrt2[128], sqrt3[128];
};

MF_DEVICE void LoadRootTables(RootTables& t) {
  LoadReductionTables(t.reduction);
  for (unsigned i = threadIdx.x; i < 64; i += blockDim.x) {
    t.rsqrt1[i] =
        make_int2(tables::kRsqrtStage1[i][0], tables::kRsqrtStage1[i][1]);
  }
  for (unsigned i = threadIdx.x; i < 128; i += blockDim.x) {
    t.sqrt2[i] = tables::kSqrtStage2[i];
    t.sqrt3[i] = tables::kSqrtStage3[i];
  }
}

// Returns (1 + u) (1 + e) - 1 with 32 fractional bits, at least -1/2.
MF_DEVICE int32_t Compounded(int32_t u, int32_t e) {
  const int64_t sum =
      static_cast<int64_t>(u) + e + __mulhi(u, e) +
      static_cast<int32_t>(
          (static_cast<uint32_t>(u) * static_cast<uint32_t>(e)) >> 31);
  return sum < INT32_MIN ? INT32_MIN : static_cast<int32_t>(sum);
}

// Returns 1 / sqrt(m) - 1 for the mantissa m of v 2^exponent (v > 0), 1 + f or
// 2 (1 + f); `half` receives the exponent of the root, `odd` which m it was.
MF_DEVICE int32_t RsqrtOffset(uint32_t v, int exponent, uint32_t f, int& half,
                              int& odd, const RootTables& t) {
  const int top = exponent + Width(v) - 1;
  odd = top & 1;
  half = (top - odd) / 2;
  const Reduction r = Reduce(f, t.reduction);
  const int2 stage1 = t.rsqrt1[r.j1];
  int32_t u = odd != 0 ? stage1.y : stage1.x;
  u = Compounded(u, t.sqrt2[r.j2]);
  u = Compounded(u, t.sqrt3[r.j3]);
  return Compounded(u, (1 - r.r3) >> 1);
}

// Returns 1 / sqrt(v 2^exponent), v > 0; `odd_round` as OnePlus.
MF_DEVICE Num Rsqrt(uint32_t v, int exponent, bool odd_round,
                    const RootTables& t) {
  int half, odd;
  const int32_t u = RsqrtOffset(v, exponent, FractionOf(v), half, odd, t);
  return OnePlus(u, -32 - half, odd_round);
}

// Returns sqrt(v 2^exponent), v > 0.
MF_DEVICE Num Sqrt(uint32_t v, int exponent, const RootTables& t) {
  const uint32_t f = FractionOf(v);
  int half, odd;
  const int32_t u = RsqrtOffset(v, exponent, f, half, odd, t);
  // (1 + f) (1 + u) - 1 = f + u + f u, the product rounded to the nearest.
  const uint32_t product =
      MulHiMixed32(f, u) + ((f * static_cast<uint32_t>(u)) >> 31);
  const int32_t g =
      static_cast<int32_t>(f + static_cast<uint32_t>(u) + product);
  return OnePlus(g, half - 32 + odd, true);
}

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_MATH_FUNCTIONS_CUH_
