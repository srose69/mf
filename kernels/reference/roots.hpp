// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// Division, square root and reciprocal square root of MF-A tensors in 32-bit
// words: one fixed chain per element with the one rounding into MF16-A (or into
// a pair, MF16x2-A) at its end, and no loop, no division and no 128-bit
// integer. The chains are those of the reciprocal of the sigmoid
// (functions.hpp): an element is x = V 2^e with the integer V = K mu (below
// 2^20), so its mantissa 1 + f is read from the bits of V, and the stages of
// the reduction take it to 1 + r3 with |r3| < 2^-18 by multiplies with small
// integers.
//
//   a / b       1 / b = 2^-(length(V_b) - 1) / (1 + f) with the reciprocal of
//               ReciprocalOffset, and a / b is the exact product V_a (1 + u)
//               of two words, cut to 32 bits: 4 multiplies for u, 1 for the
//               quotient.
//   1 / sqrt    (1 + f) c1 c2 c3 = 1 + r3, so 1 / sqrt(1 + f) is the product
//               sqrt(c1) sqrt(c2) sqrt(c3) / sqrt(1 + r3), with sqrt(c1) from
//               a table of 64 rows (a second row for an odd exponent, where the
//               mantissa is 2 (1 + f)), sqrt(c2) and sqrt(c3) from the tables
//               of the stages and 1 / sqrt(1 + r3) = 1 - r3 / 2 (the next term
//               is below 2^-37): 3 multiplies. Every factor is kept as its
//               offset from 1 with 32 fractional bits (Compounded), so that a
//               factor a little above 1 does not leave the word.
//   sqrt        sqrt(x) = x / sqrt(x): one more multiply, with the mantissa.
//
// The relative error of a result, over every integer of an element and both
// parities of the exponent, is below 2^-29.5; it differs from the correctly
// rounded one by a code in the rare cases that a node lies within it. The
// quotient of the exact integers a and b (a result that is an integer or a
// half) is within the same error and is rounded to the node unless it lies on a
// tie.
//
// The domains. A quotient by zero is the largest value of the output scale with
// the sign of the numerator (kSaturated), 0 / 0 is zero (kInvalid). The root of
// a negative value is zero (kInvalid); the reciprocal root of zero is the
// largest value (kSaturated), of a negative value zero (kInvalid).
#ifndef MF_KERNELS_REFERENCE_ROOTS_HPP_
#define MF_KERNELS_REFERENCE_ROOTS_HPP_

#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "kernels/reference/functions.hpp"

namespace mf::reference {

namespace detail {

// Returns a 2^a_exponent / (b 2^b_exponent) for the integers a, b > 0, as a
// number of a sign.
inline Number QuotientOf(uint32_t a, int a_exponent, uint32_t b, int b_exponent,
                         bool negative) {
  const int length = BitWidth(b);
  const int32_t u = ReciprocalOffset(FractionOf(b));  // 1 / (1 + f) - 1.
  // The product a (1 + u) 2^32 is exact in two words: its high word is a and
  // the high word of a u, the low word that of a u.
  const Wide product = {a + uint32_t(MulHiMixed(a, u)), a * uint32_t(u)};
  return Normalized(product, a_exponent - b_exponent - (length - 1) - 32,
                    negative);
}

// Returns u, the offset 1 / sqrt(m) - 1 with 32 fractional bits, for the
// mantissa m of v 2^exponent (v > 0): m = 1 + f of the top bit, or 2 (1 + f)
// when the exponent of the top bit is odd. `half` receives the exponent of 2 of
// the root: v 2^exponent = m 2^(2 half).
inline int32_t RsqrtOffset(uint32_t v, int exponent, uint32_t f, int* half) {
  const int top = exponent + BitWidth(v) - 1;
  const unsigned odd = unsigned(top & 1);
  const Reduction r = Reduce(f);
  int32_t u = kRsqrtStage1[r.j1][odd];
  u = Compounded(u, kSqrtStage2[r.j2]);
  u = Compounded(u, kSqrtStage3[r.j3]);
  *half = (top - int(odd)) / 2;
  // 1 / sqrt(1 + r3) - 1 = -r3 / 2, rounded to the nearest.
  return Compounded(u, (1 - r.r3) >> 1);
}

// Returns 1 / sqrt(v 2^exponent) for the integer v > 0 (32 bits).
inline Number RsqrtOf(uint32_t v, int exponent) {
  int half = 0;
  const int32_t u = RsqrtOffset(v, exponent, FractionOf(v), &half);
  return NumberOf(uint64_t((int64_t{1} << 32) + u), -32 - half, false);
}

// Returns sqrt(v 2^exponent) for the integer v > 0 (32 bits): the mantissa m
// times its reciprocal root, with m = 1 + f doubled for an odd exponent.
inline Number SqrtOf(uint32_t v, int exponent) {
  const uint32_t f = FractionOf(v);
  int half = 0;
  const int32_t u = RsqrtOffset(v, exponent, f, &half);
  // (1 + f) (1 + u) - 1 lies in [-0.3, 0.42]: the sum modulo 2^32 is exact.
  const int32_t g =
      int32_t(f + uint32_t(u) + uint32_t(MulHiMixedNearest(f, u)));
  const int odd = (exponent + BitWidth(v) - 1) & 1;
  return NumberOf(uint64_t((int64_t{1} << 32) + g), half - 32 + odd, false);
}

}  // namespace detail

// The operations below write out = f(x) elementwise into `out`: an MF16-A
// tensor (Out) or a pair of them (PairOut), with the output scale 2^ko
// (kAutoOutputScale: the smallest that clips nothing); they return the flags
// and `scale` (may be null) receives the output scale.

// Computes out = a / b (the same shape).
template <class Target>
inline unsigned Divide(const ActView& a, const ActView& b, int ko,
                       const Target& out, int* scale = nullptr) {
  using detail::Number;
  CheckSameShape(a, b);
  std::vector<Number> result(a.rows * a.cols, Number{0, 0, false});
  unsigned flags = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(| : flags)
#endif
  for (size_t n = 0; n < a.rows; ++n) {
    for (size_t m = 0; m < a.cols; ++m) {
      const ElementValue x = ElementOf(a, n, m), y = ElementOf(b, n, m);
      // Written through on the domain errors and the results.
      // cppcheck-suppress unreadVariable
      Number& r = result[n * a.cols + m];
      if (y.integer == 0) {
        if (x.integer == 0) {
          flags |= kInvalid;
        } else {
          flags |= kSaturated;
          r = detail::Largest(x.integer < 0);
        }
      } else if (x.integer != 0) {
        r = detail::QuotientOf(
            detail::Magnitude(x.integer), x.x + a.kx - Fraction(a.w),
            detail::Magnitude(y.integer), y.x + b.kx - Fraction(b.w),
            (x.integer < 0) != (y.integer < 0));
      }
    }
  }
  const int chosen = detail::RoundAll(result, a.rows, a.cols, ko, out);
  if (scale != nullptr) *scale = chosen;
  return flags;
}

// Computes out = sqrt(x).
template <class Target>
inline unsigned Sqrt(const ActView& x, int ko, const Target& out,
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
      if (v.integer < 0) {
        flags |= kInvalid;
      } else if (v.integer > 0) {
        result[n * x.cols + m] = detail::SqrtOf(detail::Magnitude(v.integer),
                                                v.x + x.kx - Fraction(x.w));
      }
    }
  }
  const int chosen = detail::RoundAll(result, x.rows, x.cols, ko, out);
  if (scale != nullptr) *scale = chosen;
  return flags;
}

// Computes out = 1 / sqrt(x).
template <class Target>
inline unsigned Rsqrt(const ActView& x, int ko, const Target& out,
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
      // Written through on the domain errors and the results.
      // cppcheck-suppress unreadVariable
      Number& r = result[n * x.cols + m];
      if (v.integer < 0) {
        flags |= kInvalid;
      } else if (v.integer == 0) {
        flags |= kSaturated;
        r = detail::Largest(false);
      } else {
        r = detail::RsqrtOf(detail::Magnitude(v.integer),
                            v.x + x.kx - Fraction(x.w));
      }
    }
  }
  const int chosen = detail::RoundAll(result, x.rows, x.cols, ko, out);
  if (scale != nullptr) *scale = chosen;
  return flags;
}

}  // namespace mf::reference

#endif  // MF_KERNELS_REFERENCE_ROOTS_HPP_
