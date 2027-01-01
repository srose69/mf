// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// Tanh, GELU, softmax and RMSNorm of MF-A tensors in 32-bit words, with the one
// rounding into MF16-A (or into a pair, MF16x2-A) at the end of the chain of an
// element. They are compositions of the chains of functions.hpp (the
// exponential), sigmoid.hpp (the reciprocal of 1 + u) and roots.hpp (the
// reciprocal square root): additions, small multiplies, the high word of a
// 32 x 32 product, table reads; no division, no loop but the row sums.
//
//   tanh      |x| >= 1/4: (1 - u) / (1 + u) with u = e^-2|x|: one exponential,
//             one reciprocal, one product. |x| < 1/4: x (1 + a1 t + ... a6
//             t^6), t = x^2 (the exponential form would lose the bits of a
//             small result to the subtraction 1 - u), in two chains of the odd
//             and of the even powers that meet in one addition: t^2 and t^4
//             start together, then the coefficients, then t and t^2.
//   GELU      x sigmoid(a), a = 2 sqrt(2 / pi) x (1 + 0.044715 x^2): the tanh
//             form, since (1 + tanh(b)) / 2 = sigmoid(2 b). The argument is
//             three products of 32 bits; x beyond 2^14 is x (above zero) or 0.
//   softmax   e^(x - max) / sum: the exponentials of the row (the differences
//             of the lattice integers are exact), their sum in a fixed-point
//             integer of 40 fractional bits (the sum of a row is a reduction:
//             64 bits), one reciprocal of the sum for the row, one product per
//             element.
//   RMSNorm   x gain / sqrt(mean of x^2 + eps): the squares of the lattice
//             integers add exactly in 128 bits (a reduction), the mean takes
//             the reciprocal of the count, the factor is the reciprocal root of
//             the sum with eps, and one product per element follows.
//
// The error of a result is that of its exponentials, 2^-29 of the value, and
// that of a root, 2^-29.5, or of a reciprocal, 2^-30; the argument of GELU adds
// |a| 2^-30 to the exponent. The tanh series and the sums of softmax and
// RMSNorm add no more than 2^-36 (softmax: the terms below 2^-40 of the largest
// are dropped, N 2^-40 at most for N columns).
#ifndef MF_KERNELS_REFERENCE_ACTIVATIONS_HPP_
#define MF_KERNELS_REFERENCE_ACTIVATIONS_HPP_

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "kernels/reference/functions.hpp"
#include "kernels/reference/roots.hpp"
#include "kernels/reference/sigmoid.hpp"

namespace mf::reference {

// A positive constant mantissa 2^exponent, the epsilon of RMSNorm.
struct Epsilon {
  uint32_t mantissa;
  int exponent;
};

namespace detail {

// Returns tanh(x) for x = (+/-) v 2^exponent below 1/4, v > 0: x (1 + d) with
// d = a1 t + ... + a6 t^6 (negative), t = x^2 in 32 fractional bits. The
// product is exact: v 2^32 less v |d|, below 2^64.
inline Number TanhSeries(uint32_t v, int exponent, bool negative) {
  const Wide square = MulWide(v, v);  // x^2 = square 2^(2 exponent).
  const int shift = 2 * exponent + 32;
  const int32_t t =
      int32_t(shift >= 0 ? square.low << shift : ShiftRight(square, -shift));
  const int32_t t2 = MulHiSigned(t, t), t4 = MulHiSigned(t2, t2);
  const int32_t* a = kTanhSeries;
  const int32_t odd = a[0] + MulHiSigned(a[2], t2) + MulHiSigned(a[4], t4);
  const int32_t even = a[1] + MulHiSigned(a[3], t2) + MulHiSigned(a[5], t4);
  const int32_t d = MulHiSigned(t, odd) + MulHiSigned(t2, even);
  const uint64_t magnitude = (uint64_t{v} << 32) - uint64_t{v} * uint32_t(-d);
  return NumberOf(magnitude, exponent - 32, negative);
}

// Returns tanh(x) for x = (+/-) v 2^exponent, v > 0.
inline Number TanhElement(uint32_t v, int exponent, bool negative) {
  if (detail::BitWidth(v) + exponent <= -2)
    return TanhSeries(v, exponent, negative);
  unsigned unused = 0;
  const Number u = ExpElement(v, exponent + 1, true, &unused);  // e^-2|x|.
  const uint32_t fraction = FractionOfNumber(u);
  const Number one_minus_u =
      NumberOf((uint64_t{1} << 32) - fraction, -32, false);
  Number r = Multiplied(one_minus_u, ReciprocalOf(fraction));  // 1 / (1 + u).
  r.negative = negative;
  return r;
}

// Returns GELU(x) for x = (+/-) v 2^exponent, v > 0.
inline Number GeluElement(uint32_t v, int exponent, bool negative) {
  const Number x = NumberOf(v, exponent, negative);
  if (detail::BitWidth(v) + exponent >
      14) {  // sigmoid(a) is 1 or 0 to the end.
    return negative ? Number{0, 0, false} : x;
  }
  // 1 + 0.044715 x^2 with 32 fractional bits: x^2 below 2^28.
  const Number cube = Multiplied(Normalized(MulWide(v, v), 2 * exponent, false),
                                 NumberOf(kGeluCubic, -32, false));
  const int shift = -(cube.exponent + 32);
  const uint64_t fixed =
      (uint64_t{1} << 32) + (shift >= 64 ? 0 : cube.magnitude >> shift);
  const Number a = Multiplied(Multiplied(x, NumberOf(kGeluScale, -30, false)),
                              NumberOf(fixed, -32, false));
  const Number sigma =
      SigmoidElement(uint32_t(a.magnitude >> 32), a.exponent + 32, negative);
  if (sigma.magnitude == 0) return {0, 0, false};
  return Multiplied(x, sigma);
}

// Returns a + b of two positive numbers: the sum of the halves, so that no
// carry leaves the 64 bits.
inline Number AddPositive(const Number& a, const Number& b) {
  if (a.magnitude == 0) return b;
  if (b.magnitude == 0) return a;
  const Number& high = Larger(a, b) ? a : b;
  const Number& low = Larger(a, b) ? b : a;
  const int shift = high.exponent - low.exponent;
  if (shift >= 64) return high;
  const uint64_t sum = (high.magnitude >> 1) + ((low.magnitude >> shift) >> 1);
  return NumberOf(sum, high.exponent + 1, false);
}

// Returns the number t 2^-40 of an exponential t of a row of softmax (below
// 1): its integer of 40 fractional bits, cut.
inline uint64_t FixedOfTerm(const Number& t) {
  const int shift = -(t.exponent + 40);
  return shift >= 64 ? 0 : t.magnitude >> shift;
}

}  // namespace detail

// The operations below write out = f(x) elementwise into `out`: an MF16-A
// tensor (Out) or a pair of them (PairOut), with the output scale 2^ko
// (kAutoOutputScale: the smallest that clips nothing); `scale` (may be null)
// receives the output scale. The flags are always 0.

// Computes out = tanh(x).
template <class Target>
inline unsigned Tanh(const ActView& x, int ko, const Target& out,
                     int* scale = nullptr) {
  std::vector<detail::Number> result(x.rows * x.cols,
                                     detail::Number{0, 0, false});
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (size_t n = 0; n < x.rows; ++n) {
    for (size_t m = 0; m < x.cols; ++m) {
      const ElementValue v = ElementOf(x, n, m);
      if (v.integer == 0) continue;
      result[n * x.cols + m] =
          detail::TanhElement(detail::Magnitude(v.integer),
                              v.x + x.kx - Fraction(x.w), v.integer < 0);
    }
  }
  const int chosen = detail::RoundAll(result, x.rows, x.cols, ko, out);
  if (scale != nullptr) *scale = chosen;
  return 0;
}

// Computes out = x sigmoid(2 sqrt(2 / pi) (x + 0.044715 x^3)), GELU.
template <class Target>
inline unsigned Gelu(const ActView& x, int ko, const Target& out,
                     int* scale = nullptr) {
  std::vector<detail::Number> result(x.rows * x.cols,
                                     detail::Number{0, 0, false});
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (size_t n = 0; n < x.rows; ++n) {
    for (size_t m = 0; m < x.cols; ++m) {
      const ElementValue v = ElementOf(x, n, m);
      if (v.integer == 0) continue;
      result[n * x.cols + m] =
          detail::GeluElement(detail::Magnitude(v.integer),
                              v.x + x.kx - Fraction(x.w), v.integer < 0);
    }
  }
  const int chosen = detail::RoundAll(result, x.rows, x.cols, ko, out);
  if (scale != nullptr) *scale = chosen;
  return 0;
}

// Computes out = softmax(x) along the rows: e^(x - max) / the sum of them.
template <class Target>
inline unsigned Softmax(const ActView& x, int ko, const Target& out,
                        int* scale = nullptr) {
  using detail::Number;
  std::vector<Number> result(x.rows * x.cols, Number{0, 0, false});
  const int base = x.kx - Fraction(x.w);  // The exponent of a lattice integer.
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (size_t n = 0; n < x.rows; ++n) {
    // The elements as integers at the exponent `base` (x_block is at most 15).
    std::vector<int64_t> lattice(x.cols);
    int64_t largest = INT64_MIN;
    for (size_t m = 0; m < x.cols; ++m) {
      const ElementValue v = ElementOf(x, n, m);
      lattice[m] = v.integer * (int64_t{1} << v.x);
      largest = std::max(largest, lattice[m]);
    }
    std::vector<Number> terms(x.cols);
    uint64_t total = 0;
    unsigned unused = 0;
    for (size_t m = 0; m < x.cols; ++m) {
      const uint64_t distance = uint64_t(largest - lattice[m]);
      const int cut = std::max(0, detail::BitWidth(distance) - 32);
      terms[m] = detail::ExpElement(uint32_t(distance >> cut), base + cut, true,
                                    &unused);
      total += detail::FixedOfTerm(terms[m]);
    }
    // The sum is 2^(bits - 41) (1 + f), at least 1: the largest term is 1.
    const int bits = detail::BitWidth(total);
    const uint32_t f = uint32_t((total << (64 - bits)) >> 31);
    Number inverse = detail::ReciprocalOf(f);
    inverse.exponent += 41 - bits;
    for (size_t m = 0; m < x.cols; ++m) {
      result[n * x.cols + m] = detail::Multiplied(terms[m], inverse);
    }
  }
  const int chosen = detail::RoundAll(result, x.rows, x.cols, ko, out);
  if (scale != nullptr) *scale = chosen;
  return 0;
}

// Computes out = x gain / sqrt(mean of x^2 along the row + eps): the gain is a
// tensor of one row of the columns of x.
template <class Target>
inline unsigned RmsNorm(const ActView& x, const ActView& gain,
                        const Epsilon& eps, int ko, const Target& out,
                        int* scale = nullptr) {
  using detail::Number;
  if (gain.rows != 1 || gain.cols != x.cols || eps.mantissa == 0) {
    throw std::invalid_argument(
        "RmsNorm: the gain is one row of the columns of x, eps is positive");
  }
  std::vector<Number> result(x.rows * x.cols, Number{0, 0, false});
  const int base = x.kx - Fraction(x.w);
  const Number epsilon = detail::NumberOf(eps.mantissa, eps.exponent, false);
  // 1 / N = 2^-(length - 1) / (1 + f).
  const uint32_t count = uint32_t(x.cols);
  Number inverse_count = detail::ReciprocalOf(detail::FractionOf(count));
  inverse_count.exponent -= detail::BitWidth(count) - 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (size_t n = 0; n < x.rows; ++n) {
    u128 squares = 0;  // The exact sum of the lattice integers squared.
    for (size_t m = 0; m < x.cols; ++m) {
      const ElementValue v = ElementOf(x, n, m);
      const u128 lattice = u128(detail::Magnitude(v.integer)) << v.x;
      squares += lattice * lattice;
    }
    Number mean = {0, 0, false};
    if (squares != 0) {
      const int bits = BitLength(squares);
      const uint32_t top =
          uint32_t(bits > 32 ? squares >> (bits - 32) : squares << (32 - bits));
      mean = detail::Multiplied(
          detail::Aligned(top, 2 * base + bits - 32, false), inverse_count);
    }
    const Number sum = detail::AddPositive(mean, epsilon);
    const Number factor =
        detail::RsqrtOf(uint32_t(sum.magnitude >> 32), sum.exponent + 32);
    for (size_t m = 0; m < x.cols; ++m) {
      const ElementValue v = ElementOf(x, n, m), g = ElementOf(gain, 0, m);
      if (v.integer == 0 || g.integer == 0) continue;
      result[n * x.cols + m] = detail::Multiplied(
          detail::Normalized(detail::MulWide(detail::Magnitude(v.integer),
                                             detail::Magnitude(g.integer)),
                             v.x + base + g.x + gain.kx - Fraction(gain.w),
                             (v.integer < 0) != (g.integer < 0)),
          factor);
    }
  }
  const int chosen = detail::RoundAll(result, x.rows, x.cols, ko, out);
  if (scale != nullptr) *scale = chosen;
  return 0;
}

}  // namespace mf::reference

#endif  // MF_KERNELS_REFERENCE_ACTIVATIONS_HPP_
