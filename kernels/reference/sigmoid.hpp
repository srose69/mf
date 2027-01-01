// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// Sigmoid, SiLU and SwiGLU of MF-A tensors in 32-bit words: the activation of
// the feed-forward block of a transformer, x sigmoid(x) up, as one chain per
// element with the one rounding into MF16-A (or into a pair, MF16x2-A) at its
// end. The chain is the arithmetic of functions.hpp (additions, small
// multiplies, the high word of a 32 x 32 product, table reads), with no
// division, no 128-bit integer and no loop, so a kernel is the same chain on
// every lane.
//
// With u = e^-|x| in (0, 1) (the exponential of functions.hpp) the sigmoid is
//   x >= 0   1 / (1 + u)           x < 0   u / (1 + u)
// one reciprocal R = 1 / (1 + u) and, for a negative x, one product with u.
// The fraction of u, of 32 bits, is at once the fraction of the mantissa 1 + u
// (u is below 1), so the reciprocal takes it as it is: ReciprocalOf of
// functions.hpp, the stages of the reduction of the log2 (c1 from a table, c2
// and c3 as multiples of small integers) and one multiply by 1 - r3. Then the
// integers of the two elements multiply exactly (V = K mu, below 2^20: two
// words), and one more product with the sigmoid gives the result.
//
// The multiplies: 3 for the exponential and 3 for its argument (log2 e), 4 for
// the reciprocal, 1 for the sigmoid of a negative x, 2 for the integers and 1
// for the result, about 14 of 32 x 32 bits in all, in a chain 13 deep.
//
// The error is 2^-29 of the value (the exponential 2^-29.5, the reciprocal and
// the products 2^-31 each), the error of exp: the result differs from the
// correctly rounded one by a code in the rare cases that a node lies within it.
// Beyond |x| of 2^14 / log2(e) the exponential is out of its domain, u is zero
// and the sigmoid is 1 or 0.
#ifndef MF_KERNELS_REFERENCE_SIGMOID_HPP_
#define MF_KERNELS_REFERENCE_SIGMOID_HPP_

#include <cstddef>
#include <cstdint>
#include <vector>

#include "kernels/reference/functions.hpp"

namespace mf::reference {

namespace detail {

// Returns sigmoid(x) for x = (+/-) a 2^exponent, a != 0, as a number.
inline Number SigmoidElement(uint32_t a, int exponent, bool negative) {
  unsigned unused = 0;
  const Number u = ExpElement(a, exponent, true, &unused);  // e^-|x|, below 1.
  const Number r = ReciprocalOf(FractionOfNumber(u));       // 1 / (1 + u).
  return negative ? Multiplied(u, r) : r;
}

// Returns x sigmoid(x) up of two elements, x = x_v 2^x_e and up = u_v 2^u_e
// (integers, signed), as a number: SiLU of x is the case up = 1.
inline Number SwiGluElement(int64_t x_v, int x_e, int64_t u_v, int u_e) {
  if (x_v == 0 || u_v == 0) return {0, 0, false};
  const uint32_t a = Magnitude(x_v), b = Magnitude(u_v);
  const Number sigma = SigmoidElement(a, x_e, x_v < 0);
  if (sigma.magnitude == 0) return {0, 0, false};
  return Multiplied(
      Normalized(MulWide(a, b), x_e + u_e, (x_v < 0) != (u_v < 0)), sigma);
}

}  // namespace detail

// The operations below write out = f(x) elementwise (the same shape) into
// `out`: an MF16-A tensor (Out) or a pair of them (PairOut), with the output
// scale 2^ko (kAutoOutputScale: the smallest that clips nothing); `scale` (may
// be null) receives the output scale. The flags are always 0.

// Computes out = sigmoid(x).
template <class Target>
inline unsigned Sigmoid(const ActView& x, int ko, const Target& out,
                        int* scale = nullptr) {
  std::vector<detail::Number> result(x.rows * x.cols);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (size_t n = 0; n < x.rows; ++n) {
    for (size_t m = 0; m < x.cols; ++m) {
      const ElementValue v = ElementOf(x, n, m);
      result[n * x.cols + m] =
          v.integer == 0 ? detail::Aligned(0x80000000u, -32, false)
                         : detail::SigmoidElement(detail::Magnitude(v.integer),
                                                  v.x + x.kx - Fraction(x.w),
                                                  v.integer < 0);
    }
  }
  const int chosen = detail::RoundAll(result, x.rows, x.cols, ko, out);
  if (scale != nullptr) *scale = chosen;
  return 0;
}

// Computes out = x sigmoid(x), SiLU.
template <class Target>
inline unsigned Silu(const ActView& x, int ko, const Target& out,
                     int* scale = nullptr) {
  std::vector<detail::Number> result(x.rows * x.cols);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (size_t n = 0; n < x.rows; ++n) {
    for (size_t m = 0; m < x.cols; ++m) {
      const ElementValue v = ElementOf(x, n, m);
      result[n * x.cols + m] =
          detail::SwiGluElement(v.integer, v.x + x.kx - Fraction(x.w), 1, 0);
    }
  }
  const int chosen = detail::RoundAll(result, x.rows, x.cols, ko, out);
  if (scale != nullptr) *scale = chosen;
  return 0;
}

// Computes out = silu(gate) up in ONE chain: no tensor between the steps and
// one rounding at the end. (Silu of the gate followed by Mul with up rounds
// twice.)
template <class Target>
inline unsigned SwiGlu(const ActView& gate, const ActView& up, int ko,
                       const Target& out, int* scale = nullptr) {
  CheckSameShape(gate, up);
  std::vector<detail::Number> result(gate.rows * gate.cols);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (size_t n = 0; n < gate.rows; ++n) {
    for (size_t m = 0; m < gate.cols; ++m) {
      const ElementValue g = ElementOf(gate, n, m), u = ElementOf(up, n, m);
      result[n * gate.cols + m] =
          detail::SwiGluElement(g.integer, g.x + gate.kx - Fraction(gate.w),
                                u.integer, u.x + up.kx - Fraction(up.w));
    }
  }
  const int chosen = detail::RoundAll(result, gate.rows, gate.cols, ko, out);
  if (scale != nullptr) *scale = chosen;
  return 0;
}

}  // namespace mf::reference

#endif  // MF_KERNELS_REFERENCE_SIGMOID_HPP_
