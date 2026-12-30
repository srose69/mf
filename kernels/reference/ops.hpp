// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The scalar reference of the operations on MF-A tensors (MF8-A, MF16-A):
// the arithmetic of a layer outside the product, with no trip through a
// floating-point type. An operation is exact on the integers of the elements
// and rounds once, into MF16-A, by the rule of the output of a product
// (formats/mf16a.hpp: the scale byte of a block of 32 is the smallest that
// clips nothing, the codes are the nearest nodes), so its result is the same on
// every device.
//
// An element of an MF-A tensor is (+/-) V 2^e with the integer V = K mu
// (below 2^20) and the exponent e = x + kx - h of its block (h = 5 for MF8-A,
// 16 for MF16-A, x the exponent of the scale byte). The operations take the
// tensors as `ActView` and write MF16-A with the output scale 2^ko (the
// exponent kx of the result) into the `Out` of a product: codes `rows x
// Mf16aYstride(cols)`, scale bytes `rows x Mf16aSstride(cols)`.
//
//   Add   a + b, the same shape; the exponents of the operands differ by at
//         most kMaxExponentGap, their exact sum is an integer of 106 bits.
//   Mul   a b, the same shape; the exact product is V_a V_b 2^(...).
#ifndef MF_KERNELS_REFERENCE_OPS_HPP_
#define MF_KERNELS_REFERENCE_OPS_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "mf/base.hpp"
#include "mf/formats/mf.hpp"
#include "mf/formats/mf16.hpp"
#include "mf/formats/mf16a.hpp"
#include "mf/formats/mf8a.hpp"
#include "mf/out.hpp"

namespace mf::reference {

// The largest difference of the exponents kx - h of two operands of Add: the
// shifted integers stay within 106 bits, the range of the rounding.
constexpr int kMaxExponentGap = 64;

// An element as the signed integer V = (+/-) K mu and the exponent x of its
// block (e = x + kx - h).
struct ElementValue {
  int64_t integer;
  int x;
};

// Returns the lattice integer K of a code of width `width`, with its sign.
inline int64_t SignedK(int width, uint32_t code) {
  if (width == 16) {
    const int64_t k = Mf16K(code & 0x7FFFu);
    return (code & 0x8000u) != 0 ? -k : k;
  }
  const int64_t k = ElementK(8, code & 0x7Fu);
  return (code & 0x80u) != 0 ? -k : k;
}

// Returns element `col` of row `row` of `t`.
inline ElementValue ElementOf(const ActView& t, size_t row, size_t col) {
  const uint8_t byte = t.scale[row * t.sstride + col / 32];
  return {SignedK(t.w, t.Code(row, col)) * int64_t(8 + (byte & 7)),
          (byte >> 3) & 15};
}

// Returns the exponent h of the values of width `width`: 16 or 5.
constexpr int Fraction(int width) { return width == 16 ? 16 : 5; }

// Returns the rows x cols exact values `values` (the integers at the exponent
// `base`) rounded into `out` with the output scale 2^ko: the same rounding as
// the output of a product, for the position num 2^E on the static lattice of
// MF16 with E = base + 13 - ko.
inline void RoundToActs(const std::vector<i128>& values, size_t rows,
                        size_t cols, int base, int ko, const Out& out) {
  // Mf16aEncode takes the values as [feature][token].
  std::vector<i128> transposed(values.size());
  for (size_t n = 0; n < rows; ++n) {
    for (size_t m = 0; m < cols; ++m) {
      transposed[m * rows + n] = values[n * cols + m];
    }
  }
  Mf16aEncode(transposed.data(), cols, rows, base + 13 - ko, out);
}

inline void CheckSameShape(const ActView& a, const ActView& b) {
  if (a.rows != b.rows || a.cols != b.cols) {
    throw std::invalid_argument("MF-A operation: the operands differ in shape");
  }
}

// Computes out = a + b into MF16-A with the output scale 2^ko.
inline void Add(const ActView& a, const ActView& b, int ko, const Out& out) {
  CheckSameShape(a, b);
  const int ea = a.kx - Fraction(a.w), eb = b.kx - Fraction(b.w);
  if (std::abs(ea - eb) > kMaxExponentGap) {
    throw std::invalid_argument(
        "Add: the exponents of the operands differ by more than 64");
  }
  const int base = std::min(ea, eb);
  std::vector<i128> sum(a.rows * a.cols);
  for (size_t n = 0; n < a.rows; ++n) {
    for (size_t m = 0; m < a.cols; ++m) {
      const ElementValue x = ElementOf(a, n, m), y = ElementOf(b, n, m);
      sum[n * a.cols + m] = i128(x.integer) * (i128(1) << (x.x + ea - base)) +
                            i128(y.integer) * (i128(1) << (y.x + eb - base));
    }
  }
  RoundToActs(sum, a.rows, a.cols, base, ko, out);
}

// Computes out = a b, elementwise, into MF16-A with the output scale 2^ko.
inline void Mul(const ActView& a, const ActView& b, int ko, const Out& out) {
  CheckSameShape(a, b);
  const int base = a.kx - Fraction(a.w) + b.kx - Fraction(b.w);
  std::vector<i128> product(a.rows * a.cols);
  for (size_t n = 0; n < a.rows; ++n) {
    for (size_t m = 0; m < a.cols; ++m) {
      const ElementValue x = ElementOf(a, n, m), y = ElementOf(b, n, m);
      product[n * a.cols + m] =
          i128(x.integer) * i128(y.integer) * (i128(1) << (x.x + y.x));
    }
  }
  RoundToActs(product, a.rows, a.cols, base, ko, out);
}

}  // namespace mf::reference

#endif  // MF_KERNELS_REFERENCE_OPS_HPP_
