// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// MF16x2-A: activations of about 32 significant bits as a pair of MF16-A
// tensors (the way a float64 is two float32, but built on the exact lattice
// integers of MF). One logical tensor, two physical planes:
//
//   hi  MF16-A, the nearest node of the value (a valid MF16-A tensor by itself)
//   lo  MF16-A of the remainder value - hi, with the exponent kx_lo = kx_hi -
//   15
//
// so hi alone is the MF16-A rounding of the value, and hi + lo is it to about
// 2^-30 of the largest value of a block. (Above the knee of MF16 the nodes of
// hi are two units apart and the remainder reaches a whole unit of its block
// scale, 15 2^15 2^(ko - 16); the largest value of lo at kx_hi - 15 is 2^0.55
// above it.) The planes are separate buffers of the layout of ActView, each
// with its own scale bytes.
//
// An operation reads hi + lo of its operands as exact integers (the exact value
// of an element is two lattice integers times powers of two), forms the exact
// result, and rounds ONCE into a pair: hi is the MF16-A rounding of the result,
// lo the MF16-A rounding of what hi left. No partial product is rounded, so
// there is no loss to cancellation and nothing for a Karatsuba or Dekker
// correction to repair: the sum a_h b_h + a_h b_l + a_l b_h + a_l b_l is formed
// exactly (the bits more than 100 below the largest of a block are dropped, far
// under the precision of the pair).
#ifndef MF_KERNELS_REFERENCE_PAIR_HPP_
#define MF_KERNELS_REFERENCE_PAIR_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "kernels/reference/ops.hpp"
#include "mf/out.hpp"

namespace mf::reference {

// The exponent of lo relative to hi.
constexpr int kPairShift = 15;

// The two planes of an operand.
struct PairView {
  ActView hi;
  ActView lo;
};

// The two planes of a result: MF16-A buffers of the shape of the operands.
struct PairOut {
  Out hi;
  Out lo;
};

// An exact value n 2^e.
struct Exact {
  i128 n;
  int e;
};

inline int BitLengthOf(u128 v) { return BitLength(v); }

inline void CheckPair(const PairView& p) {
  if (p.hi.w != 16 || p.lo.w != 16 || p.lo.kx != p.hi.kx - kPairShift ||
      p.hi.rows != p.lo.rows || p.hi.cols != p.lo.cols) {
    throw std::invalid_argument(
        "MF16x2-A: two MF16-A planes of one shape, kx_lo = kx_hi - 15");
  }
}

// Returns the exact value of element (row, col) of the pair: hi + lo.
inline Exact PairElement(const PairView& p, size_t row, size_t col) {
  const ElementValue h = ElementOf(p.hi, row, col),
                     l = ElementOf(p.lo, row, col);
  const int eh = h.x + p.hi.kx - 16, el = l.x + p.lo.kx - 16;
  const int base = std::min(eh, el);
  return {i128(h.integer) * (i128(1) << (eh - base)) +
              i128(l.integer) * (i128(1) << (el - base)),
          base};
}

// Writes the pair of the exact values `v` (rows x cols) into `out` with the
// output scale 2^ko of hi: per block of 32, the values are aligned at the
// exponent top - 100 (what lies lower is dropped), hi is rounded by the rule
// of the output of a product, and lo is the same rounding of the remainder
// under the scale 2^(ko - 15).
inline void RoundToPair(const std::vector<Exact>& v, size_t rows, size_t cols,
                        int ko, const PairOut& out) {
  const int ko_lo = ko - kPairShift;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (size_t n = 0; n < rows; ++n) {
    for (size_t b = 0; b * 32 < cols; ++b) {
      const size_t first = b * 32, count = std::min<size_t>(32, cols - first);
      int top = INT32_MIN;
      for (size_t k = 0; k < count; ++k) {
        const Exact& x = v[n * cols + first + k];
        const u128 magnitude = x.n < 0 ? u128(0) - u128(x.n) : u128(x.n);
        if (magnitude != 0) top = std::max(top, x.e + BitLengthOf(magnitude));
      }
      uint32_t byte_hi = 0, byte_lo = 0;
      std::vector<i128> num(count), rest(count);
      std::vector<uint16_t> hi_codes(count, 0);
      const int base = top == INT32_MIN ? 0 : top - 100;
      const int e_hi = base + 13 - ko, e_lo = base + 13 - ko_lo;
      for (size_t k = 0; k < count; ++k) {
        const Exact& x = v[n * cols + first + k];
        const int shift = x.e - base;
        // An element 127 bits or more below the alignment is far under the
        // precision of the pair.
        num[k] = shift >= 0     ? x.n * (i128(1) << shift)
                 : -shift > 126 ? i128(0)
                 : x.n < 0      ? -((-x.n) >> -shift)
                                : x.n >> -shift;
        const u128 magnitude =
            num[k] < 0 ? u128(0) - u128(num[k]) : u128(num[k]);
        byte_hi = std::max(byte_hi, Mf16aNeed(magnitude, e_hi + 3));
      }
      for (size_t k = 0; k < count; ++k) {
        hi_codes[k] = Mf16aCode(num[k], e_hi, byte_hi);
        // the value of the code in units of 2^base: K mu 2^(x - E - 3), made
        // integral by the shift of 100 bits of the alignment
        const int x = int(byte_hi >> 3), mu = 8 + int(byte_hi & 7);
        const int64_t kk = int64_t(Mf16K(hi_codes[k] & 0x7FFFu)) * mu;
        const int power = x - e_hi - 3;
        i128 value = kk == 0        ? i128(0)
                     : power >= 0   ? i128(kk) * (i128(1) << power)
                     : -power > 126 ? i128(0)
                                    : i128(kk) >> -power;
        if ((hi_codes[k] & 0x8000u) != 0) value = -value;
        rest[k] = num[k] - value;
        const u128 magnitude =
            rest[k] < 0 ? u128(0) - u128(rest[k]) : u128(rest[k]);
        byte_lo = std::max(byte_lo, Mf16aNeed(magnitude, e_lo + 3));
      }
      for (size_t k = 0; k < count; ++k) {
        out.hi.code[n * out.hi.ystride + first + k] = hi_codes[k];
        out.lo.code[n * out.lo.ystride + first + k] =
            Mf16aCode(rest[k], e_lo, byte_lo);
      }
      out.hi.scale[n * out.hi.sstride + b] = uint8_t(byte_hi);
      out.lo.scale[n * out.lo.sstride + b] = uint8_t(byte_lo);
    }
    for (size_t m = cols; m < out.hi.ystride; ++m)
      out.hi.code[n * out.hi.ystride + m] = 0;
    for (size_t m = cols; m < out.lo.ystride; ++m)
      out.lo.code[n * out.lo.ystride + m] = 0;
    for (size_t b = (cols + 31) / 32; b < out.hi.sstride; ++b)
      out.hi.scale[n * out.hi.sstride + b] = 0;
    for (size_t b = (cols + 31) / 32; b < out.lo.sstride; ++b)
      out.lo.scale[n * out.lo.sstride + b] = 0;
  }
}

// Computes out = a + b of two pairs of one shape.
inline void AddPairs(const PairView& a, const PairView& b, int ko,
                     const PairOut& out) {
  CheckPair(a);
  CheckPair(b);
  if (a.hi.rows != b.hi.rows || a.hi.cols != b.hi.cols) {
    throw std::invalid_argument("MF16x2-A add: the operands differ in shape");
  }
  std::vector<Exact> sum(a.hi.rows * a.hi.cols);
  for (size_t n = 0; n < a.hi.rows; ++n) {
    for (size_t m = 0; m < a.hi.cols; ++m) {
      const Exact x = PairElement(a, n, m), y = PairElement(b, n, m);
      const int base = std::min(x.e, y.e);
      if (std::max(x.e, y.e) - base > 40) {
        sum[n * a.hi.cols + m] =
            x.e > y.e ? x : y;  // the smaller one is 2^-40 below
        continue;
      }
      sum[n * a.hi.cols + m] = {
          x.n * (i128(1) << (x.e - base)) + y.n * (i128(1) << (y.e - base)),
          base};
    }
  }
  RoundToPair(sum, a.hi.rows, a.hi.cols, ko, out);
}

// Computes out = a b of two pairs of one shape: the four products exactly.
inline void MultiplyPairs(const PairView& a, const PairView& b, int ko,
                          const PairOut& out) {
  CheckPair(a);
  CheckPair(b);
  if (a.hi.rows != b.hi.rows || a.hi.cols != b.hi.cols) {
    throw std::invalid_argument(
        "MF16x2-A multiply: the operands differ in shape");
  }
  std::vector<Exact> product(a.hi.rows * a.hi.cols);
  for (size_t n = 0; n < a.hi.rows; ++n) {
    for (size_t m = 0; m < a.hi.cols; ++m) {
      const Exact x = PairElement(a, n, m), y = PairElement(b, n, m);
      product[n * a.hi.cols + m] = {x.n * y.n, x.e + y.e};
    }
  }
  RoundToPair(product, a.hi.rows, a.hi.cols, ko, out);
}

}  // namespace mf::reference

#endif  // MF_KERNELS_REFERENCE_PAIR_HPP_
