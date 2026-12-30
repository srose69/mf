// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The scalar reference of the dot-product kernels of MF weights without blocks
// (formats/mfw.hpp): MFW weights of any width, layout and profile times MF8-A
// or MF16-A activations, exact in int128, rounded once by the rules of
// formats/mf16.hpp and formats/mf16a.hpp. Every kernel of every architecture
// that reads MFW weights is checked bit for bit against it. The dot product of
// a weight row and an activation row:
//
//   acc = sum_J mu_J 2^x_J d_J,   d_J = sum_{k in J} (+/-K_w)(+/-K_x)
//
// where J are the blocks of 32 of the activations (|d_J| < 2^38; acc is below
// 2^72 for the longest rows), and the result is
//
//   result = acc 2^(e + kx - 5)
//
// with the exponent e of the weights (MF16-A: 2^(kx - 16)). The output scale
// has no significand: Out::mt is 1 and Out::E is MfwScales (out.hpp).
#ifndef MF_KERNELS_REFERENCE_MFW_HPP_
#define MF_KERNELS_REFERENCE_MFW_HPP_

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "kernels/reference/gemm.hpp"
#include "mf/base.hpp"
#include "mf/formats/mf8a.hpp"
#include "mf/formats/mfw.hpp"
#include "mf/out.hpp"

namespace mf::reference {

// Returns sum_J mu_J 2^x_J sum_{k in J} a_k x_k for a weight row `a` and an
// activation row `x` (signed lattice integers) of `blocks` blocks of 32, `sc`
// the scale bytes of the blocks of the activations.
inline i128 DotMfw(const int32_t* a, const int32_t* x, const uint8_t* sc,
                   size_t blocks) {
  i128 acc = 0;
  for (size_t j = 0; j < blocks; ++j) {
    int64_t d = 0;
    for (size_t k = 32 * j; k < 32 * j + 32; ++k) d += int64_t{a[k]} * x[k];
    acc += i128{d} * i128{Mf8aMm(sc[j])};
  }
  return acc;
}

// Computes the dot products of all the rows of `a` (MFW weights) with all the
// rows of `x` (MF8-A or MF16-A activations, the same cols): out.Put(i N + j,
// acc, 1) for row i of `a`, row j of `x`, N the rows of `x`. Throws
// std::invalid_argument for operands that differ in cols, or for cols not a
// multiple of 32.
inline void GemmMfw(const MfwView& a, const ActView& x, const Out& out) {
  if (a.cols != x.cols || a.cols % 32 != 0) {
    throw std::invalid_argument(
        "the operands differ in cols, or cols % 32 != 0");
  }
  const size_t m = a.rows;
  const size_t n = x.rows;
  const size_t k = a.cols;
  const std::vector<int32_t> xk = detail::ActivationLattice(x);
  detail::WithExact(m, n, out, [&](const Out& dest) {
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
      std::vector<int32_t> ak(k);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (size_t i = 0; i < m; ++i) {
        DecodeMfwRow(a, i, ak.data());
        for (size_t j = 0; j < n; ++j) {
          const i128 acc = DotMfw(ak.data(), xk.data() + j * k,
                                  x.scale + j * x.sstride, k / 32);
          dest.Put(i * n + j, acc, 1);
        }
      }
    }
  });
}

}  // namespace mf::reference

#endif  // MF_KERNELS_REFERENCE_MFW_HPP_
