// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The scalar reference of the matrix-vector product: BSMF weights of any
// width and block size times one activation row (MF8-A or MF16-A). Unlike
// gemm (reference/gemm.hpp) it takes nothing from the decoders and the block
// sums of the kernels: every element is read from its bits (mul.hpp) and its
// product with the activation element is added to the int128 sum of the row,
// so the result is the sum over the elements and does not depend on how a
// kernel groups them. Output as in gemm: out.put(i, acc, Q[rho_i]) for row i
// (the exact values, the MF16 codes, or the MF16-A codes with their scale
// bytes for the M outputs of the row of activations).
//
// Naming: gemv is called by the tests, so it keeps the snake_case of the
// library interface (include/mf); the other functions follow the style guide.
#ifndef MF_KERNELS_REFERENCE_GEMV_HPP_
#define MF_KERNELS_REFERENCE_GEMV_HPP_

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "kernels/reference/gemm.hpp"
#include "kernels/reference/mul.hpp"
#include "mf/base.hpp"
#include "mf/formats/bsmf.hpp"
#include "mf/formats/mf8a.hpp"
#include "mf/formats/scale.hpp"
#include "mf/out.hpp"

namespace mf::reference {

// Returns acc of row `r` of `a` with the activation row `x` (its first row):
// the sum of the products of the elements, the lattice integer of a weight
// from its code by the definition of its profile (the steps of the header for
// profile Q). The sum is int128: for MF16-A activations it exceeds 64 bits.
inline i128 DotElements(const BsmfView& a, size_t r, const ActView& x) {
  i128 acc = 0;
  const size_t block = static_cast<size_t>(a.b);
  for (size_t k = 0; k < a.cols; ++k) {
    const uint32_t cw = ElementCode(a, r, k);
    const uint32_t cx = x.Code(0, k);
    const int32_t tk = a.T[RelativeCode(a, r, k / block)];
    const int32_t kw = a.profile == Profile::kQ
                           ? LatticeIntQ(a.w, a.lattice.steps, cw)
                           : LatticeInt(a.w, cw);
    acc += MulK(kw, tk, cx, x.scale[k / 32], x.w);
  }
  return acc;
}

// Computes the dot products of all the rows of `a` (BSMF weights) with the
// one row of activations `x`: out.put(i, acc, Q[rho_i]) for row i of `a`.
// Throws std::invalid_argument for operands that differ in cols, for more or
// fewer than one row of activations, and for cols not a multiple of 32 or
// weight blocks that do not divide 32.
inline void Gemv(const BsmfView& a, const ActView& x, const Out& out) {
  detail::CheckSameCols(a, x);
  if (x.rows != 1) {
    throw std::invalid_argument("gemv takes one activation row");
  }
  detail::CheckBlocks(a);
  detail::WithExact(a.rows, 1, out, [&](const Out& dest) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (size_t i = 0; i < a.rows; ++i) {
      dest.Put(i, DotElements(a, i, x), kQ.q[a.rowcode[i]]);
    }
  });
}

}  // namespace mf::reference

#endif  // MF_KERNELS_REFERENCE_GEMV_HPP_
