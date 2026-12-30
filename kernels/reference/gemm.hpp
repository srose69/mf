// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The scalar reference of the dot-product kernels: BSMF weights of any width
// and block size times MF8-A or MF16-A activations, exact in int128, rounded
// once by the rules of formats/mf16.hpp and formats/mf16a.hpp. Every kernel of
// every architecture is checked bit for bit against it. The dot product of a
// weight row and an activation row:
//
//   acc = sum_J mu_J 2^x_J sum_{j in J} T[kappa_j] d_j,
//   d_j = sum_k (+/-K_w)(+/-K_x)
//
// where J are the blocks of 32 of the activations (acc is below 2^58 for
// MF8-A, below 2^71 for MF16-A), and the result is
//
//   result = Q[rho] acc 2^(kx - 5) t / 256
//
// with Q[rho] acc exact in int128 (MF16-A: 2^(kx - 16)).
//
// Naming: gemm is called by the library and the tests, so it keeps the
// snake_case of the library interface (include/mf); the other functions
// follow the style guide.
#ifndef MF_KERNELS_REFERENCE_GEMM_HPP_
#define MF_KERNELS_REFERENCE_GEMM_HPP_

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "kernels/reference/mul.hpp"
#include "mf/base.hpp"
#include "mf/formats/bsmf.hpp"
#include "mf/formats/mf.hpp"
#include "mf/formats/mf8a.hpp"
#include "mf/formats/scale.hpp"
#include "mf/out.hpp"

namespace mf::reference {

// Returns the dot product d of `n` weights `a` and activations `x`, both
// signed lattice integers (|d| < 2^32 for a block of 32: 1440 48126 32).
inline int64_t BlockDot(const int16_t* a, const int32_t* x, size_t n) {
  int64_t d = 0;
  for (size_t i = 0; i < n; ++i) d += int64_t{a[i]} * x[i];
  return d;
}

// Returns sum_J mu_J 2^x_J sum_{j in J} T[ka_j] d_j for a weight row `a` and
// an activation row `x` (signed lattice integers) of `nblk` weight blocks of
// `blk` elements. `ka` are the relative codes of the blocks, `sc` the scale
// bytes of the blocks of 32 of the activations, `table` is T of the tensor.
//
// The block sums d stay below 1440 48126 32 < 2^32, the sum of an activation
// block below 2^40 and times mu 2^x below 2^59: the sum over the blocks of a
// row exceeds 64 bits for MF16-A activations on long rows.
inline i128 DotBlocks(const int16_t* a, const int32_t* x, const uint8_t* ka,
                      size_t nblk, size_t blk, const uint8_t* sc,
                      const int32_t* table) {
  i128 acc = 0;
  int64_t block_sum = 0;
  for (size_t j = 0; j < nblk; ++j) {
    const int64_t d = BlockDot(a + j * blk, x + j * blk, blk);
    block_sum += d * table[ka[j]];
    if (((j + 1) * blk) % 32 == 0) {
      const uint32_t mm = Mf8aMm(sc[(j + 1) * blk / 32 - 1]);
      acc += i128{block_sum} * i128{mm};
      block_sum = 0;
    }
  }
  return acc;
}

namespace detail {

// Runs `fill(out)`, which writes the products into `out`, and for an MF16-A
// output rounds them afterwards: the exact values of all the outputs come
// first (out.exact, or a buffer of this call), then the block scales and the
// codes by the rule of formats/mf16a.hpp (Mf16aEncode). `rows` x `cols` is
// the size of the output.
template <class Fill>
void WithExact(size_t rows, size_t cols, const Out& out, const Fill& fill) {
  if (out.scale == nullptr) {
    fill(out);
    return;
  }
  std::vector<i128> buffer;
  Out exact_out;
  if (out.exact != nullptr) {
    exact_out.exact = out.exact;
  } else {
    buffer.resize(rows * cols);
    exact_out.exact = buffer.data();
  }
  fill(exact_out);
  std::vector<i128> numerators(rows * cols);
  for (size_t i = 0; i < numerators.size(); ++i) {
    numerators[i] = exact_out.exact[i] * i128{out.mt};
  }
  Mf16aEncode(numerators.data(), rows, cols, out.E, out);
}

// Throws when the operands differ in cols.
inline void CheckSameCols(const BsmfView& a, const ActView& x) {
  if (a.cols != x.cols) throw std::invalid_argument("operands differ in cols");
}

// Throws when the activations cannot have scale blocks of 32 (cols % 32) or
// the weight blocks do not divide 32.
inline void CheckBlocks(const BsmfView& a) {
  if (a.cols % 32 != 0 || 32 % static_cast<size_t>(a.b) != 0) {
    throw std::invalid_argument(
        "the activations need cols % 32 == 0 and weight blocks dividing 32");
  }
}

// Returns the lattice integers of all the activations, row-major.
inline std::vector<int32_t> ActivationLattice(const ActView& x) {
  std::vector<int32_t> lattice(x.rows * x.cols);
  for (size_t j = 0; j < x.rows; ++j) {
    for (size_t k = 0; k < x.cols; ++k) {
      lattice[j * x.cols + k] = LatticeInt(x.w, x.Code(j, k));
    }
  }
  return lattice;
}

}  // namespace detail

// Computes the dot products of all the rows of `a` (BSMF weights) with all the
// rows of `x` (MF8-A or MF16-A activations, the same cols): out.put(i N + j,
// acc, Q[rho_i]) for row i of `a`, row j of `x`, N the rows of `x`. Throws
// std::invalid_argument for operands that differ in cols, or for cols not a
// multiple of 32 or weight blocks that do not divide 32.
inline void Gemm(const BsmfView& a, const ActView& x, const Out& out) {
  detail::CheckSameCols(a, x);
  detail::CheckBlocks(a);
  const size_t m = a.rows;
  const size_t n = x.rows;
  const size_t k = a.cols;
  const size_t nb = a.Nblk();
  const std::vector<int32_t> xk = detail::ActivationLattice(x);
  detail::WithExact(m, n, out, [&](const Out& dest) {
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
      std::vector<int16_t> ak(k);
      std::vector<uint8_t> relative(nb);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (size_t i = 0; i < m; ++i) {
        DecodeRow(a, i, ak.data());
        RelcodesRow(a, i, relative.data());
        const int64_t qa = kQ.q[a.rowcode[i]];
        for (size_t j = 0; j < n; ++j) {
          const uint8_t* scale = x.scale + j * x.sstride;
          const i128 acc =
              DotBlocks(ak.data(), xk.data() + j * k, relative.data(), nb,
                        static_cast<size_t>(a.b), scale, a.T);
          dest.Put(i * n + j, acc, qa);
        }
      }
    }
  });
}

}  // namespace mf::reference

#endif  // MF_KERNELS_REFERENCE_GEMM_HPP_
