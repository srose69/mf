// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The tile kernels: the sums of a register tile (some vectors of eight weight
// rows times some tokens) over a K block, added to the exact sums of a work
// item. The tile shapes that exist are the ones TileShapeFor gives for the
// formats and the narrower ones for the edges of a work item; a kernel
// is chosen at run time from the shape (DispatchKernel) and compiled for each.
//
// The weights are a policy `Weights` (gemm/bsmf.hpp, gemm/mfw.hpp) with the
// members kWide, kLargeLattice, kBlockSize and kPlanes (the constants of the
// arithmetic, math/dot.hpp); the activations are PackedActs of the format
// `kActWidth`.
#ifndef MF_KERNELS_CPU_INTEL_MATH_KERNEL_HPP_
#define MF_KERNELS_CPU_INTEL_MATH_KERNEL_HPP_

#include <cstddef>
#include <cstdint>

#include "kernels/cpu/intel/common/tiling.hpp"
#include "kernels/cpu/intel/math/acts.hpp"
#include "kernels/cpu/intel/math/dot.hpp"
#include "kernels/cpu/intel/math/sums.hpp"

namespace mf::intel {

// The decoded weights of a K block (gemm/bsmf.hpp, gemm/mfw.hpp) of the
// vectors of rows of a kernel call: the panels of the vectors are
// PanelWords(planes) apart (the T panels, for wide weights, ScalePanelWords
// apart).
struct WeightPanels {
  // The panel of the first vector of rows.
  const int32_t* weights;
  // The T panel of the first vector of rows (wide weights), else null.
  const int32_t* scales;
};

// Returns the constants of the register tile of `kRowVecs` vectors of rows and
// `kTokenCount` tokens of the weights `Weights` against the activations of
// `kActWidth` bits.
template <class Weights, int kActWidth, int kRowVecs, int kTokenCount>
using ShapeOf =
    KernelShape<Weights::kWide, Weights::kLargeLattice, Weights::kBlockSize,
                kActWidth, Weights::kPlanes, kRowVecs, kTokenCount>;

// Adds the int64 sums `c` of a kernel call (eight for each (vector of rows,
// token), see Micro) to the sums of the work item at `lo` (and `hi` where the
// sums are 128-bit): token t is at t kRowGroup, vector r of rows at 8 r.
template <class Shape>
inline void AccumulateSums(const int64_t* c, int64_t* lo, int64_t* hi) {
  for (int r = 0; r < Shape::kRowVectors; ++r) {
    for (int t = 0; t < Shape::kTokens; ++t) {
      const size_t offset = static_cast<size_t>(t) * kRowGroup +
                            static_cast<size_t>(r) * kVectorRows;
      const int64_t* s =
          c + static_cast<size_t>(r * Shape::kTokens + t) * kVectorRows;
      if constexpr (Shape::kSums128) {
        Add128(lo + offset, hi + offset, s);
      } else {
        Add64(lo + offset, s);
      }
    }
  }
}

// Runs the kernel of `kRowVecs` vectors of eight rows and `kTokenCount` tokens
// from the token `token0` over the K range `k`, and adds its sums to the work
// item: `lo` (and `hi`) at the first row of the first vector, token t at
// t kRowGroup, vector r at 8 r.
template <class Weights, int kActWidth, int kRowVecs, int kTokenCount>
inline void RunKernel(const WeightPanels& panels,
                      const PackedActs<kActWidth>& acts, size_t token0,
                      const KRange& k, int64_t* lo, int64_t* hi) {
  using Shape = ShapeOf<Weights, kActWidth, kRowVecs, kTokenCount>;
  KernelOperands<kTokenCount> ops{};
  ops.weights = panels.weights;
  ops.scales = panels.scales;
  for (int t = 0; t < kTokenCount; ++t) {
    ops.acts[t] = acts.Pairs(token0 + static_cast<size_t>(t), k.Pair0());
    ops.multipliers[t] =
        acts.Multipliers(token0 + static_cast<size_t>(t), k.chunk0);
  }
  ops.chunks = k.chunks;
  alignas(32)
      int64_t c[static_cast<size_t>(kRowVecs * kTokenCount) * kVectorRows] = {};
  Micro<Shape>(ops, c);
  AccumulateSums<Shape>(c, lo, hi);
}

// Runs the kernel of the shape (`kRowVecs`, `kTokenCount`) if the formats have
// it, that is if TileShapeFor allows that many tokens and vectors of rows;
// does nothing otherwise (the kernel is not compiled).
template <class Weights, int kActWidth, int kRowVecs, int kTokenCount>
inline void RunKernelIf(const WeightPanels& panels,
                        const PackedActs<kActWidth>& acts, size_t token0,
                        const KRange& k, int64_t* lo, int64_t* hi) {
  constexpr TileShape kShape =
      TileShapeFor(Weights::kWide, kActWidth, kTokenCount, Weights::kPlanes);
  if constexpr (kShape.tokens == kTokenCount &&
                kShape.row_vectors >= kRowVecs) {
    RunKernel<Weights, kActWidth, kRowVecs, kTokenCount>(panels, acts, token0,
                                                         k, lo, hi);
  }
}

// Returns the key of a tile shape for the switch of DispatchKernel.
constexpr int ShapeKey(int row_vectors, int tokens) {
  return tokens * 8 + row_vectors;
}

// Runs the kernel of `row_vectors` vectors of rows and `tokens` tokens (the
// shapes of RunKernelIf; any other shape runs the 1 x 4 kernel).
template <class Weights, int kActWidth>
inline void DispatchKernel(int row_vectors, int tokens,
                           const WeightPanels& panels,
                           const PackedActs<kActWidth>& acts, size_t token0,
                           const KRange& k, int64_t* lo, int64_t* hi) {
  switch (ShapeKey(row_vectors, tokens)) {
    case ShapeKey(1, 1):
      RunKernelIf<Weights, kActWidth, 1, 1>(panels, acts, token0, k, lo, hi);
      break;
    case ShapeKey(2, 1):
      RunKernelIf<Weights, kActWidth, 2, 1>(panels, acts, token0, k, lo, hi);
      break;
    case ShapeKey(4, 1):
      RunKernelIf<Weights, kActWidth, 4, 1>(panels, acts, token0, k, lo, hi);
      break;
    case ShapeKey(1, 2):
      RunKernelIf<Weights, kActWidth, 1, 2>(panels, acts, token0, k, lo, hi);
      break;
    case ShapeKey(2, 2):
      RunKernelIf<Weights, kActWidth, 2, 2>(panels, acts, token0, k, lo, hi);
      break;
    case ShapeKey(1, 3):
      RunKernelIf<Weights, kActWidth, 1, 3>(panels, acts, token0, k, lo, hi);
      break;
    default:
      RunKernelIf<Weights, kActWidth, 1, 4>(panels, acts, token0, k, lo, hi);
  }
}

}  // namespace mf::intel

#endif  // MF_KERNELS_CPU_INTEL_MATH_KERNEL_HPP_
