// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// MF weights without blocks (formats/mfw.hpp), the MF family (mf.cuh) of the
// widths 4, 6, 8 and 16 with one exponent for the tensor: a weight is K 2^e,
// the lattice integer K of its code (Elem<kWidth, Profile>) and nothing else.
// There is no block code T, no row scale Q and no float, so the dot product of
// a block of 32 with an activation block of the scale mu 2^x is the integer
// d = sum K_w K_x times mu, shifted by x: the weighting of BSMF (bsmf.cuh) is
// the identity.
//
// MfwFormat<kWidth> (the weighting policy of the tile, as WeightFormat of
// bsmf.cuh) has:
//   kWideFold   S mu of an activation block can exceed int32 and is formed in
//               64 bits; otherwise mu is folded into the weights of the block.
//   kHalfSums   always false: no GEMV kernels read these weights yet.
//   Weight()    returns acc + (d0 + 2 d1) ta, d0 and d1 the dot products of a
//               block with the two planes of an MF8-A activation, ta the weight
//               of the block: 1, or mu where it is folded.
//
// The bounds of the 32-bit partials, for K_w up to Kw and activation lattice
// integers up to Kx per plane (MF8-A: |d0 + 2 d1| <= 32 Kw 182; MF16-A: a
// pass is one plane of at most 127, 32 Kw 127):
//   width     Kw        MF8-A sum    mu * sum     MF16-A sum    mu * sum
//   4         127       7.4e5        1.1e7        5.2e5         7.7e6
//   6, 8      1440      8.4e6        1.3e8        5.9e6         8.8e7
//   16        131071    7.6e8        1.1e10       5.3e8         8.0e9
// The sums of a block are below 2^31 for every width, and mu times the sum is
// too up to width 8, where mu is folded into the weights (kMuFolded of the
// tile). Width 16 forms S mu in 64 bits (a wide fold). The sums of a block are
// then added to an Acc64 (MF8-A) or an Acc96 (MF16-A) after the shift by x
// (and by 7 per plane pass), and the sum of a row stays below
// Kw 182 15 2^15 2^20 for MF8-A, which is 2^63.4 for Kw = 131071: MF8-A with
// width 16 takes an Acc96 as well (MfwAccumulator).
#ifndef MF_KERNELS_CUDA_FORMATS_MFW_CUH_
#define MF_KERNELS_CUDA_FORMATS_MFW_CUH_

#include <type_traits>

#include "kernels/cuda/common/portability.cuh"
#include "kernels/cuda/common/wide.cuh"
#include "kernels/cuda/formats/elements.cuh"
#include "kernels/cuda/formats/mf.cuh"
#include "kernels/cuda/formats/mf16.cuh"
#include "kernels/cuda/formats/mf4.cuh"
#include "kernels/cuda/formats/mf6.cuh"
#include "kernels/cuda/formats/mf8.cuh"
#include "mf/formats/mfw.hpp"

namespace mf::cuda::kernels {

template <int kWidth>
struct MfwFormat {
  static constexpr bool kWideFold = kWidth == 16;
  static constexpr bool kHalfSums = false;

  MF_DEVICE static int Weight(int acc, int d0, int d1, int ta) {
    return acc + (d0 + (d1 << 1)) * ta;
  }
};

// Returns the type of the exact sum of a row of weights of `kWidth` bits and
// activations of `kActBits` bits.
template <int kWidth, int kActBits>
using MfwAccumulator =
    std::conditional_t<kWidth == 16 || kActBits == 16, Acc96, Acc64>;

// The table of the lattice of profile Q that a CTA stages in shared memory:
// K of every magnitude index (128 int16 values) for the widths 4, 6 and 8, and
// A[G] and D[G] (32 + 32 int32 values) for width 16, where a table of K would
// have 32768 entries. Profile U has no table; its decoders take an int16
// pointer that they do not read.
template <int kWidth, bool kQ>
struct MfwTable {
  static constexpr bool kRanges = kWidth == 16 && kQ;
  using Entry = std::conditional_t<kRanges, int32_t, int16_t>;
  // The entries of the table in the header: none for profile U.
  static constexpr int kEntries = !kQ ? 0 : kWidth == 16 ? 64 : 128;
};

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_FORMATS_MFW_CUH_
