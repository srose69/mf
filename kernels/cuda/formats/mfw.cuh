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
// MfwKmax<kWidth, kQ>() is the largest lattice integer of the elements: it
// bounds the dot product of a plane of the activations (act.cuh) with a block
// of 32 and so how many planes one sum holds. T is 1, so the dot products are
// added to the sums as they are. The sums of a block are then added to an
// accumulator after the shift by x (and by 7 per plane): an Acc64 where the sum
// of a row stays below 2^63 for every row of at most 2^20 elements
// (MfwSumFits64), an Acc96 otherwise (MfwAccumulator).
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

// Returns the largest lattice integer of the elements of width `kWidth` in
// profile U, or in profile Q (the lattice of the header, up to 131071 at width
// 16).
template <int kWidth, bool kQ>
constexpr long long MfwKmax() {
  if constexpr (kQ) {
    return kWidth == 4 ? 127 : kWidth == 16 ? 131071 : 1440;
  } else {
    return kWidth == 4 ? 8 : kWidth == 6 ? 42 : kWidth == 8 ? 182 : 48126;
  }
}

// Returns whether the exact sum of a row of weights of `kWidth` bits (profile
// Q or U) and activations of `kActBits` bits is below 2^63 for every row of the
// kernels (at most 2^20 elements, 2^15 chunks): a chunk of 32 adds at most 32
// Kw V 2^15 for V = K mu up to 721890 (MF16-A) or 2730 (MF8-A).
template <int kWidth, int kActBits, bool kQ>
constexpr bool MfwSumFits64() {
  constexpr long long kMaxV = kActBits == 16 ? 721890 : 2730;
  // Kw 32 V 2^15 2^15 < 2^63.
  return MfwKmax<kWidth, kQ>() * kMaxV * 32 < (1LL << 33);
}

// Returns the type of the exact sum of a row of weights of `kWidth` bits and
// activations of `kActBits` bits: an Acc64 where it fits, an Acc96 otherwise.
template <int kWidth, int kActBits, bool kQ>
using MfwAccumulator =
    std::conditional_t<MfwSumFits64<kWidth, kActBits, kQ>(), Acc64, Acc96>;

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
