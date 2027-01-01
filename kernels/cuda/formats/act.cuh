// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The interface of the activations of a product: ActFormat<kBits> with one
// specialization per width, MF8-A (8, mf8a.cuh) and MF16-A (16, mf16a.cuh).
//
// The activations reach the kernels as the int8 planes of V = K mu, the lattice
// integer K of a code times the multiplier mu of the scale byte of its block
// (V < 2^20): V = v0 + 2^7 v1 + 2^14 v2 with the digits |v_p| <= 127 and the
// sign of the element on every plane (MF8-A: two planes, MF16-A: three). A dp4a
// over a plane then gives a sum that mu has already weighted, and the scale of
// a block is left with its exponent x alone.
//
//   Accumulator  the type of the exact sum of an output.
//   kPlanes      the int8 planes of V in device memory.
//   Fold()       adds a weighted sum of an activation block to an accumulator,
//                shifted by the exponent x of the scale byte and by the weight
//                of the first plane of the sum.
//
// The sums of the planes are formed per group of planes: the dot product d_p of
// a plane with the weights is weighted by T (the relative scale of the block of
// weights, 1 without blocks) into s += T d_p 2^(7 (p - first)), and the group
// is folded when it is complete. A group is as many planes as the sum can hold
// in 32 bits (GroupPlanes), so that a product with few planes needs few folds.
#ifndef MF_KERNELS_CUDA_FORMATS_ACT_CUH_
#define MF_KERNELS_CUDA_FORMATS_ACT_CUH_

#include "kernels/cuda/common/portability.cuh"

namespace mf::cuda::kernels {

template <int kBits>
struct ActFormat;

template <int kBits>
using AccumulatorOf = typename ActFormat<kBits>::Accumulator;

// The bits of a digit of the planes: the radix of the planes is 2^7.
constexpr int kPlaneBits = 7;

// The largest relative scale T of a block of BSMF weights (formats/scale.hpp).
constexpr long long kMaxRelativeScale = 256;

// Returns the largest |digit| of plane `plane` of V = K mu for the activations
// of `bits` bits (V <= 721890 for MF16-A, 2730 for MF8-A).
MF_HOST_DEVICE constexpr int MaxDigit(int bits, int plane) {
  return bits == 16 ? (plane < 2 ? 127 : 44) : (plane == 0 ? 127 : 21);
}

// Returns the number of planes, from the first, that a sum T d_0 + 2^7 T d_1 +
// ... of a chunk of 32 elements holds in 32 bits: the weights have at most
// `k_max` as lattice integers and the blocks of weights at most `t_max` as T.
MF_HOST_DEVICE constexpr int GroupPlanes(int bits, long long k_max,
                                         long long t_max) {
  const int planes = bits == 16 ? 3 : 2;
  for (int group = planes; group > 1; --group) {
    long long digits = 0;
    for (int p = 0; p < group; ++p) {
      digits += static_cast<long long>(MaxDigit(bits, p)) << (kPlaneBits * p);
    }
    if (32 * k_max * t_max * digits < (1LL << 31)) return group;
  }
  return 1;
}

// Returns the first plane of the group of `plane`, groups of `group` planes.
MF_HOST_DEVICE constexpr int GroupFirst(int plane, int group) {
  return plane / group * group;
}

// Returns whether `plane` is the last of its group, of `planes` in all.
MF_HOST_DEVICE constexpr bool GroupEnds(int plane, int group, int planes) {
  return (plane + 1) % group == 0 || plane == planes - 1;
}

// Returns whether the product of T and a dot product d_p of a plane is a 16-bit
// multiply: |d_p| <= 32 k_max 127 fits int16 and T fits uint16.
MF_HOST_DEVICE constexpr bool NarrowProducts(long long k_max, long long t_max) {
  return 32 * k_max * 127 < 32768 && t_max < 65536;
}

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_FORMATS_ACT_CUH_
