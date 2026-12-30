// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// BSMF weights (formats/bsmf.hpp), block-scaled MF (mf.cuh). A weight is
// K T[kappa] Q[rho]: the element K (Elem<kWidth>), the relative code T of its
// block and the row scale Q.
//
// WeightFormat<kWidth> (bsmf4.cuh, bsmf6.cuh, bsmf8.cuh) has:
//   kWideFold   S mu of an activation block can exceed int32 (MF8) and is
//               formed in 64 bits; otherwise mu is folded into the weight of
//               the blocks of 32.
//   kHalfSums   In a GEMV every half chunk of 16 elements is weighted with
//               T mu and added on its own in 32 bits (MF8).
//   Weight()    returns acc + ta (d0 + 2 d1), where d0 and d1 are the dot
//               products of a block with the two planes of an MF8-A
//               activation and ta the weight T (times mu where folded).
//
// RelativeCodes<kBlock> reads the relative codes (layout of the tensor in
// formats/bsmf.hpp). They are 4-bit nibbles, low nibble first, in units of
// kUnitBytes bytes ordered [group][unit][row]: a unit is a chunk (kBlock = 8,
// 16) or two chunks (kBlock = 32). The data of a group is 32 row strides of
// `relative_stride` bytes.
#ifndef MF_KERNELS_CUDA_FORMATS_BSMF_CUH_
#define MF_KERNELS_CUDA_FORMATS_BSMF_CUH_

#include <cstdint>
#include <type_traits>

#include "kernels/cuda/common/portability.cuh"
#include "kernels/cuda/common/probe.cuh"
#include "kernels/cuda/formats/elements.cuh"

namespace mf::cuda::kernels {

template <int kWidth>
struct WeightFormat;

// The weighting of profile Q, for every width: the lattice integers go up to
// 1440, so T mu d does not fit 32 bits and mu is applied apart (a wide fold).
struct WeightFormatQ {
  static constexpr bool kWideFold = true;
  static constexpr bool kHalfSums = false;

  MF_DEVICE static int Weight(int acc, int d0, int d1, int ta) {
    return acc + (d0 + (d1 << 1)) * ta;
  }
};

// Returns the weighting of the width `kWidth` in profile U, or of profile Q.
template <int kWidth, bool kQ>
using WeightOf = std::conditional_t<kQ, WeightFormatQ, WeightFormat<kWidth>>;

template <int kBlock>
struct RelativeCodes;

// Returns the relative codes of the 32 / kBlock blocks of a chunk, block j in
// the bits 4 j .. 4 j + 3: four blocks are two bytes, two blocks one byte, one
// block a nibble.
template <>
struct RelativeCodes<8> {
  static constexpr unsigned kUnitBytes = 2;

  // Returns the byte offset of the unit of chunk `chunk` of row `row`.
  MF_DEVICE static unsigned Offset(unsigned relative_stride, unsigned row,
                                   unsigned chunk) {
    return (row & ~(kGroupRows - 1)) * relative_stride +
           chunk * (kGroupRows * kUnitBytes) + (row % kGroupRows) * kUnitBytes;
  }

  MF_DEVICE static uint32_t Word(const uint8_t* unit, unsigned) {
    return LoadHalfWord(unit);
  }
};

template <>
struct RelativeCodes<16> {
  static constexpr unsigned kUnitBytes = 1;

  MF_DEVICE static unsigned Offset(unsigned relative_stride, unsigned row,
                                   unsigned chunk) {
    return (row & ~(kGroupRows - 1)) * relative_stride +
           chunk * (kGroupRows * kUnitBytes) + (row % kGroupRows) * kUnitBytes;
  }

  MF_DEVICE static uint32_t Word(const uint8_t* unit, unsigned) {
    return LoadByte(unit);
  }
};

template <>
struct RelativeCodes<32> {
  static constexpr unsigned kUnitBytes = 1;

  MF_DEVICE static unsigned Offset(unsigned relative_stride, unsigned row,
                                   unsigned chunk) {
    return (row & ~(kGroupRows - 1)) * relative_stride +
           (chunk >> 1) * (kGroupRows * kUnitBytes) +
           (row % kGroupRows) * kUnitBytes;
  }

  MF_DEVICE static uint32_t Word(const uint8_t* unit, unsigned chunk) {
    return (LoadByte(unit) >> ((chunk & 1) * 4)) & 15;
  }
};

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_FORMATS_BSMF_CUH_
