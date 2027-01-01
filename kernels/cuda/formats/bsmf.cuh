// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// BSMF weights (formats/bsmf.hpp), block-scaled MF (mf.cuh). A weight is
// K T[kappa] Q[rho]: the element K (Elem<kWidth>), the relative code T of its
// block and the row scale Q.
//
// WeightFormat<kWidth> (bsmf4.cuh, bsmf6.cuh, bsmf8.cuh) has kKmax, the
// largest lattice integer of its elements: it bounds the dot product of a plane
// of the activations with a block, and so how many planes one sum holds and
// whether the weighting by T is a 16-bit multiply (act.cuh).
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

// The weights of profile Q, for every width: the lattice integers go up to
// 1440 (T d of one plane is below 2^31: 256 32 127 1440).
struct WeightFormatQ {
  static constexpr long long kKmax = 1440;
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

  MF_DEVICE static uint32_t Word(const uint8_t* unit, unsigned /*unused*/) {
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

  MF_DEVICE static uint32_t Word(const uint8_t* unit, unsigned /*unused*/) {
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
