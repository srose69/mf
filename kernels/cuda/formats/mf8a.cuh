// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// MF8-A activations (formats/mf8a.hpp). The codes are MF8 (mf8.cuh), held as
// two int8 planes K_x = x0 + 2 x1. A block of 32 has the scale byte
// 8 x + (mu - 8), the scale mu 2^x with mu = 8 .. 15 and x = 0 .. 15. The
// weighted sum S of the block is multiplied by mu and shifted by x into a
// double word.
#ifndef MF_KERNELS_CUDA_FORMATS_MF8A_CUH_
#define MF_KERNELS_CUDA_FORMATS_MF8A_CUH_

#include <cstdint>

#include "kernels/cuda/common/portability.cuh"
#include "kernels/cuda/common/wide.cuh"
#include "kernels/cuda/formats/act.cuh"

namespace mf::cuda::kernels {

template <>
struct ActFormat<8> {
  using Accumulator = Acc64;
  static constexpr int kPlanes = 2;
  static constexpr int kPasses = 1;

  // Adds the weighted sum `sum` of a block with the scale byte `scale_byte`
  // to `acc`, an Acc64 or, where the sum of a row can exceed 63 bits (MF16
  // weights), an Acc96. With kMuFolded (blocks of 32 weights of MF4 and MF6)
  // `sum` is already multiplied by mu through the weights; MF8 forms S mu in
  // 64 bits.
  template <bool kWideFold, bool kMuFolded, class Accumulator>
  MF_DEVICE static void Fold(Accumulator& acc, int sum, uint32_t scale_byte,
                             int) {
    const int mu = 8 + static_cast<int>(scale_byte & 7);
    const uint32_t shift = (scale_byte >> 3) & 15;
    if constexpr (kWideFold) {
      AddProductShifted(acc, sum, mu, shift);
    } else {
      AddShifted(acc, kMuFolded ? sum : sum * mu, shift);
    }
  }

  // Adds the sums of a half chunk whose weights already carry mu.
  MF_DEVICE static void FoldPremultiplied(Acc64& acc, const int (&sums)[1],
                                          uint32_t scale_byte) {
    AddShifted(acc, sums[0], (scale_byte >> 3) & 15);
  }
};

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_FORMATS_MF8A_CUH_
