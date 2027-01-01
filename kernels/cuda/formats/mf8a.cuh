// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// MF8-A activations (formats/mf8a.hpp). The codes are MF8 (mf8.cuh); a block of
// 32 has the scale byte 8 x + (mu - 8), the scale mu 2^x with mu = 8 .. 15 and
// x = 0 .. 15. The kernels read them as two int8 planes of V = K mu (act.cuh):
// V <= 2730 = v0 + 2^7 v1.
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

  // Adds `sum` 2^(x + shift) to `acc` for the exponent x of the scale byte
  // `scale_byte`: `sum` is a weighted sum of the planes of a block that start
  // at the plane whose weight is 2^shift. An Acc64 or, where the sum of a row
  // can exceed 63 bits (MF16 weights), an Acc96.
  template <class Accumulator>
  MF_DEVICE static void Fold(Accumulator& acc, int sum, uint32_t scale_byte,
                             int shift) {
    AddShifted(acc, sum,
               ((scale_byte >> 3) & 15) + static_cast<uint32_t>(shift));
  }
};

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_FORMATS_MF8A_CUH_
