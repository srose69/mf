// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// BSMF4 weights (formats/bsmf4.hpp). The weighting takes one 16-bit
// multiply-add per plane: |d0| <= 32 8 127, |d1| <= 32 8 91, and T and 2 T
// are below 2^16.
#ifndef MF_KERNELS_CUDA_FORMATS_BSMF4_CUH_
#define MF_KERNELS_CUDA_FORMATS_BSMF4_CUH_

#include <cstdint>

#include "kernels/cuda/common/portability.cuh"
#include "kernels/cuda/formats/bsmf.cuh"
#include "kernels/cuda/formats/mf4.cuh"
#include "mf/formats/bsmf4.hpp"

namespace mf::cuda::kernels {

template <>
struct WeightFormat<4> {
  static constexpr bool kWideFold = false;
  static constexpr bool kHalfSums = false;

  MF_DEVICE static int Weight(int acc, int d0, int d1, int ta) {
#ifdef MF_MUTATE_D16
    // A test build: the plane sums are merged before the 16-bit product,
    // which violates the bound, so the tests must fail.
    return acc + static_cast<int>(static_cast<int16_t>(d0 + (d1 << 1))) *
                     static_cast<int>(static_cast<uint16_t>(ta));
#else
    return acc +
           static_cast<int>(static_cast<int16_t>(d0)) *
               static_cast<int>(static_cast<uint16_t>(ta)) +
           static_cast<int>(static_cast<int16_t>(d1)) *
               static_cast<int>(static_cast<uint16_t>(ta << 1));
#endif
  }
};

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_FORMATS_BSMF4_CUH_
