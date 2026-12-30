// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// BSMF6 weights (formats/bsmf6.hpp). The sums can exceed 16 bits, so the
// weighting takes the 32-bit product.
#ifndef MF_KERNELS_CUDA_FORMATS_BSMF6_CUH_
#define MF_KERNELS_CUDA_FORMATS_BSMF6_CUH_

#include "kernels/cuda/common/portability.cuh"
#include "kernels/cuda/formats/bsmf.cuh"
#include "kernels/cuda/formats/mf6.cuh"
#include "mf/formats/bsmf6.hpp"

namespace mf::cuda::kernels {

template <>
struct WeightFormat<6> {
  static constexpr bool kWideFold = false;
  static constexpr bool kHalfSums = false;

  MF_DEVICE static int Weight(int acc, int d0, int d1, int ta) {
    return acc + (d0 + (d1 << 1)) * ta;
  }
};

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_FORMATS_BSMF6_CUH_
