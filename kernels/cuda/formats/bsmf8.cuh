// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// BSMF8 weights (formats/bsmf8.hpp). Two weight planes, one call of the
// weighting per plane with T and 2 T: |d| <= 32 127 182 per plane.
#ifndef MF_KERNELS_CUDA_FORMATS_BSMF8_CUH_
#define MF_KERNELS_CUDA_FORMATS_BSMF8_CUH_

#include "kernels/cuda/common/portability.cuh"
#include "kernels/cuda/formats/bsmf.cuh"
#include "kernels/cuda/formats/mf8.cuh"
#include "mf/formats/bsmf8.hpp"

namespace mf::cuda::kernels {

template <>
struct WeightFormat<8> {
  static constexpr bool kWideFold = true;
  static constexpr bool kHalfSums = true;

  MF_DEVICE static int Weight(int acc, int d0, int d1, int ta) {
    return acc + (d0 + (d1 << 1)) * ta;
  }
};

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_FORMATS_BSMF8_CUH_
