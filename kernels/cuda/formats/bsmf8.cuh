// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// BSMF8 weights (formats/bsmf8.hpp). Two weight planes, K = w0 + 2 w1: the dot
// product of a block with a plane of the activations is |d| <= 32 182 127.
#ifndef MF_KERNELS_CUDA_FORMATS_BSMF8_CUH_
#define MF_KERNELS_CUDA_FORMATS_BSMF8_CUH_

#include "kernels/cuda/common/portability.cuh"
#include "kernels/cuda/formats/bsmf.cuh"
#include "kernels/cuda/formats/mf8.cuh"
#include "mf/formats/bsmf8.hpp"

namespace mf::cuda::kernels {

template <>
struct WeightFormat<8> {
  static constexpr long long kKmax = 182;
};

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_FORMATS_BSMF8_CUH_
