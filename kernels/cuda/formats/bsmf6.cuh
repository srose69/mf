// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// BSMF6 weights (formats/bsmf6.hpp). The lattice integers are at most 42, so
// the sums can exceed 16 bits and the weighting takes the 32-bit product.
#ifndef MF_KERNELS_CUDA_FORMATS_BSMF6_CUH_
#define MF_KERNELS_CUDA_FORMATS_BSMF6_CUH_

#include "kernels/cuda/common/portability.cuh"
#include "kernels/cuda/formats/bsmf.cuh"
#include "kernels/cuda/formats/mf6.cuh"
#include "mf/formats/bsmf6.hpp"

namespace mf::cuda::kernels {

template <>
struct WeightFormat<6> {
  static constexpr long long kKmax = 42;
};

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_FORMATS_BSMF6_CUH_
