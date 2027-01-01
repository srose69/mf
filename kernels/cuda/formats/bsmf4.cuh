// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// BSMF4 weights (formats/bsmf4.hpp). The lattice integers are at most 8, so
// the dot product of a plane with a block of 32 is at most 32 8 127 and the
// weighting is a 16-bit multiply (act.cuh: NarrowProducts) with T below 2^16.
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
  static constexpr long long kKmax = 8;
};

}  // namespace mf::cuda::kernels
#endif  // MF_KERNELS_CUDA_FORMATS_BSMF4_CUH_
