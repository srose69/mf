// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The region of the elements of the weight tensors in layout kLane
// (formats/elements.hpp), shared by BSMF (bsmf.cuh) and the MF weights
// (mfw.cuh): groups of 32 rows, chunks of 32 elements, a chunk of a row is
// 4 kWidth consecutive bytes, the chunks of a group 32 rows apart.
#ifndef MF_KERNELS_CUDA_FORMATS_ELEMENTS_CUH_
#define MF_KERNELS_CUDA_FORMATS_ELEMENTS_CUH_

#include "kernels/cuda/common/portability.cuh"

namespace mf::cuda::kernels {

constexpr unsigned kGroupRows = 32;  // Rows of a group of the weights.

// Returns the byte offset of the elements of chunk `chunk` of row `row` in the
// elements of the weights, `element_stride` the bytes of the elements of one
// row (all chunks).
template <int kWidth>
MF_DEVICE unsigned ElementOffset(unsigned element_stride, unsigned row,
                                 unsigned chunk) {
  return (row & ~(kGroupRows - 1)) * element_stride +
         chunk * (kGroupRows * 4 * kWidth) + (row % kGroupRows) * 4 * kWidth;
}

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_FORMATS_ELEMENTS_CUH_
