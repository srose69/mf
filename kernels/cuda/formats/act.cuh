// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The interface of the activations of a product: ActFormat<kBits> with one
// specialization per width, MF8-A (8, mf8a.cuh) and MF16-A (16, mf16a.cuh).
//
//   Accumulator  the type of the exact sum of an output.
//   kPlanes      the int8 planes of an activation code in device memory.
//   kPasses      the passes over a block of activations, one per group of
//                planes that is weighted apart (MF8-A: both planes are
//                combined, one pass; MF16-A: one pass per plane).
//   Fold()       adds the weighted sum of an activation block with the scale
//                byte `scale_byte` to an accumulator.
#ifndef MF_KERNELS_CUDA_FORMATS_ACT_CUH_
#define MF_KERNELS_CUDA_FORMATS_ACT_CUH_

namespace mf::cuda::kernels {

template <int kBits>
struct ActFormat;

template <int kBits>
using AccumulatorOf = typename ActFormat<kBits>::Accumulator;

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_FORMATS_ACT_CUH_
