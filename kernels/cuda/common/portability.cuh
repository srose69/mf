// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The portability header of the CUDA kernels: wrappers of the nonstandard
// extensions (the style guide allows them only here and in the files of the
// instruction wrappers: ptx.cuh, wide.cuh, limbs.cuh).
#ifndef MF_KERNELS_CUDA_COMMON_PORTABILITY_CUH_
#define MF_KERNELS_CUDA_COMMON_PORTABILITY_CUH_

// A device function that is always inlined into its caller.
#define MF_DEVICE __device__ __forceinline__

// A constexpr function that is also called from device code.
#define MF_HOST_DEVICE __host__ __device__

// Loop unrolling: fully, or not at all (one copy of the body).
#define MF_UNROLL _Pragma("unroll")
#define MF_NO_UNROLL _Pragma("unroll 1")

#endif  // MF_KERNELS_CUDA_COMMON_PORTABILITY_CUH_
