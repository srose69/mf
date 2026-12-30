// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// Vector loads of consecutive 32-bit words, from global memory through the
// read-only cache and from shared memory. The words are loaded as 16-byte
// vectors (a multiple of 4 words, 16-byte aligned address) or as one 8-byte
// vector (2 words, 8-byte aligned address).
#ifndef MF_KERNELS_CUDA_COMMON_LOAD_CUH_
#define MF_KERNELS_CUDA_COMMON_LOAD_CUH_

#include <cstdint>

#include "kernels/cuda/common/portability.cuh"
#include "kernels/cuda/common/probe.cuh"

namespace mf::cuda::kernels {

// Loads `kWords` words at `p` from global memory into `out`.
template <int kWords>
MF_DEVICE void LoadGlobalWords(const void* p, uint32_t (&out)[kWords]) {
  static_assert(kWords == 2 || kWords % 4 == 0, "2 or 4k words");
  ProbeCountLoad(4 * kWords);
#ifdef MF_PROBE_NO_MEMORY
  MF_UNROLL
  for (int i = 0; i < kWords; ++i) out[i] = ProbeWord(p, i);
#else
  if constexpr (kWords == 2) {
    const uint2 v = __ldg(reinterpret_cast<const uint2*>(p));
    out[0] = v.x;
    out[1] = v.y;
  } else {
    MF_UNROLL
    for (int h = 0; h < kWords / 4; ++h) {
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(p) + h);
      out[4 * h] = v.x;
      out[4 * h + 1] = v.y;
      out[4 * h + 2] = v.z;
      out[4 * h + 3] = v.w;
    }
  }
#endif
}

// Loads `kWords` words at `p` from shared memory into `out`.
template <int kWords>
MF_DEVICE void LoadSharedWords(const void* p, uint32_t (&out)[kWords]) {
  static_assert(kWords == 2 || kWords % 4 == 0, "2 or 4k words");
  if constexpr (kWords == 2) {
    const uint2 v = *reinterpret_cast<const uint2*>(p);
    out[0] = v.x;
    out[1] = v.y;
  } else {
    MF_UNROLL
    for (int h = 0; h < kWords / 4; ++h) {
      const uint4 v = reinterpret_cast<const uint4*>(p)[h];
      out[4 * h] = v.x;
      out[4 * h + 1] = v.y;
      out[4 * h + 2] = v.z;
      out[4 * h + 3] = v.w;
    }
  }
}

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_COMMON_LOAD_CUH_
