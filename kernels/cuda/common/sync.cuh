// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// Synchronization between the warps of a CTA through counters in shared
// memory.
#ifndef MF_KERNELS_CUDA_COMMON_SYNC_CUH_
#define MF_KERNELS_CUDA_COMMON_SYNC_CUH_

#include "kernels/cuda/common/portability.cuh"

namespace mf::cuda::kernels {

// Waits until `*p` >= `value`. A broken protocol would wait forever, so after
// 2^33 SM cycles the kernel traps and the launch fails with an error instead
// of hanging.
MF_DEVICE void WaitAtLeast(const volatile int* p, int value) {
  if (*p >= value) return;
  const long long start = clock64();
  while (*p < value) {
    if (clock64() - start > (1LL << 33)) __trap();
  }
}

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_COMMON_SYNC_CUH_
