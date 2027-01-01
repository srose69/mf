// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The hooks of the probe builds (helpers/cuda/movementcheck.py), the only
// place where the kernels differ in them. A probe build removes or counts one
// cost:
//   MF_PROBE_NO_MEMORY   the loads from global memory return a hash of their
//                        address: the decoding, the shared memory traffic and
//                        all the arithmetic stay, the memory traffic is gone.
//   MF_PROBE_NO_COMPUTE  the kernels load, decode and stage the operands in
//                        shared memory and stop there: the dot products, the
//                        weighting and the folds are replaced by one xor of
//                        the operands, so that the loads are not dead code.
//   MF_PROBE_COUNT       every load of an operand adds its bytes and one call
//                        (a warp-level request) to counters in shared memory,
//                        which the kernel adds to Args::probe at its end.
// The results of a probe build are wrong or slow; it is never installed.
#ifndef MF_KERNELS_CUDA_COMMON_PROBE_CUH_
#define MF_KERNELS_CUDA_COMMON_PROBE_CUH_

#include <cstddef>
#include <cstdint>

#include "kernels/cuda/common/args.hpp"
#include "kernels/cuda/common/portability.cuh"

namespace mf::cuda::kernels {

#ifdef MF_PROBE_NO_COMPUTE
constexpr bool kProbeNoCompute = true;
#else
constexpr bool kProbeNoCompute = false;
#endif

#ifdef MF_PROBE_COUNT
// Returns the counters of the CTA: the bytes and the calls of its loads.
MF_DEVICE unsigned long long* ProbeShared() {
  __shared__ unsigned long long counts[2];
  return counts;
}

// Counts a load of `bytes` bytes per thread by the active threads of a warp.
MF_DEVICE void ProbeCountLoad(int bytes) {
  const unsigned active = __activemask();
  if ((threadIdx.x & 31) == static_cast<unsigned>(__ffs(active) - 1)) {
    atomicAdd(&ProbeShared()[0],
              static_cast<unsigned long long>(__popc(active)) * bytes);
    atomicAdd(&ProbeShared()[1], 1ull);
  }
}

// Clears the counters at the start of a kernel and adds them to
// Args::probe at its end; every thread of the CTA calls both.
MF_DEVICE void ProbeBegin() {
  if (threadIdx.x < 2) ProbeShared()[threadIdx.x] = 0;
  __syncthreads();
}

MF_DEVICE void ProbeEnd(const Args& args) {
  __syncthreads();
  if (threadIdx.x < 2)
    atomicAdd(args.probe + threadIdx.x, ProbeShared()[threadIdx.x]);
}
#else
MF_DEVICE void ProbeCountLoad(int /*unused*/) {}
MF_DEVICE void ProbeBegin() {}
MF_DEVICE void ProbeEnd(const Args& /*unused*/) {}
#endif

// Returns the synthetic word `index` of the load at `p`.
MF_DEVICE uint32_t ProbeWord(const void* p, int index) {
  const uint32_t address = static_cast<uint32_t>(reinterpret_cast<size_t>(p));
  return (address + 0x9E3779B1u * static_cast<uint32_t>(index)) * 2654435761u;
}

// Returns the byte at `p`.
MF_DEVICE uint32_t LoadByte(const uint8_t* p) {
  ProbeCountLoad(1);
#ifdef MF_PROBE_NO_MEMORY
  return ProbeWord(p, 0) >> 24;
#else
  return *p;
#endif
}

// Returns the byte at `p` through the read-only cache.
MF_DEVICE uint32_t LoadByteReadOnly(const uint8_t* p) {
  ProbeCountLoad(1);
#ifdef MF_PROBE_NO_MEMORY
  return ProbeWord(p, 0) >> 24;
#else
  return __ldg(p);
#endif
}

// Returns the 16-bit value at `p` (2-byte aligned).
MF_DEVICE uint32_t LoadHalfWord(const uint8_t* p) {
  ProbeCountLoad(2);
#ifdef MF_PROBE_NO_MEMORY
  return ProbeWord(p, 0) >> 16;
#else
  return *reinterpret_cast<const uint16_t*>(p);
#endif
}

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_COMMON_PROBE_CUH_
