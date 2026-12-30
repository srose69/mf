// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The software prefetch of the weight rows of a work item. The L2 of a core
// holds 2 MB and the rows of an item need a few KB per K block, so the lines
// are in L2 long before the decoder reads them, and the loads never wait for
// the memory. In layout kDword the K block of a group of 32 rows is one
// contiguous span of the elements (and one of the relative codes of BSMF).
//
// The weights policy of the driver (gemm/bsmf.hpp, gemm/mfw.hpp) prefetches
// one K block with `Prefetch<kLocality>(view, row0, q)`, made of the spans of
// this file; PrefetchAhead chooses the blocks.
#ifndef MF_KERNELS_CPU_INTEL_GEMM_PREFETCH_HPP_
#define MF_KERNELS_CPU_INTEL_GEMM_PREFETCH_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "kernels/cpu/intel/common/intrinsics.hpp"
#include "kernels/cpu/intel/common/row.hpp"
#include "kernels/cpu/intel/common/tiling.hpp"

namespace mf::intel {

// The K blocks of the weight rows that are prefetched ahead of the one in
// use.
constexpr size_t kAhead = 4;

// The size of a cache line.
constexpr size_t kCacheLine = 64;

// Prefetches the cache lines of `bytes` bytes at `p` for reading, with the
// locality `kLocality` of PrefetchRead.
template <int kLocality>
inline void PrefetchSpan(const uint8_t* p, size_t bytes) {
  for (size_t offset = 0; offset < bytes; offset += kCacheLine) {
    PrefetchRead<kLocality>(p + offset);
  }
}

// Prefetches the elements of the K block that starts at element `q` for the
// group of 32 rows that holds the row `row0`: one contiguous span of the group
// (layout kDword), `elements` the region of the elements of the tensor of the
// geometry `g` (BsmfGeometry or MfwGeometry).
template <int kLocality, class Geometry>
inline void PrefetchElements(const uint8_t* elements, const Geometry& g,
                             size_t row0, size_t q) {
  const size_t group = row0 / kGroupRows;
  const size_t chunk0 = q / kChunk;
  const size_t chunks = std::min(kBlockChunks, g.chunks - chunk0);
  const size_t bytes = chunks * size_t(g.w) * kDwordStride;
  PrefetchSpan<kLocality>(
      elements + 4 * g.DwordIndex(group * kGroupRows, chunk0, 0), bytes);
}

// Prefetches the K blocks of the group of 32 rows that holds the row `row0`
// that are up to kAhead blocks after the one at element `k0`: only the
// farthest of them except in the first block, where all the ones between are
// fetched too. The next block goes to all cache levels, the farther ones from
// L2 on. `Weights::Prefetch<kLocality>(view, row0, q)` prefetches the block
// that starts at element q.
template <class Weights>
inline void PrefetchAhead(const typename Weights::View& a, size_t row0,
                          size_t k0) {
  for (size_t d = k0 == 0 ? 1 : kAhead; d <= kAhead; ++d) {
    const size_t q = k0 + d * kKBlock;
    if (q >= a.cols) break;
    if (d == 1) {
      Weights::template Prefetch<3>(a, row0, q);
    } else {
      Weights::template Prefetch<2>(a, row0, q);
    }
  }
}

}  // namespace mf::intel

#endif  // MF_KERNELS_CPU_INTEL_GEMM_PREFETCH_HPP_
