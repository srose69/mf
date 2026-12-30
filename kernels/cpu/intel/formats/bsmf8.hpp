// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// BSMF8 weights for the Intel kernels: the MF8 elements (mf8.hpp) as the raw
// lattice integers (WeightFormat<8, kQ>), which do not fit the 16 bits of
// DotPairs together with T (182 256): the arithmetic sums the sub-blocks of a
// block of weights (|d| <= 32 182 255) and weights the sums by T in int32
// lanes, |T d| < 2^29. In profile Q the lattice integers go up to 1440 and the
// sum of a chunk weighted by T stays below 2^31 for MF8-A activations only
// (1440 = floor(2^31 / (256 32 182))); MF16-A activations sum the halves of a
// chunk apart (math/dot.hpp).
#ifndef MF_KERNELS_CPU_INTEL_FORMATS_BSMF8_HPP_
#define MF_KERNELS_CPU_INTEL_FORMATS_BSMF8_HPP_

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

#include "kernels/cpu/intel/common/intrinsics.hpp"
#include "kernels/cpu/intel/common/row.hpp"
#include "kernels/cpu/intel/common/tiling.hpp"
#include "kernels/cpu/intel/formats/bsmf.hpp"
#include "kernels/cpu/intel/formats/mf.hpp"
#include "kernels/cpu/intel/formats/mf8.hpp"
#include "mf/formats/bsmf8.hpp"

namespace mf::intel {

template <bool kQ>
struct WeightFormat<8, kQ> {
  static constexpr bool kWide = true;
  static constexpr bool kLargeLattice = kQ;
  using Weights = Elem<8, ProfileOf<kQ>>;

  // Stores the pair vectors of each group as they are: the weights carry no T.
  template <int kBlock>
  static void DecodeChunk(const uint8_t* chunk, const int32_t* /*scales*/,
                          const LatticeTables& tables, int32_t* panel) {
    Weights::Load(chunk, tables,
                  [&](int first, int /*element*/, const __m256i(&pairs)[2]) {
                    int32_t* out =
                        panel + static_cast<size_t>(first) * kVectorRows;
                    StoreAligned(out, pairs[0]);
                    StoreAligned(out + kVectorRows, pairs[1]);
                  });
  }

  static const uint8_t* Perm() { return Weights::Perm(); }
};

}  // namespace mf::intel

#endif  // MF_KERNELS_CPU_INTEL_FORMATS_BSMF8_HPP_
