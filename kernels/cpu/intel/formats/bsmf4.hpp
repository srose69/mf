// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// BSMF4 weights for the Intel kernels: the weighting of the MF4 elements
// (mf4.hpp) by T (WeightFormat<4, kQ>). The relative code is folded into the
// weights: |a'| <= 32 T <= 32512 in profile Q (K <= 127), <= 2048 in profile U,
// so a block of 32 elements sums to |P| <= 32 32512 255 < 2^28 in an int32 lane
// (MF16-A: 32512 187 per element).
#ifndef MF_KERNELS_CPU_INTEL_FORMATS_BSMF4_HPP_
#define MF_KERNELS_CPU_INTEL_FORMATS_BSMF4_HPP_

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

#include "kernels/cpu/intel/common/intrinsics.hpp"
#include "kernels/cpu/intel/common/row.hpp"
#include "kernels/cpu/intel/common/tiling.hpp"
#include "kernels/cpu/intel/formats/bsmf.hpp"
#include "kernels/cpu/intel/formats/mf.hpp"
#include "kernels/cpu/intel/formats/mf4.hpp"
#include "mf/formats/bsmf4.hpp"

namespace mf::intel {

template <bool kQ>
struct WeightFormat<4, kQ> {
  static constexpr bool kWide = false;
  static constexpr bool kLargeLattice = false;
  using Weights = Elem<4, ProfileOf<kQ>>;

  // Stores the pair vectors of each group times the T vector of its block:
  // vpmullw multiplies the int16 K by T.
  template <int kBlock>
  static void DecodeChunk(const uint8_t* chunk, const int32_t* scales,
                          const LatticeTables& tables, int32_t* panel) {
    Weights::Load(
        chunk, tables, [&](int first, int element, const __m256i(&pairs)[4]) {
          const __m256i scale = Load(
              scales + (static_cast<size_t>(element) / kBlock) * kVectorRows);
#pragma GCC unroll 4
          for (int i = 0; i < 4; ++i) {
            StoreAligned(panel + static_cast<size_t>(first + i) * kVectorRows,
                         _mm256_mullo_epi16(pairs[i], scale));
          }
        });
  }

  static const uint8_t* Perm() { return Weights::Perm(); }
};

}  // namespace mf::intel

#endif  // MF_KERNELS_CPU_INTEL_FORMATS_BSMF4_HPP_
