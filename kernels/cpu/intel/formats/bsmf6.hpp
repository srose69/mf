// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// BSMF6 weights for the Intel kernels: the weighting of the MF6 elements
// (mf6.hpp) by T (WeightFormat<6, kQ>).
//
// Profile U: the relative code is folded into the weights, |a'| <= 10752: a
// block of 32 elements sums to |P| <= 32 10752 255 < 2^27 in an int32 lane
// (MF16-A: 10752 187 per element).
//
// Profile Q: the lattice integers go up to 1440, so K T does not fit 16 bits:
// the weights are the raw lattice integers and the sums of the sub-blocks are
// weighted by T by the arithmetic, as for MF8 (bsmf8.hpp).
#ifndef MF_KERNELS_CPU_INTEL_FORMATS_BSMF6_HPP_
#define MF_KERNELS_CPU_INTEL_FORMATS_BSMF6_HPP_

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

#include "kernels/cpu/intel/common/intrinsics.hpp"
#include "kernels/cpu/intel/common/row.hpp"
#include "kernels/cpu/intel/common/tiling.hpp"
#include "kernels/cpu/intel/formats/bsmf.hpp"
#include "kernels/cpu/intel/formats/mf.hpp"
#include "kernels/cpu/intel/formats/mf6.hpp"
#include "mf/formats/bsmf6.hpp"

namespace mf::intel {

template <bool kQ>
struct WeightFormat<6, kQ> {
  static constexpr bool kWide = kQ;
  static constexpr bool kLargeLattice = kQ;
  using Weights = Elem<6, ProfileOf<kQ>>;

  // Stores the pair vectors of each group: times the T vector of its block
  // (vpmullw) for folded weights, as they are for wide ones.
  template <int kBlock>
  static void DecodeChunk(const uint8_t* chunk, const int32_t* scales,
                          const LatticeTables& tables, int32_t* panel) {
    Weights::Load(
        chunk, tables, [&](int first, int element, const __m256i(&pairs)[2]) {
          int32_t* out = panel + static_cast<size_t>(first) * kVectorRows;
          if constexpr (kWide) {
            StoreAligned(out, pairs[0]);
            StoreAligned(out + kVectorRows, pairs[1]);
          } else {
            const __m256i scale = Load(
                scales + (static_cast<size_t>(element) / kBlock) * kVectorRows);
            StoreAligned(out, _mm256_mullo_epi16(pairs[0], scale));
            StoreAligned(out + kVectorRows,
                         _mm256_mullo_epi16(pairs[1], scale));
          }
        });
  }

  static const uint8_t* Perm() { return Weights::Perm(); }
};

}  // namespace mf::intel

#endif  // MF_KERNELS_CPU_INTEL_FORMATS_BSMF6_HPP_
