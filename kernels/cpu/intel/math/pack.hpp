// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The weight panels of the tile kernels: the decoded weights of a vector of
// eight rows, and the vectors of T of its blocks.
//
// A panel is row-major pairs, wp[pair][row][2] of int16: one 256-bit vector
// per pair of elements holding the pair of each of the eight rows, one row to
// a 32-bit lane. An activation pair is one 32-bit word, broadcast to all lanes
// (vpbroadcastd from memory); DotPairs then adds both products to the lane of
// its row, so no horizontal sum is needed anywhere, the vector register is
// full, and the weights of a pair are loaded once for all the tokens of a
// tile. The decoders of the formats write the panel straight from the dword
// vectors of the tensor, which have a row to a lane too (common/row.hpp):
// nothing is gathered and nothing is transposed.
//
// The T vectors of a K block are built from the relative codes once, before
// the decoders run: for each chunk and each block of the chunk, one vector
// with T of the block of each of the eight rows, a row to a lane.
#ifndef MF_KERNELS_CPU_INTEL_MATH_PACK_HPP_
#define MF_KERNELS_CPU_INTEL_MATH_PACK_HPP_

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

#include "kernels/cpu/intel/common/intrinsics.hpp"
#include "kernels/cpu/intel/common/row.hpp"
#include "kernels/cpu/intel/common/tiling.hpp"
#include "kernels/cpu/intel/common/ttab.hpp"

namespace mf::intel {

// Returns the relative codes of the eight rows of the unit `unit` as int32
// lanes: the unit of a chunk is a u16 (b = 8) or a byte of two nibbles.
template <int kBlock>
inline __m256i LoadRelativeUnit(const RowVector& rows, size_t unit) {
  const uint8_t* p = rows.Unit(unit);
  if constexpr (kBlock == 8) return _mm256_cvtepu16_epi32(Load128(p));
  return _mm256_cvtepu8_epi32(Load64(p));
}

// Returns the codes of block `block` of the chunk `chunk` from the unit
// `unit` of the chunk (LoadRelativeUnit): the nibble of the block.
template <int kBlock>
inline __m256i BlockCodes(__m256i unit, size_t chunk, size_t block) {
  const int shift = kBlock == 32 ? static_cast<int>(chunk & 1) * 4
                                 : static_cast<int>(block) * 4;
  return _mm256_and_si256(_mm256_srli_epi32(unit, shift),
                          _mm256_set1_epi32(15));
}

// Stores the T vectors of the chunks `k` of the eight `rows` at `scales`:
// chunk c of the range, block s of the chunk, is the vector at
// `scales + (c ChunkBlocks + s) 8` (32-byte aligned).
template <int kBlock>
inline void BuildScales(const TTab& ttab, const RowVector& rows,
                        const KRange& k, int32_t* scales) {
  constexpr size_t kBlocks = ChunkBlocks(kBlock);
  for (size_t c = 0; c < k.chunks; ++c) {
    const size_t chunk = k.chunk0 + c;
    const __m256i unit =
        LoadRelativeUnit<kBlock>(rows, kBlock == 32 ? chunk / 2 : chunk);
    for (size_t s = 0; s < kBlocks; ++s) {
      StoreAligned(scales + (c * kBlocks + s) * kVectorRows,
                   ttab.Lookup(BlockCodes<kBlock>(unit, chunk, s)));
    }
  }
}

}  // namespace mf::intel

#endif  // MF_KERNELS_CPU_INTEL_MATH_PACK_HPP_
