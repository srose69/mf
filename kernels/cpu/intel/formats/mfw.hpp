// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The MF weights without blocks (mf/formats/mfw.hpp) as the Intel kernels read
// them: a weight is K 2^e, the lattice integer K of its code (Elem<kWidth,
// Profile>, mf.hpp) and the exponent of the tensor, which the output scale
// takes (MfwScales). There is no relative code T, no row scale q and no float,
// so the weighting of BSMF (bsmf.hpp) is the identity: the panel of a chunk
// holds the lattice integers as they are, and the sums of a chunk are weighted
// by the multiplier mu 2^xi of the activation block alone (math/dot.hpp).
//
// A chunk of eight rows (32 elements each) is decoded at once, in the lanes of
// the rows, from the dword vectors of the tensor (common/row.hpp), into the
// panel of the chunk (gemm/mfw.hpp): the 16 pairs of elements, each of
// MfwFormat::kPlanes int16 vectors, the pair i at the vectors kPlanes i on. The
// widths 4, 6 and 8 have one plane, the lattice integer itself; MF16 has two,
// K = 256 hi + lo.
//
// The bounds of the int32 lanes and of the int64 sums are those of the pair
// products of math/dot.hpp for the weights of this file: the plane products of
// a chunk are below 2^31 by a wide margin (32 elements of at most 512 255,
// 1440 255 or 127 255), no T multiplies them, and the sums of a work item are
// 64-bit for the widths 4, 6 and 8 against MF8-A, 128-bit otherwise.
//
// The tensors are in layout kDword (mf/formats/elements.hpp), profile U or Q.
#ifndef MF_KERNELS_CPU_INTEL_FORMATS_MFW_HPP_
#define MF_KERNELS_CPU_INTEL_FORMATS_MFW_HPP_

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

#include "kernels/cpu/intel/common/intrinsics.hpp"
#include "kernels/cpu/intel/common/tiling.hpp"
#include "kernels/cpu/intel/formats/mf.hpp"

namespace mf::intel {

// The row scale of an MF weight tensor: 1 for every row.
struct UnitRowScales {
  [[nodiscard]] uint64_t operator()(size_t /*row*/) const { return 1; }
};

// The weight format of width `kWidth` (4, 6, 8 or 16) and profile Q (`kQ`) or U
// with the members
//   static constexpr int kPlanes;
//     the int16 planes of a weight (Elem::kPlanes);
//   static void DecodeChunk(const uint8_t* chunk, const LatticeTables& tables,
//                           int32_t* panel);
//     decodes the chunk of eight rows at `chunk` (dword 0 of the chunk,
//     ElementRows::Chunk) into the 16 kPlanes vectors of the panel at `panel`;
//     `tables` are the tables of the lattice of the tensor (MakeTables), read
//     by the decoders of profile Q;
//   static const uint8_t* Perm();
//     the element at each position of a decoded chunk.
template <int kWidth, bool kQ>
struct MfwFormat {
  using Weights = Elem<kWidth, ProfileOf<kQ>>;
  static constexpr int kPlanes = Weights::kPlanes;

  // Stores the vectors of each group as they are: the weights carry no scale.
  static void DecodeChunk(const uint8_t* chunk, const LatticeTables& tables,
                          int32_t* panel) {
    Weights::Load(chunk, tables,
                  [&](int first, int /*element*/,
                      const __m256i(&vectors)[Weights::kGroup]) {
#pragma GCC unroll 4
                    for (int i = 0; i < Weights::kGroup; ++i) {
                      StoreAligned(
                          panel + static_cast<size_t>(first + i) * kVectorRows,
                          vectors[i]);
                    }
                  });
  }

  static const uint8_t* Perm() { return Weights::Perm(); }
};

}  // namespace mf::intel

#endif  // MF_KERNELS_CPU_INTEL_FORMATS_MFW_HPP_
