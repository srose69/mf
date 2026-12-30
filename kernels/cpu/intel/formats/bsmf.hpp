// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The BSMF weights as the Intel kernels read them: block-scaled MF (mf.hpp). A
// weight is K T[kappa] Q[rho]: the element K (Elem<kWidth, Profile>), the
// relative code T of its block and the row scale Q. A chunk of eight rows (32
// elements each) is decoded at once, in the lanes of the rows: the dword
// vectors of the tensor (common/row.hpp) have a row to a lane, and the decoder
// of a width (mf4.hpp, mf6.hpp, mf8.hpp) turns them into the pair vectors of
// the lattice integers, with no gathering and no transposing. The formats of
// this layer (bsmf4.hpp, bsmf6.hpp, bsmf8.hpp, one specialization of
// WeightFormat each) weight them by T and store the panel of the chunk
// (math/pack.hpp), 16 vectors of a pair of int16 per row.
//
// Folded weights (MF4, and MF6 of profile U): the relative code of the block is
// folded into the weights,
//   a'_e = +/-K_e T[kappa(e)]   (|a'| <= 32512 for MF4, <= 10752 for MF6 U),
// so that the sum over the blocks of a chunk, sum_j T_j d_j, is the plain dot
// product sum_e a'_e x_e of int16 vectors with the lattice integers x of the
// activations (DotPairs: pairs of int16 into int32 lanes). T of the block of a
// pair arrives as a vector, int16 in both halves of each lane (TTab).
//
// Wide weights (MF8, and MF6 of profile Q): the weights are the raw lattice
// integers (K T does not fit 16 bits) and the sums of the sub-blocks are
// weighted by T in int32 lanes by the arithmetic (math/dot.hpp).
//
// The 32 elements of a decoded chunk are in a fixed order, the same for both
// operands (Elem::Perm), which does not change the sums. A pair of a panel
// always holds two elements of one block.
//
// The tensors are in layout kDword (mf/formats/bsmf.hpp), profile U or Q.
#ifndef MF_KERNELS_CPU_INTEL_FORMATS_BSMF_HPP_
#define MF_KERNELS_CPU_INTEL_FORMATS_BSMF_HPP_

#include <cstddef>
#include <cstdint>

#include "mf/formats/scale.hpp"

namespace mf::intel {

// The row scale of a BSMF tensor: the lattice Q of the row code of the row.
struct RowCodeScales {
  const uint8_t* codes;

  [[nodiscard]] uint64_t operator()(size_t row) const {
    return static_cast<uint64_t>(kQ.q[codes[row]]);
  }
};

// The weight format of width `kWidth` (4, 6 or 8) and profile Q (`kQ`) or U,
// specialized in bsmf<kWidth>.hpp with the members
//   static constexpr bool kWide;
//     true for the raw lattice integers, false for folded weights;
//   static constexpr bool kLargeLattice;
//     true when the lattice integers go up to 1440 (MF6 and MF8 of profile Q):
//     the sums of a chunk then need more than 32 bits once weighted by T, and
//     the arithmetic splits or widens them (math/dot.hpp);
//   template <int kBlock>
//   static void DecodeChunk(const uint8_t* chunk, const int32_t* scales,
//                           const LatticeTables& tables, int32_t* panel);
//     decodes the chunk of eight rows at `chunk` (dword 0 of the chunk,
//     RowVector::Chunk) into the 16 vectors of the panel at `panel`; `scales`
//     are the T vectors of the blocks of the chunk (BuildScales), which the
//     decoders of folded weights multiply in; `tables` are the tables of the
//     lattice of the tensor (MakeTables), read by the decoders of profile Q;
//   static const uint8_t* Perm();
//     the element at each position of a decoded chunk.
template <int kWidth, bool kQ>
struct WeightFormat;

}  // namespace mf::intel

#endif  // MF_KERNELS_CPU_INTEL_FORMATS_BSMF_HPP_
