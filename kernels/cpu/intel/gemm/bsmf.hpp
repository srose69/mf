// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The BSMF weights as the driver of the Intel GEMM (gemm/gemm.hpp) reads them:
// BsmfWeights<kWidth, kBlock, kQ> is the policy that decodes the panels of a
// work item (the T vectors of the blocks first, then the chunks by
// WeightFormat::DecodeChunk), prefetches the K blocks of the elements and of
// the relative codes, and writes the outputs with the row scales Q of the row
// codes. The members are those the driver and the kernels (math/kernel.hpp)
// ask of a weights policy:
//   View, kWide, kLargeLattice, kBlockSize, kPlanes   the types and constants,
//   kScaleWords    the int32 words of the T panel of a vector of rows,
//   view()         the weights,
//   Perm()         the element at each position of a decoded chunk,
//   Decode()       the panels and the T panels of the rows of an item,
//   Prefetch()     the K block of the elements and the relative codes,
//   Emit()         the outputs of a work item.
#ifndef MF_KERNELS_CPU_INTEL_GEMM_BSMF_HPP_
#define MF_KERNELS_CPU_INTEL_GEMM_BSMF_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "kernels/cpu/intel/common/row.hpp"
#include "kernels/cpu/intel/common/tiling.hpp"
#include "kernels/cpu/intel/common/ttab.hpp"
#include "kernels/cpu/intel/formats/bsmf.hpp"
#include "kernels/cpu/intel/formats/mf.hpp"
#include "kernels/cpu/intel/formats/mf16.hpp"
#include "kernels/cpu/intel/formats/mf16a.hpp"
#include "kernels/cpu/intel/gemm/prefetch.hpp"
#include "kernels/cpu/intel/math/pack.hpp"
#include "mf/formats/bsmf.hpp"
#include "mf/out.hpp"

namespace mf::intel {

template <int kWidth, int kBlock, bool kQ>
class BsmfWeights {
 public:
  using View = BsmfView;
  using Format = WeightFormat<kWidth, kQ>;
  static constexpr bool kWide = Format::kWide;
  static constexpr bool kLargeLattice = Format::kLargeLattice;
  static constexpr int kBlockSize = kBlock;
  static constexpr int kPlanes = 1;
  static constexpr size_t kScaleWords = ScalePanelWords(ChunkBlocks(kBlock));

  // Prepares the tables of the weights `view` (the T of the relative codes, the
  // lattice of profile Q); the view must outlive the policy.
  explicit BsmfWeights(const BsmfView& view)
      : view_(view), ttab_(view.T, !kWide), tables_(MakeTables(view.lattice)) {}

  static const uint8_t* Perm() { return Format::Perm(); }

  // Returns the weights the policy was made for.
  [[nodiscard]] const BsmfView& view() const { return view_; }

  // Decodes the weights of the K range `k` of the rows of the item into the
  // panels `panels` and the T panels `scales`, a vector of eight rows at a
  // time. The rows past the end of the weights are the zero rows that pad the
  // last group; their sums are not used.
  void Decode(const WorkItem& item, const KRange& k, int32_t* panels,
              int32_t* scales) const {
    constexpr size_t kBlocks = ChunkBlocks(kBlock);
    for (size_t rv = 0; rv < item.RowVectors(); ++rv) {
      const RowVector rows = MakeRowVector(view_, item.row0 + rv * kVectorRows);
      int32_t* vector_scales = scales + rv * kScaleWords;
      int32_t* panel = panels + rv * PanelWords(kPlanes);
      BuildScales<kBlock>(ttab_, rows, k, vector_scales);
      for (size_t c = 0; c < k.chunks; ++c) {
        Format::template DecodeChunk<kBlock>(
            rows.Chunk(k.chunk0 + c), vector_scales + c * kBlocks * kVectorRows,
            tables_, panel + c * kChunkPairs * kVectorRows);
      }
    }
  }

  // Prefetches the K block that starts at element `q` for the group of 32 rows
  // that holds the row `row0`: the elements and the relative codes, each one
  // contiguous span of the group (layout kDword).
  template <int kLocality>
  static void Prefetch(const BsmfView& a, size_t row0, size_t q) {
    const BsmfGeometry& g = a.geometry;
    const size_t group = row0 / kGroupRows;
    const size_t chunk0 = q / kChunk;
    const size_t chunks = std::min(kBlockChunks, g.chunks - chunk0);
    PrefetchElements<kLocality>(a.elem, g, row0, q);
    const size_t unit0 = g.b == 32 ? chunk0 / 2 : chunk0;
    const size_t unit1 =
        g.b == 32 ? (chunk0 + chunks + 1) / 2 : chunk0 + chunks;
    const size_t unit_bytes = kGroupRows * g.rel_unit_bytes;
    PrefetchSpan<kLocality>(
        a.relcode + (group * g.rel_units + unit0) * unit_bytes,
        (unit1 - unit0) * unit_bytes);
  }

  // Writes the outputs of the work item: MF16-A codes and scale bytes, or
  // static MF16 codes; `tokens` is the number of tokens of the product.
  void Emit(const Out& out, size_t tokens, const WorkItem& item,
            const TileSums& sums) const {
    const RowCodeScales row_scales = {view_.rowcode};
    if (out.scale != nullptr) {
      EmitMf16a(out, row_scales, view_.rows, tokens, item, sums);
    } else {
      EmitMf16(out, row_scales, tokens, item, sums);
    }
  }

 private:
  // NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members)
  const BsmfView& view_;
  TTab ttab_;
  LatticeTables tables_;
};

}  // namespace mf::intel

#endif  // MF_KERNELS_CPU_INTEL_GEMM_BSMF_HPP_
