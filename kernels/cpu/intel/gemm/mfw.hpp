// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The MF weights without blocks as the driver of the Intel GEMM
// (gemm/gemm.hpp) reads them: MfwWeights<kWidth, kQ> is the policy of
// gemm/bsmf.hpp for a tensor with no relative codes, no row codes and no T: it
// decodes the panels of a work item (the chunks by MfwFormat::DecodeChunk),
// prefetches the K blocks of the elements, and writes the outputs with the row
// scale 1 (the exponent of the tensor is in Out::E, MfwScales).
#ifndef MF_KERNELS_CPU_INTEL_GEMM_MFW_HPP_
#define MF_KERNELS_CPU_INTEL_GEMM_MFW_HPP_

#include <cstddef>
#include <cstdint>

#include "kernels/cpu/intel/common/row.hpp"
#include "kernels/cpu/intel/common/tiling.hpp"
#include "kernels/cpu/intel/formats/mf.hpp"
#include "kernels/cpu/intel/formats/mf16.hpp"
#include "kernels/cpu/intel/formats/mf16a.hpp"
#include "kernels/cpu/intel/formats/mfw.hpp"
#include "kernels/cpu/intel/gemm/prefetch.hpp"
#include "mf/formats/mfw.hpp"
#include "mf/out.hpp"

namespace mf::intel {

template <int kWidth, bool kQ>
class MfwWeights {
 public:
  using View = MfwView;
  using Format = MfwFormat<kWidth, kQ>;
  static constexpr bool kWide = false;
  static constexpr bool kLargeLattice = false;
  static constexpr int kBlockSize = 32;
  static constexpr int kPlanes = Format::kPlanes;
  static constexpr size_t kScaleWords = 0;

  // Prepares the tables of the lattice of the weights `view`; the view must
  // outlive the policy.
  explicit MfwWeights(const MfwView& view)
      : view_(view), tables_(MakeTables(view.lattice)) {}

  static const uint8_t* Perm() { return Format::Perm(); }

  // Returns the weights the policy was made for.
  [[nodiscard]] const MfwView& view() const { return view_; }

  // Decodes the weights of the K range `k` of the rows of the item into the
  // panels `panels`, a vector of eight rows at a time (`scales` is not used).
  // The rows past the end of the weights are the zero rows that pad the last
  // group; their sums are not used.
  void Decode(const WorkItem& item, const KRange& k, int32_t* panels,
              int32_t* /*scales*/) const {
    for (size_t rv = 0; rv < item.RowVectors(); ++rv) {
      const ElementRows rows = MakeElementRows(view_.elem, view_.geometry,
                                               item.row0 + rv * kVectorRows);
      int32_t* panel = panels + rv * PanelWords(kPlanes);
      for (size_t c = 0; c < k.chunks; ++c) {
        Format::DecodeChunk(rows.Chunk(k.chunk0 + c), tables_,
                            panel + c * kChunkPairs * kVectorRows *
                                        static_cast<size_t>(kPlanes));
      }
    }
  }

  // Prefetches the K block that starts at element `q` for the group of 32 rows
  // that holds the row `row0`: one contiguous span of the elements of the group
  // (layout kDword).
  template <int kLocality>
  static void Prefetch(const MfwView& a, size_t row0, size_t q) {
    PrefetchElements<kLocality>(a.elem, a.geometry, row0, q);
  }

  // Writes the outputs of the work item: MF16-A codes and scale bytes, or
  // static MF16 codes; `tokens` is the number of tokens of the product.
  void Emit(const Out& out, size_t tokens, const WorkItem& item,
            const TileSums& sums) const {
    if (out.scale != nullptr) {
      EmitMf16a(out, UnitRowScales{}, view_.rows, tokens, item, sums);
    } else {
      EmitMf16(out, UnitRowScales{}, tokens, item, sums);
    }
  }

 private:
  // NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members)
  const MfwView& view_;
  LatticeTables tables_;
};

}  // namespace mf::intel

#endif  // MF_KERNELS_CPU_INTEL_GEMM_MFW_HPP_
