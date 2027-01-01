// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The driver of the Intel GEMM: Gemm<Weights, kActWidth> computes Y = X W^T of
// weights of the policy `Weights` (gemm/bsmf.hpp: BSMF of a width, a block and
// a profile; gemm/mfw.hpp: MF weights without blocks) and MF8-A (8) or MF16-A
// (16) activations, exact, rounded once into the output of `Out`. The driver
// cuts the product into work items, runs them on the threads, has the policy
// decode the weights of each K block and calls the tile kernels
// (math/kernel.hpp); it owns no arithmetic of its own and knows nothing of the
// scales of the weights.
//
// Work items. An item is a group of 32 rows (kRowGroup: one scale block of the
// MF16-A output) and a panel of kTokens tokens; the items run in parallel
// (OpenMP, guided schedule). The four panels of a K block (decoded, 8 KB
// each, 16 KB for the weights of two planes) and their T vectors stay in L1
// while the tokens run over them; the activations of the block (2 KB a token
// at MF8-A) are read from L2.
//
// The weights of a K block are decoded in the lanes of their rows, straight
// into the panels (formats/mf*.hpp, bsmf*.hpp, mfw.hpp).
#ifndef MF_KERNELS_CPU_INTEL_GEMM_GEMM_HPP_
#define MF_KERNELS_CPU_INTEL_GEMM_GEMM_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "kernels/cpu/intel/common/aligned.hpp"
#include "kernels/cpu/intel/common/tiling.hpp"
#include "kernels/cpu/intel/gemm/prefetch.hpp"
#include "kernels/cpu/intel/math/acts.hpp"
#include "kernels/cpu/intel/math/kernel.hpp"
#include "mf/formats/mf8a.hpp"
#include "mf/out.hpp"

namespace mf::intel {

// Returns the tokens of a work item for the activation format of width
// `act_width`.
constexpr size_t TokensPerItem(int act_width) {
  return act_width == 8 ? 64 : 48;
}

// Returns the rows of a work item. An item is the 32 rows of a block of the
// MF16-A output; a product of few tokens with a static output takes eight
// rows (one vector): four times as many items, so that the heavy and the light
// cores of the CPU finish together.
inline size_t RowsPerItem(const Out& out, size_t tokens) {
  return (out.scale != nullptr || tokens > 8) ? kRowGroup : kVectorRows;
}

// Returns the vectors of rows that the next kernel call takes: 4, 2 or 1, as
// many as are `left` and as the tile `available` allows.
constexpr int RowVectorStep(size_t left, int available) {
  if (left >= 4 && available >= 4) return 4;
  if (left >= 2 && available >= 2) return 2;
  return 1;
}

// Returns whether the exact sums of a work item of the weights `Weights` and
// the activation width `kActWidth` need 128 bits.
template <class Weights, int kActWidth>
constexpr bool ItemSums128() {
  return Sums128(kActWidth, Weights::kPlanes, Weights::kLargeLattice);
}

// The operands of one GEMM call.
template <class Weights, int kActWidth>
struct GemmOperands {
  // The operands of the caller, for the one call.
  // NOLINTBEGIN(cppcoreguidelines-avoid-const-or-ref-data-members)
  const Weights& weights;
  const PackedActs<kActWidth>& acts;
  const Out& out;
  // NOLINTEND(cppcoreguidelines-avoid-const-or-ref-data-members)
  // The tokens (rows of the activations) of the product.
  size_t tokens;
};

// The buffers of a thread: the panels and the T panels of the vectors of rows
// of a work item, and the exact sums of the item (`hi` is used by the products
// with 128-bit sums only).
template <class Weights, int kActWidth>
class Scratch {
 public:
  Scratch()
      : panels_(kGroupVectors * PanelWords(Weights::kPlanes) * sizeof(int32_t)),
        scales_(kGroupVectors * Weights::kScaleWords * sizeof(int32_t)),
        lo_(TokensPerItem(kActWidth) * kRowGroup * sizeof(int64_t)),
        hi_(ItemSums128<Weights, kActWidth>()
                ? TokensPerItem(kActWidth) * kRowGroup * sizeof(int64_t)
                : 0) {}

  Scratch(const Scratch&) = delete;
  Scratch& operator=(const Scratch&) = delete;
  Scratch(Scratch&&) = delete;
  Scratch& operator=(Scratch&&) = delete;
  ~Scratch() = default;

  // Returns the panels, vector r of rows at r PanelWords(Weights::kPlanes).
  [[nodiscard]] int32_t* Panels() const { return panels_.As<int32_t>(); }
  // Returns the T panels, vector r of rows at r Weights::kScaleWords.
  [[nodiscard]] int32_t* Scales() const { return scales_.As<int32_t>(); }
  // Returns the low words of the sums of the item.
  [[nodiscard]] int64_t* Lo() const { return lo_.As<int64_t>(); }
  // Returns the high words of the sums of the item, null where the sums fit 64
  // bits.
  [[nodiscard]] int64_t* Hi() const {
    return ItemSums128<Weights, kActWidth>() ? hi_.As<int64_t>() : nullptr;
  }

 private:
  Aligned panels_;
  Aligned scales_;
  Aligned lo_;
  Aligned hi_;
};

// Runs the kernels over the panels of a K block for the tokens of the item:
// the tokens in tiles of the widest shape the registers hold, and for each
// tile the vectors of rows in kernel calls of 4, 2 or 1 vectors.
template <class Weights, int kActWidth>
inline void RunTiles(const GemmOperands<Weights, kActWidth>& ops,
                     const WorkItem& item, const KRange& k,
                     const Scratch<Weights, kActWidth>& scratch) {
  const size_t vectors = item.RowVectors();
  for (size_t jr = 0; jr < item.cols;) {
    const TileShape shape =
        TileShapeFor(Weights::kWide, kActWidth,
                     static_cast<int>(item.cols - jr), Weights::kPlanes);
    for (size_t rv = 0; rv < vectors;) {
      const int step = RowVectorStep(vectors - rv, shape.row_vectors);
      const WeightPanels panels = {
          scratch.Panels() + rv * PanelWords(Weights::kPlanes),
          Weights::kWide ? scratch.Scales() + rv * Weights::kScaleWords
                         : nullptr};
      const size_t offset = jr * kRowGroup + rv * kVectorRows;
      int64_t* hi = scratch.Hi() != nullptr ? scratch.Hi() + offset : nullptr;
      DispatchKernel<Weights, kActWidth>(step, shape.tokens, panels, ops.acts,
                                         item.col0 + jr, k,
                                         scratch.Lo() + offset, hi);
      rv += static_cast<size_t>(step);
    }
    jr += static_cast<size_t>(shape.tokens);
  }
}

// Computes the exact sums of the work item over all the K blocks, then
// writes its outputs: MF16-A codes and scale bytes, or static MF16 codes.
template <class Weights, int kActWidth>
inline void ProcessItem(const GemmOperands<Weights, kActWidth>& ops,
                        const WorkItem& item,
                        Scratch<Weights, kActWidth>& scratch) {
  const typename Weights::View& a = ops.weights.view();
  std::memset(scratch.Lo(), 0, item.cols * kRowGroup * sizeof(int64_t));
  if (scratch.Hi() != nullptr) {
    std::memset(scratch.Hi(), 0, item.cols * kRowGroup * sizeof(int64_t));
  }
  for (size_t k0 = 0; k0 < a.cols; k0 += kKBlock) {
    const size_t length = std::min(kKBlock, a.cols - k0);
    const KRange k = {k0 / kChunk, length / kChunk};
    PrefetchAhead<Weights>(a, item.row0, k0);
    ops.weights.Decode(item, k, scratch.Panels(), scratch.Scales());
    RunTiles(ops, item, k, scratch);
  }
  ops.weights.Emit(ops.out, ops.tokens, item, {scratch.Lo(), scratch.Hi()});
}

// Returns the work item number `index` of a product of `rows` weight rows and
// `tokens` tokens, items of `group` rows and `panel` tokens, the items of a
// group of rows running over the token panels one after the other.
inline WorkItem MakeItem(size_t index, size_t rows, size_t tokens, size_t group,
                         size_t panel) {
  const size_t panels = (tokens + panel - 1) / panel;
  const size_t row0 = (index / panels) * group;
  const size_t col0 = (index % panels) * panel;
  return {row0, std::min(group, rows - row0), col0,
          std::min(panel, tokens - col0)};
}

// Computes out = A X^T, exact: `view` are weights of the policy `Weights`
// (gemm/bsmf.hpp, gemm/mfw.hpp), `acts` MF8-A (`kActWidth` = 8) or MF16-A (16)
// activations. Requires view.cols == acts.cols, a multiple of 32, and rows in
// both operands.
template <class Weights, int kActWidth>
void Gemm(const typename Weights::View& view, const ActView& acts,
          const Out& out) {
  constexpr size_t kPanel = TokensPerItem(kActWidth);
  const Weights weights(view);
  const PackedActs<kActWidth> packed(acts, Weights::Perm());
  const GemmOperands<Weights, kActWidth> ops = {weights, packed, out,
                                                acts.rows};
  const size_t group = RowsPerItem(out, acts.rows);
  const size_t groups = (view.rows + group - 1) / group;
  const size_t items = groups * ((acts.rows + kPanel - 1) / kPanel);
#ifdef _OPENMP
#pragma omp parallel
#endif
  {
    Scratch<Weights, kActWidth> scratch;
#ifdef _OPENMP
#pragma omp for schedule(guided, 1)
#endif
    for (size_t index = 0; index < items; ++index) {
      const WorkItem item =
          MakeItem(index, view.rows, acts.rows, group, kPanel);
      ProcessItem(ops, item, scratch);
    }
  }
}

}  // namespace mf::intel

#endif  // MF_KERNELS_CPU_INTEL_GEMM_GEMM_HPP_
