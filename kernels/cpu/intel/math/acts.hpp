// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The activations of a product, packed once per call for the tile kernels.
// This is the operand-side counterpart of the weight panels (math/pack.hpp);
// the decoding of one code is the format's (formats/mf8a.hpp, mf16a.hpp).
//
// Each token is packed as PAIRS: the int16 words of two consecutive elements
// are one 32-bit word (MF16-A: two words, one per plane), which a kernel
// broadcasts to all lanes (vpbroadcastd from memory, no shuffle) against the
// pairs of eight weight rows. The elements of a chunk are in the order of the
// decoded weights of the format (Elem::Perm). The multiplier
// mu 2^xi of every block of 32 is stored as four 64-bit lanes: vpmuldq reads
// the low dword of a lane, and takes the multiplier from memory.
#ifndef MF_KERNELS_CPU_INTEL_MATH_ACTS_HPP_
#define MF_KERNELS_CPU_INTEL_MATH_ACTS_HPP_

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "kernels/cpu/intel/common/aligned.hpp"
#include "kernels/cpu/intel/common/tiling.hpp"
#include "kernels/cpu/intel/formats/mf16a.hpp"
#include "kernels/cpu/intel/formats/mf8a.hpp"
#include "mf/formats/mf8a.hpp"

namespace mf::intel {

// The words of the activation format of width `kActWidth` (8: MF8-A,
// 16: MF16-A).
template <int kActWidth>
using ActWords = std::conditional_t<kActWidth == 8, Mf8aWords, Mf16aWords>;

// The activations of one call, packed in the element order of a weight format
// (its Perm) for the activation format `kActWidth`.
template <int kActWidth>
class PackedActs {
  static_assert(kActWidth == 8 || kActWidth == 16, "MF8-A or MF16-A");

 public:
  // The 32-bit words of a pair of elements.
  static constexpr int kPlanes = ActWords<kActWidth>::kPlanes;

  // Packs the activations `acts` in the order `perm` (the element at each
  // position of a decoded chunk); `acts.cols` must be a multiple of 32.
  PackedActs(const ActView& acts, const uint8_t* perm)
      : tokens_(acts.rows),
        cols_(acts.cols),
        chunks_(acts.cols / kChunk),
        words_(tokens_ * cols_ * sizeof(int16_t) * kPlanes),
        multipliers_(tokens_ * chunks_ * kMultiplierLanes * sizeof(uint64_t)) {
    const ActWords<kActWidth> words{};
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (size_t n = 0; n < tokens_; ++n) PackToken(acts, words, perm, n);
  }

  // Returns the words of token `token` from the pair `pair` on: kPlanes
  // int32 words per pair.
  [[nodiscard]] const int32_t* Pairs(size_t token, size_t pair) const {
    return words_.As<int32_t>() + (token * (cols_ / 2) + pair) * kPlanes;
  }

  // Returns the multipliers of token `token` from the block `chunk` on: four
  // 64-bit lanes per block.
  [[nodiscard]] const uint64_t* Multipliers(size_t token, size_t chunk) const {
    return multipliers_.As<uint64_t>() +
           (token * chunks_ + chunk) * kMultiplierLanes;
  }

 private:
  // Packs the blocks of token `n`.
  void PackToken(const ActView& acts, const ActWords<kActWidth>& words,
                 const uint8_t* perm, size_t n) {
    for (size_t j = 0; j < chunks_; ++j) PackBlock(acts, words, perm, n, j);
  }

  // Packs block `j` of token `n`: its multiplier, and the words of its 32
  // elements. Position q of the decoded chunk holds the element perm[q]
  // (q when `perm` is null).
  void PackBlock(const ActView& acts, const ActWords<kActWidth>& words,
                 const uint8_t* perm, size_t n, size_t j) {
    const uint64_t multiplier = Mf8aMm(acts.scale[n * acts.sstride + j]);
    uint64_t* lanes =
        multipliers_.As<uint64_t>() + (n * chunks_ + j) * kMultiplierLanes;
    for (size_t l = 0; l < kMultiplierLanes; ++l) lanes[l] = multiplier;
    int16_t* out = words_.As<int16_t>();
    for (size_t q = 0; q < kChunk; ++q) {
      const size_t element = j * kChunk + (perm != nullptr ? perm[q] : q);
      const size_t pair = n * (cols_ / 2) + (j * kChunk + q) / 2;
      words.Store(acts.Code(n, element), out + pair * 2 * kPlanes, q & 1);
    }
  }

  size_t tokens_;
  size_t cols_;
  size_t chunks_;
  Aligned words_;
  Aligned multipliers_;
};

}  // namespace mf::intel

#endif  // MF_KERNELS_CPU_INTEL_MATH_ACTS_HPP_
