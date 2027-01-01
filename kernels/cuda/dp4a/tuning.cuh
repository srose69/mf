// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The tuning of the dp4a kernels per format of the weights, found by running
// the instances over the shapes of a product.
//
//   GemvGroups<kWidth>::Count(block)
//       The groups of 8 activation rows on the GEMV kernels that run no
//       slower than one pass of the GEMM tile over kTilePassTokens tokens (see
//       entry.cuh). The cost of a pass over that of a group is 1.6 to 3 on
//       bench/probe_cuda, for either activation format and either output.
//   GemvTuning<kWidth>::RowsPerWarp(block, tokens, act_bits)
//       The weight rows per warp of the GEMV kernels for `tokens` activation
//       rows: the rows of a warp share every activation word that is loaded.
#ifndef MF_KERNELS_CUDA_DP4A_TUNING_CUH_
#define MF_KERNELS_CUDA_DP4A_TUNING_CUH_

namespace mf::cuda::kernels {

template <int kWidth>
struct GemvGroups;

template <int kWidth>
struct GemvTuning;

// The tuning of the tile of the MF weights (formats/mfw.hpp) per width:
//   MfwTuning<kWidth>::Bounded<kActBits, kQ>()
//       Whether the tile instance has launch bounds of 128 registers (two
//       CTAs per SM).
//   MfwTuning<kWidth>::UnrollParts<kActBits, kQ>()
//       Whether the parts of a chunk run as straight-line code (the planes of
//       the weights and of the activations are at most four in all), or as a
//       loop that holds the operands of one part at a time.
template <int kWidth>
struct MfwTuning {
  // The int8 planes of the weights.
  template <bool kQ>
  static constexpr int WeightPlanes() {
    return kWidth == 16 ? 3 : kWidth == 8 || (kWidth == 6 && kQ) ? 2 : 1;
  }
  template <int kActBits, bool kQ>
  static constexpr bool Bounded() {
    return true;
  }
  template <int kActBits, bool kQ>
  static constexpr bool UnrollParts() {
    return WeightPlanes<kQ>() + (kActBits == 16 ? 3 : 2) <= 4;
  }
};

// The tokens of one pass of the GEMM tile (a CTA computes this many).
constexpr unsigned kTilePassTokens = 32;

// One group costs less than a pass of the tile by the factor in the comment.
template <>
struct GemvGroups<4> {
  // 1.8 to 2.7 over a pass: blocks of 32 take one group.
  static constexpr int Count(int block) { return block == 32 ? 1 : 2; }
};

template <>
struct GemvGroups<6> {
  // 1.6 to 2.4.
  static constexpr int Count(int block) { return block == 8 ? 2 : 1; }
};

template <>
struct GemvGroups<8> {
  // 1.8 to 3.0.
  static constexpr int Count(int block) { return block == 16 ? 2 : 1; }
};

// The most tokens that the GEMV kernels take at once (the groups of every
// format).
constexpr unsigned kMaxGemvTokens = 16;

template <int kWidth>
constexpr bool GroupsFit() {
  for (int block = 8; block <= 32; block *= 2) {
    if (8 * GemvGroups<kWidth>::Count(block) > static_cast<int>(kMaxGemvTokens))
      return false;
  }
  return true;
}
static_assert(GroupsFit<4>() && GroupsFit<6>() && GroupsFit<8>(),
              "kMaxGemvTokens holds the groups of every format");

// Returns whether the GEMV kernels may take some of `tokens` tokens: all of
// them up to kMaxGemvTokens, otherwise the tokens after the last full pass of
// the tile (GemvTokens in entry.cuh). The activations then need int8 planes.
constexpr bool MayUseGemv(unsigned tokens) {
  return tokens % kTilePassTokens != 0 &&
         tokens % kTilePassTokens <= kMaxGemvTokens;
}

template <>
struct GemvTuning<4> {
  static constexpr int RowsPerWarp(int block, int tokens, int act_bits) {
    if (tokens == 2) return block == 8 ? 4 : 2;
    if (tokens == 3 || tokens == 4) {
      // Three activation planes keep more sums live: blocks of 32 take two
      // rows with MF16-A.
      return block == 8 || (block == 32 && act_bits == 16) ? 2 : 4;
    }
    return 2;
  }
};

template <>
struct GemvTuning<6> {
  static constexpr int RowsPerWarp(int block, int tokens, int /*unused*/) {
    if (tokens == 3) return block == 16 ? 2 : 4;
    if (tokens == 4) return block == 16 ? 4 : 2;
    return 2;
  }
};

// Two weight planes: twice the registers per row.
template <>
struct GemvTuning<8> {
  static constexpr int RowsPerWarp(int /*unused*/, int /*unused*/,
                                   int /*unused*/) {
    return 2;
  }
};

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_DP4A_TUNING_CUH_
