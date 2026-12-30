// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The tuning of the dp4a kernels per format of the weights, found by running
// the instances over the shapes of a product.
//
//   TileTuning<kWidth>::Bounded<kBlock, kMf16a, kActBits>()
//       Whether the tile instance has launch bounds of 128 registers (two
//       CTAs per SM). The others keep the registers ptxas chooses.
//   TileTuning<kWidth>::UnrollParts<kBlock, kActBits>()
//       Whether the parts of a block of 32 are unrolled into straight-line
//       code, or run as a loop that holds the operands of one part at a time.
//   TileTuning<kWidth>::Groups(block, mf16a)
//       The groups of 8 activation rows on the GEMV kernels that run no
//       slower than one pass of the tile over 64 columns (see entry.cuh).
//   GemvTuning<kWidth>::RowsPerWarp(block, tokens)
//       The weight rows per warp of the GEMV kernels for `tokens` activation
//       rows: the rows of a warp share every activation word that is loaded.
#ifndef MF_KERNELS_CUDA_DP4A_TUNING_CUH_
#define MF_KERNELS_CUDA_DP4A_TUNING_CUH_

namespace mf::cuda::kernels {

template <int kWidth>
struct TileTuning;

template <int kWidth>
struct GemvTuning;

// The tuning of the tile of the MF weights (formats/mfw.hpp) per width:
//   MfwTuning<kWidth>::Bounded<kActBits, kQ>()
//       Whether the tile instance has launch bounds of 128 registers (two
//       CTAs per SM).
//   MfwTuning<kWidth>::UnrollParts<kActBits, kQ>()
//       As TileTuning::UnrollParts: the parts of a chunk run as straight-line
//       code while the planes of the weights and of the activations are at most
//       four in all, as a loop (the operands of one part live at a time) above.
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

template <>
struct TileTuning<4> {
  template <int kBlock, bool kMf16a, int kActBits>
  static constexpr bool Bounded() {
    return kActBits == 16 || kBlock == 32;
  }
  template <int kBlock, int kActBits>
  static constexpr bool UnrollParts() {
    return true;
  }
  static constexpr int Groups(int block, bool) { return block == 32 ? 5 : 6; }
};

template <>
struct TileTuning<6> {
  template <int kBlock, bool kMf16a, int kActBits>
  static constexpr bool Bounded() {
    return kActBits == 16 || kBlock == 32;
  }
  template <int kBlock, int kActBits>
  static constexpr bool UnrollParts() {
    return true;
  }
  static constexpr int Groups(int block, bool) { return block == 32 ? 4 : 5; }
};

template <>
struct TileTuning<8> {
  template <int kBlock, bool kMf16a, int kActBits>
  static constexpr bool Bounded() {
    return kActBits == 16 || kBlock > 8;
  }
  template <int kBlock, int kActBits>
  static constexpr bool UnrollParts() {
    return kActBits != 16;
  }
  static constexpr int Groups(int block, bool mf16a) {
    if (block == 8) return 5;
    if (block == 16) return 6;
    return mf16a ? 6 : 7;
  }
};

template <>
struct GemvTuning<4> {
  static constexpr int RowsPerWarp(int block, int tokens) {
    if (tokens == 2) return block == 8 ? 4 : 2;
    if (tokens == 3 || tokens == 4) return block == 8 ? 2 : 4;
    return 2;
  }
};

template <>
struct GemvTuning<6> {
  static constexpr int RowsPerWarp(int block, int tokens) {
    if (tokens == 3) return block == 16 ? 2 : 4;
    if (tokens == 4) return block == 16 ? 4 : 2;
    return 2;
  }
};

// Two weight planes: twice the registers per row.
template <>
struct GemvTuning<8> {
  static constexpr int RowsPerWarp(int, int) { return 2; }
};

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_DP4A_TUNING_CUH_
