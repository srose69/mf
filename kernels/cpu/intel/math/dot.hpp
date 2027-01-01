// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The dot-product arithmetic of the tile kernels: the exact int32 sums of the
// 16 pairs of a chunk, and their scaling by the multiplier mu 2^xi of the
// activation block into int64 sums.
//
// The 16 pairs of an activation block of 32 elements are summed in int32
// lanes into P (BSMF, folded weights: T is in the weights, |a'| <= 32512 (MF4
// of profile Q), 2048 (MF4 U) and 10752 (MF6 U), |P| < 2^28; wide weights: the
// sums of the sub-blocks of the weights are weighted by T in int32,
// |P| <= 32 182^2 256 < 2^28 for MF8 U). The lanes are then scaled by
// mu 2^xi of the block and added to int64 sums with vpmuldq (the even lanes,
// then the odd lanes): 5 instructions per 16 vpdpwssd for MF8-A. MF16-A has
// two planes (K16 = 256 hi + lo), P_lo mu + 256 P_hi mu, twice the dot
// products. No int32 sum runs across blocks with different scales.
//
// The large lattices (MF6 and MF8 of profile Q, K <= 1440) are wide weights
// with a bound of their own: the weighted sum of a block of 32 against MF8-A
// is below 1440 256 32 182 < 2^31, but the planes of MF16-A reach 255, so a
// chunk is weighted and scaled in two halves of 16 elements, each below
// 1440 256 16 255 < 2^31 (kHalves). The int64 sums of a K block stay below
// 2^63: 16 chunks of 2 1440 256 187 16 mu 2^xi 2^8 < 2^62. Against MF8-A the
// sums of a work item need 128 bits (Sums128): 2^15 chunks of 1440 256 32 182
// mu 2^xi exceed 2^63.
//
// The weights of two planes (MF16, K = 256 hi + lo with |hi| <= 512 and
// |lo| <= 255) have a chain of their own for each pair of a plane of the
// weights and a plane of the activations (|act hi| <= 187, |act lo| <= 255). A
// plane product of a chunk is below 32 512 255 < 2^22, the products of the
// planes that share a power of two, 2^8 for hi lo and lo hi, add in int32, and
// the sums are scaled by vpmuldq and weighed by 2^(8 d) with d the number of
// hi planes in the product, d = 0 .. 2: P_hh 2^16 + (P_hl + P_lh) 2^8 + P_ll.
// The product P_hh mu 2^xi is below 2^22 2^19 2^16 = 2^57 per chunk, and the
// int64 sums of a K block (16 chunks) below 2^61. The sums of a work item
// need 128 bits (Sums128).
//
// The register tile is kRowVecs vectors of eight rows times kTokenCount
// tokens, the planes of the activations and of the weights each. A weight
// vector is loaded once for the tokens, and an activation word once for the
// vectors of rows: (kRowVecs + kTokenCount) loads for kRowVecs kTokenCount
// vpdpwssd. The instruction has a latency of 5 cycles and two can issue per
// cycle, so about ten independent chains keep both ports busy: ChainsFor chains
// per (vector, token, plane product) of a chunk of 16 pairs (a power of two, at
// most 12 accumulators in the 16 registers).
#ifndef MF_KERNELS_CPU_INTEL_MATH_DOT_HPP_
#define MF_KERNELS_CPU_INTEL_MATH_DOT_HPP_

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

#include "kernels/cpu/intel/common/intrinsics.hpp"
#include "kernels/cpu/intel/common/tiling.hpp"

namespace mf::intel {

// Returns the independent chains of DotPairs per (vector, token, plane
// product) of a tile of `units` accumulator units: the fewer the units, the
// more chains.
constexpr int ChainsFor(int units) {
  if (units == 1) return 8;
  if (units <= 3) return 4;
  return units <= 6 ? 2 : 1;
}

// The constants of one register tile: `kWideWeights` for the weights with T
// outside (their sub-blocks are summed apart), `kLargeLattice` for the
// lattices up to 1440 with T, `kBlock` the weight block size, `kActWidth` the
// activation width, `kPlanesOfWeights` the int16 planes of a weight (2 for
// MF16), `kRowVecs` vectors of rows and `kTokenCount` tokens.
template <bool kWideWeights, bool kLargeLattice, int kBlock, int kActWidth,
          int kPlanesOfWeights, int kRowVecs, int kTokenCount>
struct KernelShape {
  static constexpr bool kWide = kWideWeights;
  static constexpr int kBlockSize = kBlock;
  static constexpr int kRowVectors = kRowVecs;
  static constexpr int kTokens = kTokenCount;
  // The planes of an activation: 1 (MF8-A) or 2 (MF16-A).
  static constexpr int kActPlanes = PlanesOf(kActWidth);
  // The planes of a weight: 1, or 2 for MF16.
  static constexpr int kWeightPlanes = kPlanesOfWeights;
  // True when the sums of the work item need 128 bits.
  static constexpr bool kSums128 =
      Sums128(kActWidth, kWeightPlanes, kLargeLattice);
  // The int32 words between the panels of two vectors of rows.
  static constexpr size_t kPanelWords = PanelWords(kWeightPlanes);
  // The parts of a chunk that are weighted by T and scaled apart: 2 for a large
  // lattice against MF16-A (the weighted sum of 32 elements would exceed
  // int32), else 1.
  static constexpr int kHalves =
      kWide && kLargeLattice && kActPlanes == 2 ? 2 : 1;
  // The elements of a sub-block, which has a weight T of its own: a block, or
  // half a chunk if that is less.
  static constexpr int kSubElements =
      kWide ? (kBlock < 32 / kHalves ? kBlock : 32 / kHalves) : 32;
  // The sub-blocks of a chunk.
  static constexpr int kSubBlocks = 32 / kSubElements;
  // The sub-blocks of a half.
  static constexpr int kSubBlocksPerHalf = kSubBlocks / kHalves;
  // The blocks of a chunk, with a T vector each.
  static constexpr int kBlocks = static_cast<int>(ChunkBlocks(kBlock));
  // The chains of DotPairs per sub-block.
  static constexpr int kChains =
      kWide ? 4 / kSubBlocks
            : ChainsFor(kRowVecs * kTokenCount * kActPlanes * kWeightPlanes);
  // The pairs of a sub-block.
  static constexpr int kSubPairs = 16 / kSubBlocks;
  // The int32 words between the T panels of two vectors of rows.
  static constexpr size_t kScalePanelWords = ScalePanelWords(kBlocks);

  // The int32 accumulators of the chains.
  using Chains =
      __m256i[static_cast<size_t>(kRowVectors)][static_cast<size_t>(kTokens)]
             [static_cast<size_t>(kWeightPlanes)]
             [static_cast<size_t>(kActPlanes)][static_cast<size_t>(kSubBlocks)]
             [static_cast<size_t>(kChains)];
  // The block sums, one vector per (vector of rows, token, half, plane of the
  // weights, plane of the activations).
  using Sums =
      __m256i[static_cast<size_t>(kRowVectors)][static_cast<size_t>(kTokens)]
             [static_cast<size_t>(kHalves)][static_cast<size_t>(kWeightPlanes)]
             [static_cast<size_t>(kActPlanes)];
};

// The operands of a kernel call over `chunks` chunks.
template <int kTokens>
struct KernelOperands {
  // The panel of the first vector of rows (the next one is Shape::kPanelWords
  // on).
  const int32_t* weights;
  // The T panel of the first vector of rows (wide weights), else null.
  const int32_t* scales;
  // The activation words of each token from the first pair.
  const int32_t* acts[static_cast<size_t>(kTokens)];
  // The multipliers of each token from the first block.
  const uint64_t* multipliers[static_cast<size_t>(kTokens)];
  // The chunks to sum.
  size_t chunks;
};

// Sets the chains to zero.
template <class Shape>
inline void ZeroChains(typename Shape::Chains& chains) {
#pragma GCC unroll 4
  for (int r = 0; r < Shape::kRowVectors; ++r) {
#pragma GCC unroll 4
    for (int t = 0; t < Shape::kTokens; ++t) {
#pragma GCC unroll 2
      for (int wp = 0; wp < Shape::kWeightPlanes; ++wp) {
#pragma GCC unroll 2
        for (int ap = 0; ap < Shape::kActPlanes; ++ap) {
#pragma GCC unroll 4
          for (int s = 0; s < Shape::kSubBlocks; ++s) {
#pragma GCC unroll 8
            for (int c = 0; c < Shape::kChains; ++c) {
              chains[r][t][wp][ap][s][c] = _mm256_setzero_si256();
            }
          }
        }
      }
    }
  }
}

// Adds the products of the 16 pairs of a chunk to the chains. `weights` is the
// panel of the first vector of rows at the chunk (the next vector of rows is
// Shape::kPanelWords on), `acts` the activation words of each token at the
// chunk. Pair kp goes to the sub-block kp / kSubPairs and the chain
// (kp % kSubPairs) % kChains.
template <class Shape>
inline void AccumulatePairs(
    const int32_t* weights,
    const int32_t* const (&acts)[static_cast<size_t>(Shape::kTokens)],
    typename Shape::Chains& chains) {
#pragma GCC unroll 16
  for (int kp = 0; kp < 16; ++kp) {
    const int s = kp / Shape::kSubPairs;
    const int c = (kp % Shape::kSubPairs) % Shape::kChains;
    __m256i w[static_cast<size_t>(Shape::kRowVectors)]
             [static_cast<size_t>(Shape::kWeightPlanes)];
    __m256i x[static_cast<size_t>(Shape::kTokens)]
             [static_cast<size_t>(Shape::kActPlanes)];
#pragma GCC unroll 4
    for (int r = 0; r < Shape::kRowVectors; ++r) {
#pragma GCC unroll 2
      for (int wp = 0; wp < Shape::kWeightPlanes; ++wp) {
        w[r][wp] = Load(weights + static_cast<size_t>(r) * Shape::kPanelWords +
                        static_cast<size_t>(kp * Shape::kWeightPlanes + wp) *
                            kVectorRows);
      }
    }
#pragma GCC unroll 4
    for (int t = 0; t < Shape::kTokens; ++t) {
#pragma GCC unroll 2
      for (int ap = 0; ap < Shape::kActPlanes; ++ap) {
        x[t][ap] = _mm256_set1_epi32(acts[t][kp * Shape::kActPlanes + ap]);
      }
    }
#pragma GCC unroll 4
    for (int r = 0; r < Shape::kRowVectors; ++r) {
#pragma GCC unroll 4
      for (int t = 0; t < Shape::kTokens; ++t) {
#pragma GCC unroll 2
        for (int wp = 0; wp < Shape::kWeightPlanes; ++wp) {
#pragma GCC unroll 2
          for (int ap = 0; ap < Shape::kActPlanes; ++ap) {
            __m256i& chain = chains[r][t][wp][ap][s][c];
            chain = DotPairs(chain, w[r][wp], x[t][ap]);
          }
        }
      }
    }
  }
}

// Adds the chains of each sub-block, and for wide weights multiplies the
// sub-block sums by their T (`scales`: the T vectors of the blocks of the
// first vector of rows at the chunk, the next vector of rows
// kScalePanelWords on; the sub-blocks of a block share its T). The result is
// the block sum P of each (vector, token, half, plane of the weights, plane of
// the activations).
template <class Shape>
inline void CollapseChains(const typename Shape::Chains& chains,
                           const int32_t* scales, typename Shape::Sums& sums) {
#pragma GCC unroll 4
  for (int r = 0; r < Shape::kRowVectors; ++r) {
#pragma GCC unroll 4
    for (int t = 0; t < Shape::kTokens; ++t) {
#pragma GCC unroll 2
      for (int wp = 0; wp < Shape::kWeightPlanes; ++wp) {
#pragma GCC unroll 2
        for (int ap = 0; ap < Shape::kActPlanes; ++ap) {
#pragma GCC unroll 2
          for (int h = 0; h < Shape::kHalves; ++h) {
            __m256i total = _mm256_setzero_si256();
#pragma GCC unroll 4
            for (int i = 0; i < Shape::kSubBlocksPerHalf; ++i) {
              const int s = h * Shape::kSubBlocksPerHalf + i;
              __m256i v = chains[r][t][wp][ap][s][0];
#pragma GCC unroll 8
              for (int c = 1; c < Shape::kChains; ++c) {
                v = _mm256_add_epi32(v, chains[r][t][wp][ap][s][c]);
              }
              if constexpr (Shape::kWide) {
                const int block = s * Shape::kSubElements / Shape::kBlockSize;
                const __m256i scale = Load(
                    scales + static_cast<size_t>(r) * Shape::kScalePanelWords +
                    static_cast<size_t>(block) * kVectorRows);
                total = _mm256_add_epi32(total, _mm256_mullo_epi32(v, scale));
              } else {
                total = v;
              }
            }
            sums[r][t][h][wp][ap] = total;
          }
        }
      }
    }
  }
}

// Computes the block sums of a chunk: the int32 dot product of its 16 pairs
// of weights and activations for each (vector of rows, token, plane product),
// see AccumulatePairs and CollapseChains for the operands.
template <class Shape>
inline void BlockSums(
    const int32_t* weights, const int32_t* scales,
    const int32_t* const (&acts)[static_cast<size_t>(Shape::kTokens)],
    typename Shape::Sums& sums) {
  typename Shape::Chains chains;
  ZeroChains<Shape>(chains);
  AccumulatePairs<Shape>(weights, acts, chains);
  CollapseChains<Shape>(chains, scales, sums);
}

// Adds the block sums of the planes of one (vector of rows, token) scaled by
// `multiplier` to the int64 sums at `c`: the even lanes (rows 0 2 4 6) to
// c[0..3], the odd lanes (rows 1 3 5 7) to c[4..7] (SumSlot). Plane 0 is K, or
// the hi plane of K16 = 256 hi + lo, which is weighed by 2^8; the product of
// the plane wp of the weights and the plane ap of the activations is weighed by
// 2^(8 d), d the number of the hi planes in it. The sums of one d are added
// first (int32), then each is multiplied by the multiplier (vpmuldq reads the
// low dword of its lanes): the shift by 2^8 is a shift of the multiplier (below
// 2^27), the shift by 2^16 one of the int64 product.
template <int kWeightPlanes, int kActPlanes>
inline void AddScaled(const __m256i (&sums)[static_cast<size_t>(kWeightPlanes)]
                                           [static_cast<size_t>(kActPlanes)],
                      __m256i multiplier, int64_t* c) {
  constexpr int kMaxShift = kWeightPlanes + kActPlanes - 2;
  __m256i even = _mm256_setzero_si256();
  __m256i odd = _mm256_setzero_si256();
#pragma GCC unroll 3
  for (int d = 0; d <= kMaxShift; ++d) {
    __m256i p = _mm256_setzero_si256();
    for (int wp = 0; wp < kWeightPlanes; ++wp) {
      for (int ap = 0; ap < kActPlanes; ++ap) {
        if ((kWeightPlanes - 1 - wp) + (kActPlanes - 1 - ap) == d) {
          p = _mm256_add_epi32(p, sums[wp][ap]);
        }
      }
    }
    const __m256i m = d == 1 ? _mm256_slli_epi64(multiplier, 8) : multiplier;
    __m256i product_even = MulEven(p, m);
    __m256i product_odd = MulOdd(p, m);
    if (d == 2) {
      product_even = _mm256_slli_epi64(product_even, 16);
      product_odd = _mm256_slli_epi64(product_odd, 16);
    }
    even = _mm256_add_epi64(even, product_even);
    odd = _mm256_add_epi64(odd, product_odd);
  }
  Store(c, _mm256_add_epi64(Load(c), even));
  Store(c + 4, _mm256_add_epi64(Load(c + 4), odd));
}

// Adds the block sums of chunk `chunk` scaled by the multipliers of the
// tokens to the int64 sums at `c`: eight sums for each (vector of rows,
// token), at c[(r kTokens + t) 8].
template <class Shape>
inline void ScaleBlock(
    const typename Shape::Sums& sums,
    const uint64_t* const (&multipliers)[static_cast<size_t>(Shape::kTokens)],
    size_t chunk, int64_t* c) {
  for (int t = 0; t < Shape::kTokens; ++t) {
    const __m256i m = Load(multipliers[t] + chunk * kMultiplierLanes);
    for (int r = 0; r < Shape::kRowVectors; ++r) {
      int64_t* sum =
          c + static_cast<size_t>(r * Shape::kTokens + t) * kVectorRows;
      for (int h = 0; h < Shape::kHalves; ++h) {
        AddScaled<Shape::kWeightPlanes, Shape::kActPlanes>(sums[r][t][h], m,
                                                           sum);
      }
    }
  }
}

// Adds sum_J mu_J 2^xi_J P_J over the chunks of the operands to the int64 sums
// at `c`, eight for each (vector of rows, token): the planes are weighed by
// 2^8 (AddScaled).
template <class Shape>
inline void Micro(const KernelOperands<Shape::kTokens>& ops, int64_t* c) {
  for (size_t j = 0; j < ops.chunks; ++j) {
    const int32_t* acts[Shape::kTokens];
    for (int t = 0; t < Shape::kTokens; ++t) {
      acts[t] = ops.acts[t] + j * kChunkPairs * Shape::kActPlanes;
    }
    const int32_t* scales = nullptr;
    if constexpr (Shape::kWide) {
      scales = ops.scales + j * Shape::kBlocks * kVectorRows;
    }
    typename Shape::Sums sums;
    BlockSums<Shape>(
        ops.weights + j * kChunkPairs * kVectorRows * Shape::kWeightPlanes,
        scales, acts, sums);
    ScaleBlock<Shape>(sums, ops.multipliers, j, c);
  }
}

}  // namespace mf::intel

#endif  // MF_KERNELS_CPU_INTEL_MATH_DOT_HPP_
