// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The GEMM of BSMF weights times MF8-A or MF16-A activations for any number of
// activation rows (tokens).
//
// A CTA of 128 threads computes kTileRows x kTileTokens outputs, 4 x 4 per
// thread (16 thread rows x 8 thread columns), and K goes through shared memory
// in tiles of 4 chunks of 32 elements. Both operands are decoded once per tile,
// when they are staged, into what the multiply-accumulate reads: the weights
// into int8 planes (Elem::Load), the activations into the operand of
// formats/packed.cuh straight from the packed codes. The loop over the chunks
// has no decoding left: shared loads, dp2a / dp4a, and the folds.
//
// The weights of a thread stay in registers over a chunk, and its tokens go one
// after the other, so that the sums of one token only (a few registers) are
// live next to the 16 accumulators.
//
// The output. A scale block of 32 outputs of the MF16-A result (consecutive
// rows of one token) lies inside the tile of a CTA, so that the exact sums need
// not leave it: once the K loop is done they go to the shared memory of the
// operands, 32 rows at a time (WriteSumsOf), and a loop over the outputs, not
// unrolled, scales and rounds them (OutputBlock).
//
// Exactness. A unit is the elements that one dot product D covers: a block of
// weights, or half a block of 32 when D of the whole block could leave the
// int32. The fold adds the exact product V S of a 32-bit value V and a scale S
// to the accumulator (AddProduct), once per unit or, when blocks of one chunk
// weighed by their T stay within the int32, once per group of units:
//
//   group of one unit    V = D,              S = T mu 2^x
//   group of g units     V = sum T_u D_u,    S = mu 2^x
//
// mu 2^x is the scale of the activation block (the scale byte 8 x + mu - 8).
// When T mu D of a group stays within the int32 as well (MF8-A activations of
// the narrow weights), the product is formed with mu too and added shifted by x
// (AddShifted), which takes fewer instructions.
#ifndef MF_KERNELS_CUDA_DP4A_TILE_CUH_
#define MF_KERNELS_CUDA_DP4A_TILE_CUH_

#include <cstdint>
#include <limits>
#include <type_traits>

#include "kernels/cuda/common/args.hpp"
#include "kernels/cuda/common/limbs.cuh"
#include "kernels/cuda/common/load.cuh"
#include "kernels/cuda/common/portability.cuh"
#include "kernels/cuda/common/probe.cuh"
#include "kernels/cuda/common/ptx.cuh"
#include "kernels/cuda/common/wide.cuh"
#include "kernels/cuda/dp4a/tuning.cuh"
#include "kernels/cuda/formats/act.cuh"
#include "kernels/cuda/formats/bsmf.cuh"
#include "kernels/cuda/formats/elements.cuh"
#include "kernels/cuda/formats/mf.cuh"
#include "kernels/cuda/formats/mf16.cuh"
#include "kernels/cuda/formats/mf16a.cuh"
#include "kernels/cuda/formats/packed.cuh"

namespace mf::cuda::kernels {

constexpr int kGemmThreads = 128;
constexpr int kGemmThreadsX = 8;   // Thread columns (tokens).
constexpr int kGemmThreadsY = 16;  // Thread rows (weight rows).
constexpr int kGemmChunks = 4;     // Chunks of 32 elements per K tile.
// The shared memory of a CTA that keeps four CTAs on an SM (96 KiB).
constexpr unsigned kGemmSharedBytes = 24 * 1024;

// The largest lattice integer of the activations.
template <int kBits>
constexpr long long ActKmax() {
  return kBits == 16 ? static_cast<long long>(kMf16Kmax) : ElementK(8, 127);
}

// The sizes and the exactness bounds of a format pair, fixed at compile time.
// kWide: the accumulators have three words (a row longer than kMaxCols64), and
// the thread tile has two tokens in place of four.
template <int kWidthArg, int kBlockArg, int kActBitsArg, bool kQArg,
          bool kWideArg>
struct GemmConfig {
  static constexpr int kWidth = kWidthArg;
  static constexpr int kBlock = kBlockArg;
  static constexpr int kActBits = kActBitsArg;
  static constexpr bool kQ = kQArg;
  static constexpr bool kWide = kWideArg;
  using Weights = Elem<kWidth, ProfileOf<kQ>>;
  using Act = TileActs<kActBits>;
  using Accumulator = std::conditional_t<kWide, Acc96, Acc64>;

  static constexpr int kPlanes = Weights::kPlanes;
  static constexpr int kPlaneShift = Weights::kPlaneShift;
  // Two weight planes take twice the registers per row: half the rows.
  static constexpr int kRows = kPlanes == 1 ? 4 : 2;
  static constexpr int kCols = kWide ? 2 : 4;
  static constexpr int kTileRows = kGemmThreadsY * kRows;
  static constexpr int kTileTokens = kGemmThreadsX * kCols;
  static_assert(kWide || kTileTokens == static_cast<int>(kTilePassTokens),
                "the pass of the tile that entry.cuh counts");
  static constexpr int kBlocksPerChunk = 32 / kBlock;
  // The staging tasks of a K tile, a round of kGemmThreads each: a chunk of a
  // weight row, and a part (eight codes) of a token.
  static constexpr int kWeightRounds = kTileRows * kGemmChunks / kGemmThreads;
  static constexpr int kPartsPerTile = kGemmChunks * 4;
  static constexpr int kActRounds = kTileTokens * kPartsPerTile / kGemmThreads;
  static_assert(kWeightRounds * kGemmThreads == kTileRows * kGemmChunks &&
                kActRounds * kGemmThreads == kTileTokens * kPartsPerTile);

  // The largest lattice integers of the operands, and so the bounds below.
  static constexpr long long kKw = WeightOf<kWidth, kQ>::kKmax;
  static constexpr long long kKa = ActKmax<kActBits>();
  static constexpr long long kInt31 = 1LL << 31;
  // The accumulator of a row of cols elements needs |sum| < 2^63: an element
  // adds at most Kw T Ka mu 2^x with T <= 256, mu <= 15 and x <= 15.
  static constexpr unsigned long long kMaxCols64 =
      static_cast<unsigned long long>(std::numeric_limits<long long>::max()) /
      static_cast<unsigned long long>(kKw * kMaxRelativeScale * kKa * 15 *
                                      (1LL << 15));

  // The elements of one dot product: a block, or half of a block of 32 whose
  // exact dot product leaves the int32.
  static constexpr int kUnit =
      kBlock == 32 && 32 * kKw * kKa >= kInt31 ? 16 : kBlock;
  static constexpr int kUnits = 32 / kUnit;
  static constexpr int kUnitParts = kUnit / 8;
  // The units of a fold. The wide fold adds the exact product V S of a sum V
  // (D, or the sum of T D of a group, which has to stay within the int32) and
  // the scale S = T mu 2^x or mu 2^x. The narrow fold forms the product with mu
  // too, T mu D summed over the group, in the int32, and adds it shifted by x:
  // cheaper, and chosen when it needs no more folds than the wide one.
  static constexpr int kWideGroup =
      kUnits >= 4 && 256LL * 4 * kUnit * kKw * kKa < kInt31   ? 4
      : kUnits >= 2 && 256LL * 2 * kUnit * kKw * kKa < kInt31 ? 2
                                                              : 1;
  static constexpr int kNarrowGroup =
      kUnits >= 4 && 256LL * 15 * 4 * kUnit * kKw * kKa < kInt31   ? 4
      : kUnits >= 2 && 256LL * 15 * 2 * kUnit * kKw * kKa < kInt31 ? 2
      : 256LL * 15 * kUnit * kKw * kKa < kInt31                    ? 1
                                                                   : 0;
  static constexpr bool kNarrow = kNarrowGroup >= kWideGroup;
  static constexpr int kGroup = kNarrow ? kNarrowGroup : kWideGroup;
  static constexpr int kFolds = kUnits / kGroup;
  static_assert(kUnits % kGroup == 0 && kUnit % 8 == 0);

  // The row stride of the weights in shared memory, in bytes: a multiple of
  // 16 that is 16 modulo 32 (the rows of a warp read different banks), and the
  // stride of the activations in words, 4 modulo 8.
  static constexpr int kWeightStride = 32 * kGemmChunks + 16;
  static constexpr int kActStride = Act::kChunkWords * kGemmChunks + 4;
  // The sums of 32 rows of the tile, three words each, a row after the other
  // (a word more than the tokens take, so that the rows of a warp read
  // different banks).
  static constexpr int kSumStride = 3 * kTileTokens + 1;
};

// The shared memory of a CTA.
template <class C>
struct GemmShared {
  alignas(16) int8_t weights[C::kPlanes][C::kTileRows][C::kWeightStride];
  alignas(16) uint32_t acts[C::kTileTokens][C::kActStride];
  uint16_t block_t[C::kTileRows][kGemmChunks * C::kBlocksPerChunk];  // T.
  uint8_t scales[C::kTileTokens][kGemmChunks];  // Scale bytes of the blocks.
  int32_t table_t[16];
  int16_t lattice[C::kQ ? 128 : 1];  // K of every code (profile Q).
};

// The operands during the K loop, the sums of the output after it.
template <class C>
union GemmSmem {
  GemmShared<C> operands;
  uint32_t sums[32][C::kSumStride];
};

// Stages the K tile at `k0`: the weights of kTileRows rows with their T, and
// the activations of kTileTokens tokens with the scale bytes of their blocks.
//
// A task is one chunk of one weight row (consecutive threads take consecutive
// rows, which the layout of the weights stores consecutively), or one part
// (eight codes) of one token (consecutive threads the consecutive parts of a
// row). Rows and tokens beyond the product repeat the last one (their outputs
// are not stored); chunks beyond the row are zero (T = 0, scale byte 0).
template <class C>
MF_DEVICE void StageTile(const Args& args, GemmShared<C>& sm, unsigned tokens,
                         unsigned k0) {
  const unsigned tid = threadIdx.x;
  const unsigned chunks = args.cols / 32;
  // 0 at run time: the rows and tokens are formed again for every K tile, and
  // not held through the arithmetic of the tile (a few registers each).
  const unsigned dependency = k0 & args.dependency_mask;
  MF_UNROLL
  for (int s = 0; s < C::kWeightRounds; ++s) {
    const unsigned task = tid + kGemmThreads * static_cast<unsigned>(s);
    const unsigned r = task % C::kTileRows, cc = task / C::kTileRows;
    const unsigned row =
        min(blockIdx.y * C::kTileRows + r + dependency, args.rows - 1);
    const unsigned chunk = k0 / 32 + cc;
    const bool valid = chunk < chunks;
    uint32_t w[8 * C::kPlanes] = {};
    uint32_t relative = 0;
    if (valid) {
      C::Weights::Load(args.elements + ElementOffset<C::kWidth>(
                                           args.element_stride, row, chunk),
                       sm.lattice, w);
      using Relative = RelativeCodes<C::kBlock>;
      relative =
          Relative::Word(args.relative_codes +
                             Relative::Offset(args.relative_stride, row, chunk),
                         chunk);
    }
    MF_UNROLL
    for (int p = 0; p < C::kPlanes; ++p) {
      int8_t* dest = &sm.weights[p][r][cc * 32];
      *reinterpret_cast<uint4*>(dest) =
          make_uint4(w[8 * p], w[8 * p + 1], w[8 * p + 2], w[8 * p + 3]);
      *reinterpret_cast<uint4*>(dest + 16) =
          make_uint4(w[8 * p + 4], w[8 * p + 5], w[8 * p + 6], w[8 * p + 7]);
    }
    MF_UNROLL
    for (int b = 0; b < C::kBlocksPerChunk; ++b) {
      sm.block_t[r][cc * C::kBlocksPerChunk + static_cast<unsigned>(b)] =
          valid ? static_cast<uint16_t>(
                      sm.table_t[(relative >> (4u * static_cast<unsigned>(b))) &
                                 15])
                : 0;
    }
  }
  MF_UNROLL
  for (int s = 0; s < C::kActRounds; ++s) {
    const unsigned task = tid + kGemmThreads * static_cast<unsigned>(s);
    const unsigned n = task / C::kPartsPerTile, q = task % C::kPartsPerTile;
    const unsigned token =
        min(blockIdx.x * C::kTileTokens + n + dependency, tokens - 1);
    const unsigned k = k0 + 8 * q;
    uint32_t codes[C::Act::kCodeWords] = {};
    if (k < args.cols) {
      LoadGlobalWords<C::Act::kCodeWords>(
          // The offset stays far below 2^32: a 32-bit multiply is enough.
          // NOLINTBEGIN(bugprone-implicit-widening-of-multiplication-result)
          args.act_codes + token * args.act_code_stride + k * (C::kActBits / 8),
          codes);
      // NOLINTEND(bugprone-implicit-widening-of-multiplication-result)
    }
    C::Act::Stage(codes, &sm.acts[n][(q / 4) * C::Act::kChunkWords], q % 4);
  }
  if (tid < C::kTileTokens * kGemmChunks) {
    const unsigned n = tid / kGemmChunks, cc = tid % kGemmChunks;
    const unsigned token =
        min(blockIdx.x * C::kTileTokens + n + dependency, tokens - 1);
    const unsigned chunk = k0 / 32 + cc;
    sm.scales[n][cc] =
        chunk < chunks
            ? static_cast<uint8_t>(LoadByte(
                  // The offset stays far below 2^32: a 32-bit multiply is
                  // enough.
                  // NOLINTBEGIN(bugprone-implicit-widening-of-multiplication-result)
                  args.act_scales + token * args.act_scale_stride + chunk))
            : 0;
    // NOLINTEND(bugprone-implicit-widening-of-multiplication-result)
  }
}

// Adds the chunk `chunk` of the staged tile to the accumulators of the thread
// (tx, ty).
template <class C>
MF_DEVICE void ComputeChunk(
    const GemmShared<C>& sm, int chunk, int tx, int ty,
    typename C::Accumulator (&acc)[C::kRows][C::kCols]) {
  uint32_t w[C::kRows][C::kPlanes][8];
  int t[C::kRows][C::kBlocksPerChunk];
  MF_UNROLL
  for (int i = 0; i < C::kRows; ++i) {
    const int row = ty + kGemmThreadsY * i;
    MF_UNROLL
    for (int p = 0; p < C::kPlanes; ++p) {
      LoadSharedWords<8>(&sm.weights[p][row][chunk * 32], w[i][p]);
    }
    MF_UNROLL
    for (int b = 0; b < C::kBlocksPerChunk; ++b) {
      t[i][b] = sm.block_t[row][chunk * C::kBlocksPerChunk + b];
    }
  }
  MF_UNROLL
  for (int j = 0; j < C::kCols; ++j) {
    const int n = tx + kGemmThreadsX * j;
    const uint32_t byte = sm.scales[n][chunk];
    const uint32_t mu = 8 + (byte & 7);
    [[maybe_unused]] const uint32_t shift = (byte >> 3) & 15;
    [[maybe_unused]] const uint32_t pow2 = 1u << shift;
    const uint32_t* x = &sm.acts[n][chunk * C::Act::kChunkWords];
    MF_UNROLL
    for (int f = 0; f < C::kFolds; ++f) {
      // Summed where the fold is narrow.
      // NOLINTNEXTLINE(misc-const-correctness)
      [[maybe_unused]] int v[C::kRows] = {};
      MF_UNROLL
      for (int g = 0; g < C::kGroup; ++g) {
        const int unit = f * C::kGroup + g;
        typename C::Act::Sums s[C::kRows][C::kPlanes] = {};
        MF_UNROLL
        for (int u = 0; u < C::kUnitParts; ++u) {
          const int part = unit * C::kUnitParts + u;
          // Filled by the call below.
          // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
          typename C::Act::Regs a;
          C::Act::Load(x, part, a);
          MF_UNROLL
          for (int i = 0; i < C::kRows; ++i) {
            MF_UNROLL
            for (int p = 0; p < C::kPlanes; ++p) {
              C::Act::Mac(s[i][p], a, &w[i][p][2 * part]);
            }
          }
        }
        const int block = unit * C::kUnit / C::kBlock;
        MF_UNROLL
        for (int i = 0; i < C::kRows; ++i) {
          // NOLINTNEXTLINE(misc-const-correctness): two planes add to it
          int d = C::Act::Value(s[i][0]);
          if constexpr (C::kPlanes == 2) {
            d += C::Act::Value(s[i][1]) << C::kPlaneShift;
          }
          const uint32_t weight = static_cast<uint32_t>(t[i][block]);
          if constexpr (C::kNarrow) {
            v[i] += static_cast<int>(Mul16(weight, mu)) * d;
          } else if constexpr (C::kGroup == 1) {
            AddProduct(acc[i][j], d, Mul16(Mul16(weight, mu), pow2));
          } else {
            v[i] += t[i][block] * d;
          }
        }
      }
      if constexpr (C::kNarrow) {
        MF_UNROLL
        for (int i = 0; i < C::kRows; ++i) AddShifted(acc[i][j], v[i], shift);
      } else if constexpr (C::kGroup > 1) {
        const uint32_t scale = Mul16(mu, pow2);
        MF_UNROLL
        for (int i = 0; i < C::kRows; ++i) AddProduct(acc[i][j], v[i], scale);
      }
    }
  }
}

// Replaces ComputeChunk in the probe build without the compute: one xor of the
// staged operands, so that the loads and the staging are not dead code.
template <class C>
MF_DEVICE void TouchChunk(const GemmShared<C>& sm, int chunk, int tx, int ty,
                          typename C::Accumulator (&acc)[C::kRows][C::kCols]) {
  const uint32_t w =
      *reinterpret_cast<const uint32_t*>(&sm.weights[0][ty][chunk * 32]);
  const uint32_t x = sm.acts[tx][chunk * C::Act::kChunkWords];
  AddShifted(acc[0][0], static_cast<int>(w ^ x ^ sm.block_t[ty][chunk]), 0);
}

// Puts the sums of the thread rows kFirst and kFirst + 1 (the 32 rows of one
// scale block, as rows are ty + 16 i) into shared memory.
template <class C, int kFirst>
MF_DEVICE void WriteSumsOf(
    GemmSmem<C>& sm, int tx, int ty,
    const typename C::Accumulator (&acc)[C::kRows][C::kCols]) {
  MF_UNROLL
  for (int i = kFirst; i < kFirst + 2; ++i) {
    MF_UNROLL
    for (int j = 0; j < C::kCols; ++j) {
      const Acc96 value = ToAcc96(acc[i][j]);
      // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access)
      uint32_t* dest = &sm.sums[ty + kGemmThreadsY * (i - kFirst)]
                               [3 * (tx + kGemmThreadsX * j)];
      dest[0] = value.w0;
      dest[1] = value.w1;
      dest[2] = value.w2;
    }
  }
}

// Scales and rounds the 32 x kTileTokens sums of the scale block `block` (of 32
// rows, in this launch) that are in shared memory. MF16-A: a warp takes a
// token, a lane a row of the block, and the 32 outputs are rounded with the
// scale byte that holds the largest. MF16: a warp takes rows, a lane a token,
// so that the stores of a warp are contiguous.
template <class C, bool kMf16a>
MF_DEVICE void OutputBlock(const Args& args, const GemmSmem<C>& sm,
                           unsigned tokens, unsigned block) {
  const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  constexpr unsigned kWarps = kGemmThreads / 32;
  if constexpr (kMf16a) {
    MF_NO_UNROLL
    for (unsigned n = warp; n < C::kTileTokens; n += kWarps) {
      const unsigned token = blockIdx.x * C::kTileTokens + n;
      const unsigned row = block * 32 + lane;
      const bool valid = row < args.rows && token < tokens;
      Acc96 acc{};
      uint32_t q = 0;
      if (valid) {
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access)
        const uint32_t* source = &sm.sums[lane][3 * n];
        acc = Acc96{source[0], source[1], source[2]};
        q = static_cast<uint32_t>(args.table_q[args.row_codes[row]]);
      }
      const SignedProduct product = ScaleOutput(args, acc, q);
      uint32_t byte =
          ScaleByteNeeded(product.magnitude, args.tensor_exponent + 3);
      MF_UNROLL
      for (int mask = 16; mask > 0; mask >>= 1) {
        byte = max(byte, __shfl_xor_sync(0xFFFFFFFFu, byte, mask));
      }
      if (lane == 0 && token < tokens) {
        StoreScaleByte(args, token, block, byte);
      }
      if (token < tokens && row < args.codes_left) {
        args.codes[token * args.code_stride + row] =
            valid ? RoundMf16A(product, args.tensor_exponent, byte) : 0;
      }
      if (valid && args.exact_hi != nullptr) {
        StoreOutput<true>(args, row * args.out_stride + token, acc, q);
      }
    }
  } else {
    MF_NO_UNROLL
    for (unsigned r = warp; r < 32; r += kWarps) {
      const unsigned token = blockIdx.x * C::kTileTokens + lane;
      const unsigned row = block * 32 + r;
      if (lane < C::kTileTokens && row < args.rows && token < tokens) {
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access)
        const uint32_t* source = &sm.sums[r][3 * lane];
        const Acc96 acc{source[0], source[1], source[2]};
        const uint32_t q =
            static_cast<uint32_t>(args.table_q[args.row_codes[row]]);
        StoreOutput(args, row * args.out_stride + token, acc, q);
      }
    }
  }
}

// Computes the tile of the CTA and its outputs.
template <class C, bool kMf16a>
MF_DEVICE void GemmBody(const Args& args, unsigned tokens) {
  ProbeBegin();
  __shared__ GemmSmem<C> smem;
  static_assert(sizeof(GemmSmem<C>) <= kGemmSharedBytes,
                "four CTAs in 96 KiB of shared memory");
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access)
  GemmShared<C>& sm = smem.operands;
  const int tid = static_cast<int>(threadIdx.x);
  const int tx = tid % kGemmThreadsX, ty = tid / kGemmThreadsX;
  if (tid < 16) sm.table_t[tid] = args.table_t[tid];
  if constexpr (C::kQ) {
    if (tid < 128) sm.lattice[tid] = args.lattice[tid];
  }
  typename C::Accumulator acc[C::kRows][C::kCols] = {};
  const unsigned chunks = args.cols / 32;
  for (unsigned k0 = 0; k0 < args.cols; k0 += 32 * kGemmChunks) {
    __syncthreads();
    StageTile<C>(args, sm, tokens, k0);
    __syncthreads();
    const int left = static_cast<int>(min(chunks - k0 / 32, 1u * kGemmChunks));
    MF_NO_UNROLL
    for (int chunk = 0; chunk < left; ++chunk) {
      if constexpr (kProbeNoCompute) {
        TouchChunk<C>(sm, chunk, tx, ty, acc);
      } else {
        ComputeChunk<C>(sm, chunk, tx, ty, acc);
      }
    }
  }
  constexpr int kBlocks = C::kTileRows / 32;
  MF_NO_UNROLL
  for (int block = 0; block < kBlocks; ++block) {
    __syncthreads();
    if (block == 0) {
      WriteSumsOf<C, 0>(smem, tx, ty, acc);
    } else if constexpr (kBlocks > 1) {
      WriteSumsOf<C, C::kRows - 2>(smem, tx, ty, acc);
    }
    __syncthreads();
    OutputBlock<C, kMf16a>(args, smem, tokens,
                           blockIdx.y * kBlocks + static_cast<unsigned>(block));
  }
  ProbeEnd(args);
}

template <int kWidth, int kBlock, int kActBits, bool kQ, bool kWide,
          bool kMf16a>
__global__ void __launch_bounds__(kGemmThreads, 4) GemmTile(const Args args,
                                                            unsigned tokens) {
  GemmBody<GemmConfig<kWidth, kBlock, kActBits, kQ, kWide>, kMf16a>(args,
                                                                    tokens);
}

template <int kWidth, int kBlock, int kActBits, bool kQ, bool kWide>
inline void LaunchTile(const Args& args, unsigned tokens, cudaStream_t stream) {
  using Config = GemmConfig<kWidth, kBlock, kActBits, kQ, kWide>;
  const dim3 grid((tokens + Config::kTileTokens - 1) / Config::kTileTokens,
                  (args.rows + Config::kTileRows - 1) / Config::kTileRows);
  if (args.out_scales != nullptr) {
    GemmTile<kWidth, kBlock, kActBits, kQ, kWide, true>
        <<<grid, kGemmThreads, 0, stream>>>(args, tokens);
  } else {
    GemmTile<kWidth, kBlock, kActBits, kQ, kWide, false>
        <<<grid, kGemmThreads, 0, stream>>>(args, tokens);
  }
  MF_CUDA_CHECK(cudaGetLastError());
}

// Computes the product of `tokens` activation rows of packed codes
// (Args::act_codes).
template <int kWidth, int kBlock, int kActBits, bool kQ>
void RunGemm(const Args& args, unsigned tokens, cudaStream_t stream) {
  using Config = GemmConfig<kWidth, kBlock, kActBits, kQ, false>;
  if (args.cols <= Config::kMaxCols64) {
    LaunchTile<kWidth, kBlock, kActBits, kQ, false>(args, tokens, stream);
  } else {
    LaunchTile<kWidth, kBlock, kActBits, kQ, true>(args, tokens, stream);
  }
}

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_DP4A_TILE_CUH_
