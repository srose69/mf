// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The GEMM tile of BSMF weights times MF8-A or MF16-A activations, for any
// number of activation rows (tokens). A CTA of 256 threads computes 64 x 64
// outputs, 4 x 4 per thread (geometry.cuh). The staging of the operands and
// the dot products over them are in operands.cuh, the output in epilogue.cuh;
// this file has what is BSMF's: the weights of a chunk with the relative codes
// and the tables T and Q, and the kernels.
//
// The formats are the policies of the body: Elem (the weights of a chunk),
// WeightFormat (their weighting), ActFormat (the accumulator and the scale
// byte of an activation block) and Pass (the dp4a form of a pass). The output
// is the static MF16 code or the MF16-A epilogue (epilogue.cuh).
#ifndef MF_KERNELS_CUDA_DP4A_TILE_CUH_
#define MF_KERNELS_CUDA_DP4A_TILE_CUH_

#include <cstdint>

#include "kernels/cuda/common/args.hpp"
#include "kernels/cuda/common/portability.cuh"
#include "kernels/cuda/common/probe.cuh"
#include "kernels/cuda/dp4a/dot.cuh"
#include "kernels/cuda/dp4a/epilogue.cuh"
#include "kernels/cuda/dp4a/geometry.cuh"
#include "kernels/cuda/dp4a/operands.cuh"
#include "kernels/cuda/dp4a/tuning.cuh"
#include "kernels/cuda/formats/act.cuh"
#include "kernels/cuda/formats/bsmf.cuh"
#include "kernels/cuda/formats/elements.cuh"
#include "kernels/cuda/formats/mf.cuh"
#include "kernels/cuda/formats/mf16.cuh"
#include "kernels/cuda/formats/mf16a.cuh"
#include "kernels/cuda/formats/mf8a.cuh"

namespace mf::cuda::kernels {

// The sizes of the tile of a format pair, fixed at compile time. kQArg: the
// weights are of profile Q.
template <int kWidthArg, int kBlockArg, int kActBitsArg, bool kQArg>
struct TileConfig : TileShape<Elem<kWidthArg, ProfileOf<kQArg>>::kPlanes,
                              ActFormat<kActBitsArg>::kPlanes, kBlockArg> {
  static constexpr int kWidth = kWidthArg;
  static constexpr int kBlock = kBlockArg;
  static constexpr int kActBits = kActBitsArg;
  static constexpr bool kQ = kQArg;
  using Act = ActFormat<kActBits>;
  using PassPolicy = Pass<kActBits>;
  using Weights = Elem<kWidth, ProfileOf<kQ>>;
  using Format = WeightOf<kWidth, kQ>;
  using Accumulator = AccumulatorOf<kActBits>;
  // The tuning of the format with the same planes: MF6-Q has two like MF8.
  static constexpr int kTuning = kQ && kWidth == 6 ? 8 : kWidth;

  static constexpr int kWeightPlanes = Weights::kPlanes;
  static constexpr int kPlaneShift = Weights::kPlaneShift;
  // Whether the parts of a block are one straight-line sequence (ptxas then
  // schedules their loads together and uses the immediate offsets) or a loop
  // (it cannot hoist the loads of one part over the previous one).
  static constexpr bool kUnrollParts =
      TileTuning<kTuning>::template UnrollParts<kBlock, kActBits>();
  static constexpr bool kWide = Format::kWideFold;
  // The blocks of 32 weights of MF4 and MF6 carry mu in their weight.
  static constexpr bool kMuFolded = kBlock == 32 && !kWide;
};

// The shared memory of a CTA.
template <class Config, bool kMf16a>
struct TileShared : OperandStage<Config> {
  uint16_t block_t[kTileRows][Config::kBlocks + 1];  // T of every block.
  int32_t table_t[16];
  int16_t lattice[Config::kQ ? 128 : 1];  // K of every code (profile Q).
  unsigned block_scale[kMf16a ? kTileRows / 32 : 1][64];
  alignas(16) uint16_t stage[kMf16a ? 2 : 1][64][kStagePad];

  // Returns T of block `block` of the row `row` of the tile.
  MF_DEVICE int WeightScale(int row, int block) const {
    return block_t[row][block];
  }
};

// Loads the weights of the chunks of the K tile at `k0` into shared memory,
// with their T and the scale bytes of the activation blocks. A thread takes
// one chunk of one row (and the scale byte of the same chunk of one token).
template <class Config, bool kMf16a>
MF_DEVICE void LoadWeights(const Args& args, TileShared<Config, kMf16a>& sm,
                           const TileOrigin& tile, unsigned k0,
                           unsigned dependency, int tid) {
  if (tid >= kTileRows * Config::kChunks) return;
  const ChunkTask task = ChunkOf<Config>(args, tile, k0, dependency, tid);
  StageScaleByte(args, sm, task);
  uint32_t w[8 * Config::kWeightPlanes] = {};
  const unsigned first_block = task.cc * Config::kBlocksPerChunk;
  uint32_t codes = 0;
  if (task.valid) {
    using Relative = RelativeCodes<Config::kBlock>;
    Config::Weights::Load(
        args.elements + ElementOffset<Config::kWidth>(args.element_stride,
                                                      task.row, task.chunk),
        sm.lattice, w);
    codes = Relative::Word(
        args.relative_codes +
            Relative::Offset(args.relative_stride, task.row, task.chunk),
        task.chunk);
  }
  MF_UNROLL
  for (int j = 0; j < Config::kBlocksPerChunk; ++j) {
    sm.block_t[task.r][first_block + j] =
        task.valid ? static_cast<uint16_t>(sm.table_t[(codes >> (4 * j)) & 15])
                   : 0;
  }
  StagePlanes<Config>(sm, task, w);
}

// Computes the 64 x 64 tile of the CTA.
template <int kWidth, int kBlock, bool kMf16a, int kActBits, bool kQ>
MF_DEVICE void GemmBody(const Args& args, unsigned tokens) {
  using Config = TileConfig<kWidth, kBlock, kActBits, kQ>;
  __shared__ TileShared<Config, kMf16a> sm;
  const int tid = static_cast<int>(threadIdx.x);
  const ThreadPos pos{tid & (kThreadsX - 1), tid / kThreadsX};
  const TileOrigin tile{blockIdx.y * kTileRows, blockIdx.x * kTileCols, tokens};
  if (tid < 16) sm.table_t[tid] = args.table_t[tid];
  if constexpr (kQ) {
    if (tid < 128) sm.lattice[tid] = args.lattice[tid];
  }
  if constexpr (kMf16a) {
    if (tid < kTileRows / 32 * 64) sm.block_scale[tid >> 6][tid & 63] = 0;
  }
  typename Config::Accumulator acc[kThreadRows][kThreadCols] = {};
  for (unsigned k0 = 0; k0 < args.cols; k0 += Config::kTileK) {
    __syncthreads();
    const unsigned dependency = k0 & args.dependency_mask;
    LoadWeights<Config, kMf16a>(args, sm, tile, k0, dependency, tid);
    LoadActivations<Config>(args, sm, tile, k0, dependency, tid);
    __syncthreads();
    MF_NO_UNROLL
    for (int chunk = 0; chunk < Config::kChunks; ++chunk) {
      if constexpr (kProbeNoCompute) {
        TouchChunk<Config>(sm, chunk, pos, acc);
      } else {
        ComputeChunk<Config>(sm, chunk, pos, acc);
      }
    }
  }
  if constexpr (kMf16a) {
    EpilogueMf16a<kThreadRows, kMf16a, TableRowScale>(args, acc, tile, tid,
                                                      sm.block_scale, sm.stage);
  } else {
    StoreStaticOutputs<TableRowScale>(args, tile, pos, acc);
  }
}

// The kernels. The tile instances that take more than 128 registers when
// ptxas chooses have launch bounds for two CTAs per SM (TileTuning).
template <int kWidth, int kBlock, bool kMf16a, int kActBits, bool kQ>
__global__ void GemmTile64x64(const Args args, unsigned tokens) {
  ProbeBegin();
  GemmBody<kWidth, kBlock, kMf16a, kActBits, kQ>(args, tokens);
  ProbeEnd(args);
}

template <int kWidth, int kBlock, bool kMf16a, int kActBits, bool kQ>
__global__ void __launch_bounds__(kTileThreads, 2) GemmTile64x64Bounded(
    const Args args, unsigned tokens) {
  ProbeBegin();
  GemmBody<kWidth, kBlock, kMf16a, kActBits, kQ>(args, tokens);
  ProbeEnd(args);
}

template <int kWidth, int kBlock, bool kMf16a, int kActBits, bool kQ>
inline void LaunchGemm(const Args& args, unsigned tokens, cudaStream_t stream) {
  using Config = TileConfig<kWidth, kBlock, kActBits, kQ>;
  const dim3 grid((tokens + kTileCols - 1) / kTileCols,
                  (args.rows + kTileRows - 1) / kTileRows);
  if constexpr (TileTuning<Config::kTuning>::template Bounded<kBlock, kMf16a,
                                                              kActBits>()) {
    GemmTile64x64Bounded<kWidth, kBlock, kMf16a, kActBits, kQ>
        <<<grid, kTileThreads, 0, stream>>>(args, tokens);
  } else {
    GemmTile64x64<kWidth, kBlock, kMf16a, kActBits, kQ>
        <<<grid, kTileThreads, 0, stream>>>(args, tokens);
  }
  MF_CUDA_CHECK(cudaGetLastError());
}

// Computes the tile kernel for `tokens` activation rows.
template <int kWidth, int kBlock, int kActBits, bool kQ>
void RunGemm(const Args& args, unsigned tokens, cudaStream_t stream) {
  if (args.out_scales != nullptr) {
    LaunchGemm<kWidth, kBlock, true, kActBits, kQ>(args, tokens, stream);
  } else {
    LaunchGemm<kWidth, kBlock, false, kActBits, kQ>(args, tokens, stream);
  }
}

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_DP4A_TILE_CUH_
