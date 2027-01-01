// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The GEMM tile of MF weights without blocks (formats/mfw.hpp, mfw.cuh) times
// MF8-A or MF16-A activations, for any number of activation rows (tokens). The
// geometry (geometry.cuh), the staging of the operands and the dot products
// over them (operands.cuh) and the output (epilogue.cuh) are those of the tile
// of BSMF weights (tile.cuh); this file has what is the MF weights': the
// chunk of the elements without relative codes, T = 1 and Q = 1.
//
// The weights are K 2^e: the dot product of a chunk of 32 with the planes of
// the activations of one scale block is the integer d (mu is in the planes),
// shifted by x alone, and the planes that the 32 bits of a sum hold are added
// before the shift (kGroup). The outputs are scaled by Q = 1 (UnitRowScale)
// and the significand 1; the exponent of the output is
// Args::tensor_exponent.
//
// There is no GEMV kernel for these weights: the tile runs at every N. The
// structure leaves room for one, as the BSMF GEMV kernels (pipeline.cuh): a
// kernel that reads a chunk of a row per lane through MfwFormat and the
// planes of Elem.
#ifndef MF_KERNELS_CUDA_DP4A_TILE_MFW_CUH_
#define MF_KERNELS_CUDA_DP4A_TILE_MFW_CUH_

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
#include "kernels/cuda/formats/elements.cuh"
#include "kernels/cuda/formats/mf.cuh"
#include "kernels/cuda/formats/mf16a.cuh"
#include "kernels/cuda/formats/mf8a.cuh"
#include "kernels/cuda/formats/mfw.cuh"

namespace mf::cuda::kernels {

// The sizes of the tile of a format pair, fixed at compile time. kQArg: the
// weights are of profile Q. A weight chunk of 32 elements is one block.
template <int kWidthArg, int kActBitsArg, bool kQArg>
struct MfwTileConfig : TileShape<Elem<kWidthArg, ProfileOf<kQArg>>::kPlanes,
                                 ActFormat<kActBitsArg>::kPlanes, 32> {
  static constexpr int kWidth = kWidthArg;
  static constexpr int kBlock = 32;
  static constexpr int kActBits = kActBitsArg;
  static constexpr bool kQ = kQArg;
  using Act = ActFormat<kActBits>;
  using Weights = Elem<kWidth, ProfileOf<kQ>>;
  using Accumulator = MfwAccumulator<kWidth, kActBits, kQ>;
  using Table = MfwTable<kWidth, kQ>;

  static constexpr int kWeightPlanes = Weights::kPlanes;
  static constexpr int kPlaneShift = Weights::kPlaneShift;
  static constexpr bool kUnrollParts =
      MfwTuning<kWidth>::template UnrollParts<kActBits, kQ>();
  // The planes of the activations that one sum holds (T is 1, so a dot product
  // is added as it is: no 16-bit product).
  static constexpr int kGroup = GroupPlanes(kActBits, MfwKmax<kWidth, kQ>(), 1);
  static constexpr bool kNarrow = false;

  // Returns the table of the lattice in the arguments (profile Q).
  MF_DEVICE static const typename Table::Entry* TableOf(const Args& args) {
    if constexpr (Table::kRanges) {
      return args.ranges;
    } else {
      return args.lattice;
    }
  }
};

// The shared memory of a CTA.
template <class Config, bool kMf16a>
struct MfwTileShared : OperandStage<Config> {
  // The table of the lattice (profile Q), one unused entry for profile U.
  typename Config::Table::Entry
      lattice[Config::Table::kEntries > 0 ? Config::Table::kEntries : 1];
  unsigned block_scale[kMf16a ? kTileRows / 32 : 1][64];
  alignas(16) uint16_t stage[kMf16a ? 2 : 1][64][kStagePad];

  // Returns T of block `block` of the row `row` of the tile: 1.
  MF_DEVICE int WeightScale(int /*row*/, int /*block*/) const { return 1; }
};

// Loads the weights of the chunks of the K tile at `k0` into shared memory,
// with the scale bytes of the activation blocks. A thread takes one chunk of
// one row (and the scale byte of the same chunk of one token).
template <class Config, bool kMf16a>
MF_DEVICE void LoadWeights(const Args& args, MfwTileShared<Config, kMf16a>& sm,
                           const TileOrigin& tile, unsigned k0,
                           unsigned dependency, int tid) {
  if (tid >= kTileRows * Config::kChunks) return;
  const ChunkTask task = ChunkOf<Config>(args, tile, k0, dependency, tid);
  StageScaleByte(args, sm, task);
  uint32_t w[8 * Config::kWeightPlanes] = {};
  if (task.valid) {
    Config::Weights::Load(
        args.elements + ElementOffset<Config::kWidth>(args.element_stride,
                                                      task.row, task.chunk),
        sm.lattice, w);
  }
  StagePlanes<Config>(sm, task, w);
}

// Computes the 64 x 64 tile of the CTA.
template <int kWidth, bool kMf16a, int kActBits, bool kQ>
MF_DEVICE void GemmMfwBody(const Args& args, unsigned tokens) {
  using Config = MfwTileConfig<kWidth, kActBits, kQ>;
  __shared__ MfwTileShared<Config, kMf16a> sm;
  const int tid = static_cast<int>(threadIdx.x);
  const ThreadPos pos{tid & (kThreadsX - 1), tid / kThreadsX};
  const TileOrigin tile{blockIdx.y * kTileRows, blockIdx.x * kTileCols, tokens};
  if constexpr (kQ) {
    if (tid < Config::Table::kEntries) {
      sm.lattice[tid] = Config::TableOf(args)[tid];
    }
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
    EpilogueMf16a<kThreadRows, kMf16a, UnitRowScale>(args, acc, tile, tid,
                                                     sm.block_scale, sm.stage);
  } else {
    StoreStaticOutputs<UnitRowScale>(args, tile, pos, acc);
  }
}

// The kernels. The tile instances that take more than 128 registers when
// ptxas chooses have launch bounds for two CTAs per SM (MfwTuning).
template <int kWidth, bool kMf16a, int kActBits, bool kQ>
__global__ void GemmMfwTile64x64(const Args args, unsigned tokens) {
  ProbeBegin();
  GemmMfwBody<kWidth, kMf16a, kActBits, kQ>(args, tokens);
  ProbeEnd(args);
}

template <int kWidth, bool kMf16a, int kActBits, bool kQ>
__global__ void __launch_bounds__(kTileThreads, 2) GemmMfwTile64x64Bounded(
    const Args args, unsigned tokens) {
  ProbeBegin();
  GemmMfwBody<kWidth, kMf16a, kActBits, kQ>(args, tokens);
  ProbeEnd(args);
}

template <int kWidth, bool kMf16a, int kActBits, bool kQ>
inline void LaunchGemmMfw(const Args& args, unsigned tokens,
                          cudaStream_t stream) {
  const dim3 grid((tokens + kTileCols - 1) / kTileCols,
                  (args.rows + kTileRows - 1) / kTileRows);
  if constexpr (MfwTuning<kWidth>::template Bounded<kActBits, kQ>()) {
    GemmMfwTile64x64Bounded<kWidth, kMf16a, kActBits, kQ>
        <<<grid, kTileThreads, 0, stream>>>(args, tokens);
  } else {
    GemmMfwTile64x64<kWidth, kMf16a, kActBits, kQ>
        <<<grid, kTileThreads, 0, stream>>>(args, tokens);
  }
  MF_CUDA_CHECK(cudaGetLastError());
}

// Computes the tile kernel for `tokens` activation rows.
template <int kWidth, int kActBits, bool kQ>
void RunGemmMfw(const Args& args, unsigned tokens, cudaStream_t stream) {
  if (args.out_scales != nullptr) {
    LaunchGemmMfw<kWidth, true, kActBits, kQ>(args, tokens, stream);
  } else {
    LaunchGemmMfw<kWidth, false, kActBits, kQ>(args, tokens, stream);
  }
}

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_DP4A_TILE_MFW_CUH_
