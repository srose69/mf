// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The operands of the GEMM tile (tile.cuh for BSMF weights, tile_mfw.cuh for
// MF weights) in shared memory, and the dot products over them: what does not
// depend on the format of the weights beyond its planes.
//
// A CTA of 256 threads computes 64 x 64 outputs, 4 x 4 per thread. K goes
// through shared memory in tiles of 128 elements (64 when the planes of the
// operands need the room: two weight planes or three activation planes). A
// thread stages one chunk of 32 elements of one weight row (and the scale byte
// of the same chunk of one token), and takes part in staging the planes of the
// activations; the dot products then run over shared memory.
//
// The formats are the policies of the body. A `Config` has the planes and the
// shape of the K tile (TileShape), `Act` (ActFormat: the accumulator and the
// fold of an activation block), `PassPolicy` (Pass: the dp4a form of a pass),
// `Format` (the weighting of the weights) and the flags kMuFolded and kWide. A
// `Shared` is an OperandStage and WeightScale(row, block): the weight T of a
// block of 32 / kBlocksPerChunk elements, 1 for weights without blocks.
#ifndef MF_KERNELS_CUDA_DP4A_OPERANDS_CUH_
#define MF_KERNELS_CUDA_DP4A_OPERANDS_CUH_

#include <cstdint>

#include "kernels/cuda/common/args.hpp"
#include "kernels/cuda/common/load.cuh"
#include "kernels/cuda/common/portability.cuh"
#include "kernels/cuda/common/wide.cuh"
#include "kernels/cuda/dp4a/dot.cuh"
#include "kernels/cuda/dp4a/geometry.cuh"

namespace mf::cuda::kernels {

// The shape of the K tile for weights of `kWeightPlanes` planes, activations
// of `kActPlanes` planes and weight blocks of `kBlock` elements (32 for
// weights without blocks).
template <int kWeightPlanes, int kActPlanes, int kBlock>
struct TileShape {
  // Two weight planes or three activation planes: half the K tile, and the
  // blocks of 32 in parts of 16 elements (of 8 with five planes in all), so
  // that the operands fit the registers.
  static constexpr bool kSplit = kWeightPlanes + kActPlanes > 3;
  static constexpr int kTileK = kSplit ? kTileKFull / 2 : kTileKFull;
  static constexpr int kChunks = kTileK / 32;
  static constexpr int kPad = kTileK + 16;
  static constexpr int kBlocks = kTileK / kBlock;
  static constexpr int kBlocksPerChunk = 32 / kBlock;
  static constexpr int kWords = kBlock / 4;
  static constexpr int kParts =
      kSplit && kBlock == 32 ? (kWeightPlanes + kActPlanes > 4 ? 4 : 2) : 1;
  static constexpr int kWordsPart = kWords / kParts;
};

// The staged operands: the planes of the weights and of the activations of
// the K tile, and the scale bytes of the activation blocks of its chunks.
template <class Config>
struct OperandStage {
  alignas(16) int8_t weights[Config::kWeightPlanes][kTileRows][Config::kPad];
  alignas(16) int8_t acts[Config::Act::kPlanes][kTileCols][Config::kPad];
  uint8_t act_scales[kTileCols][4];
};

// The chunk a thread stages: its slot (row r of the tile, chunk cc of the K
// tile), the weight row and the token, and whether the chunk is inside the row.
struct ChunkTask {
  unsigned r, cc, chunk, row, token;
  bool valid;
};

// Returns the chunk that thread `tid` stages for the K tile at `k0`. The rows
// and tokens take `dependency` (0, from the mask of the arguments): their
// addresses are formed again for every K tile instead of being held, a few
// registers each, through the arithmetic of the tile.
template <class Config>
MF_DEVICE ChunkTask ChunkOf(const Args& args, const TileOrigin& tile,
                            unsigned k0, unsigned dependency, int tid) {
  ChunkTask task{};
  task.r = static_cast<unsigned>(tid / Config::kChunks);
  task.cc = static_cast<unsigned>(tid % Config::kChunks);
  task.chunk = k0 / 32 + task.cc;
  task.row = min(tile.row0 + task.r + dependency, args.rows - 1);
  task.token = min(tile.col0 + task.r + dependency, tile.tokens - 1);
  task.valid = task.chunk < args.cols / 32;
  return task;
}

// Stores the scale byte of the activation block of the chunk of `task` (0
// outside the row).
template <class Shared>
MF_DEVICE void StageScaleByte(const Args& args, Shared& sm,
                              const ChunkTask& task) {
  const unsigned offset = task.token * args.act_scale_stride + task.chunk;
  sm.act_scales[task.r][task.cc] =
      task.valid ? static_cast<uint8_t>(LoadByte(args.act_scales + offset)) : 0;
}

// Stores the planes `w` of the weights of the chunk of `task`, 32 bytes per
// plane.
template <class Config, class Shared>
MF_DEVICE void StagePlanes(Shared& sm, const ChunkTask& task,
                           const uint32_t (&w)[8 * Config::kWeightPlanes]) {
  MF_UNROLL
  for (int p = 0; p < Config::kWeightPlanes; ++p) {
    int8_t* dest = &sm.weights[p][task.r][task.cc * 32];
    *reinterpret_cast<uint4*>(dest) =
        make_uint4(w[8 * p], w[8 * p + 1], w[8 * p + 2], w[8 * p + 3]);
    *reinterpret_cast<uint4*>(dest + 16) =
        make_uint4(w[8 * p + 4], w[8 * p + 5], w[8 * p + 6], w[8 * p + 7]);
  }
}

// Loads the planes of the activations of the K tile at `k0` into shared
// memory: 64 tokens x kTileK int8 of every plane, 16 bytes per task.
template <class Config, class Shared>
MF_DEVICE void LoadActivations(const Args& args, Shared& sm,
                               const TileOrigin& tile, unsigned k0,
                               unsigned dependency, int tid) {
  constexpr int kTasks = kTileCols * Config::kTileK / 16 / kTileThreads;
  constexpr int kPerToken = Config::kTileK / 16;
  MF_UNROLL
  for (int t = 0; t < kTasks; ++t) {
    const int task = tid + t * kTileThreads;
    const int j = task / kPerToken, q = task % kPerToken;
    const unsigned token =
        min(tile.col0 + static_cast<unsigned>(j) + dependency, tile.tokens - 1);
    const unsigned k = k0 + static_cast<unsigned>(q) * 16;
    const unsigned offset = token * args.cols + k;
    MF_UNROLL
    for (int p = 0; p < Config::Act::kPlanes; ++p) {
      uint32_t v[4] = {};
      if (k < args.cols) LoadGlobalWords<4>(PlanePointer(args, p) + offset, v);
      *reinterpret_cast<uint4*>(&sm.acts[p][j][q * 16]) =
          make_uint4(v[0], v[1], v[2], v[3]);
    }
  }
}

// Adds the dot products of part `part` of block `block` of the K tile to the
// weighted sums `s` of the thread, for the planes of pass `pass`. T d is
// linear in d, so the parts of a block are weighted one after the other.
template <class Config, class Shared>
MF_DEVICE void AccumulatePart(const Shared& sm, int pass, int block, int part,
                              const ThreadPos& pos,
                              const int (&mu)[kThreadCols],
                              int (&s)[kThreadRows][kThreadCols]) {
  using P = typename Config::PassPolicy;
  constexpr int kWords = Config::kWordsPart;
  const int e = block * Config::kBlock + 4 * kWords * part;
  typename P::template Operand<kWords> x[kThreadCols];
  MF_UNROLL
  for (int j = 0; j < kThreadCols; ++j) {
    MF_UNROLL
    for (int k = 0; k < P::kPlanes; ++k) {
      LoadSharedWords<kWords>(&sm.acts[P::First(pass) + k][pos.tx + 16 * j][e],
                              x[j].planes[k]);
    }
  }
  MF_UNROLL
  for (int i = 0; i < kThreadRows; ++i) {
    uint32_t w[Config::kWeightPlanes][kWords];
    MF_UNROLL
    for (int p = 0; p < Config::kWeightPlanes; ++p) {
      LoadSharedWords<kWords>(&sm.weights[p][pos.ty + 16 * i][e], w[p]);
    }
    const int ta = sm.WeightScale(pos.ty + 16 * i, block);
    MF_UNROLL
    for (int j = 0; j < kThreadCols; ++j) {
      const int tj = Config::kMuFolded ? ta * mu[j] : ta;
      s[i][j] =
          P::template Dot<typename Config::Format, Config::kPlaneShift,
                          Config::kWeightPlanes, kWords>(s[i][j], w, x[j], tj);
    }
  }
}

// Calls `body(part)` for the parts 0 .. count - 1 of a block, as straight-line
// code or as a loop (see TileTuning::UnrollParts).
template <bool kUnroll, class Body>
MF_DEVICE void ForEachPart(int count, Body body) {
  if constexpr (kUnroll) {
    MF_UNROLL
    for (int part = 0; part < count; ++part) body(part);
  } else {
    MF_NO_UNROLL
    for (int part = 0; part < count; ++part) body(part);
  }
}

// Adds the K chunk `chunk` of the tile to the accumulators. One pass per
// group of activation planes that is weighted apart: its sums are folded into
// the accumulator when it is complete (the sum is linear in the planes, so
// the result is the same integer however they are grouped).
template <class Config, class Shared>
MF_DEVICE void ComputeChunk(
    const Shared& sm, int chunk, const ThreadPos& pos,
    typename Config::Accumulator (&acc)[kThreadRows][kThreadCols]) {
  int mu[kThreadCols];
  MF_UNROLL
  for (int j = 0; j < kThreadCols; ++j) {
    mu[j] = 8 + (sm.act_scales[pos.tx + kThreadsX * j][chunk] & 7);
  }
  MF_UNROLL
  for (int pass = 0; pass < Config::Act::kPasses; ++pass) {
    int s[kThreadRows][kThreadCols] = {};
    MF_NO_UNROLL
    for (int jb = 0; jb < Config::kBlocksPerChunk; ++jb) {
      ForEachPart<Config::kUnrollParts>(Config::kParts, [&](int part) {
        AccumulatePart<Config>(sm, pass, chunk * Config::kBlocksPerChunk + jb,
                               part, pos, mu, s);
      });
    }
    MF_UNROLL
    for (int j = 0; j < kThreadCols; ++j) {
      const uint32_t scale_byte = sm.act_scales[pos.tx + kThreadsX * j][chunk];
      MF_UNROLL
      for (int i = 0; i < kThreadRows; ++i) {
        Config::Act::template Fold<Config::kWide, Config::kMuFolded>(
            acc[i][j], s[i][j], scale_byte, pass);
      }
    }
  }
}

// Replaces ComputeChunk in the probe build without the compute: one xor of
// the staged operands, so that the loads and the staging are not dead code.
template <class Config, class Shared>
MF_DEVICE void TouchChunk(
    const Shared& sm, int chunk, const ThreadPos& pos,
    typename Config::Accumulator (&acc)[kThreadRows][kThreadCols]) {
  const uint32_t w =
      *reinterpret_cast<const uint32_t*>(&sm.weights[0][pos.ty][chunk * 32]);
  const uint32_t x =
      *reinterpret_cast<const uint32_t*>(&sm.acts[0][pos.tx][chunk * 32]);
  AddShifted(acc[0][0], static_cast<int>(w ^ x ^ sm.WeightScale(pos.ty, chunk)),
             0);
}

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_DP4A_OPERANDS_CUH_
