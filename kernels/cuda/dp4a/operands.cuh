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
// fold of an activation block), `kGroup` (the planes of the activations that
// one sum holds, act.cuh) and `kNarrow` (the weighting by T is a 16-bit
// multiply). A `Shared` is an OperandStage and WeightScale(row, block): the
// weight T of a block of 32 / kBlocksPerChunk elements, 1 for weights without
// blocks.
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
  // Two weight planes or three activation planes: half the K tile (the shared
  // memory of the planes and of T), and the blocks of 32 in parts of 16
  // elements (of 8 with five planes in all), so that the operands fit the
  // registers. One weight plane of blocks of 32 keeps the whole tile with three
  // activation planes (48.6 KB) and takes one part of 32.
  static constexpr bool kSplit = kWeightPlanes + kActPlanes >
                                 (kWeightPlanes == 1 && kBlock == 32 ? 4 : 3);
  static constexpr int kTileK = kSplit ? kTileKFull / 2 : kTileKFull;
  static constexpr int kChunks = kTileK / 32;
  static constexpr int kPad = kTileK + 16;
  static constexpr int kBlocks = kTileK / kBlock;
  static constexpr int kBlocksPerChunk = 32 / kBlock;
  static constexpr int kWords = kBlock / 4;
  static constexpr int kParts = kSplit && kBlock == 32 && kWeightPlanes > 1
                                    ? (kWeightPlanes + kActPlanes > 4 ? 4 : 2)
                                    : 1;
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

// Adds the dot products of part `part` of block `block` of the K tile with the
// plane `plane` of the activations to the weighted sums `s` of the thread, each
// T d 2^shift. T d is linear in d, so the parts of a block are weighted one
// after the other.
template <class Config, class Shared>
MF_DEVICE void AccumulatePart(const Shared& sm, int plane, int block, int part,
                              int shift, const ThreadPos& pos,
                              int (&s)[kThreadRows][kThreadCols]) {
  constexpr int kWords = Config::kWordsPart;
  const int e = block * Config::kBlock + 4 * kWords * part;
  uint32_t x[kThreadCols][kWords];
  MF_UNROLL
  for (int j = 0; j < kThreadCols; ++j) {
    LoadSharedWords<kWords>(&sm.acts[plane][pos.tx + 16 * j][e], x[j]);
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
      s[i][j] = Weigh<Config::kNarrow>(
          s[i][j], PlanesDot<Config::kPlaneShift>(w, x[j]), ta, shift);
    }
  }
}

// Calls `body(part)` for the parts 0 .. count - 1 of a block, as straight-line
// code or as a loop (see MfwTuning::UnrollParts).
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

// Adds the K chunk `chunk` of the tile to the accumulators. One pass per plane
// of the activations: its dot products are weighted into the sums of the
// group of planes it belongs to, and the group is folded into the accumulator
// when it is complete (the sum is linear in the planes, so the result is the
// same integer however they are grouped).
template <class Config, class Shared>
MF_DEVICE void ComputeChunk(
    const Shared& sm, int chunk, const ThreadPos& pos,
    typename Config::Accumulator (&acc)[kThreadRows][kThreadCols]) {
  constexpr int kPlanes = Config::Act::kPlanes;
  int s[kThreadRows][kThreadCols] = {};
  MF_UNROLL
  for (int plane = 0; plane < kPlanes; ++plane) {
    const int first = GroupFirst(plane, Config::kGroup);
    MF_NO_UNROLL
    for (int jb = 0; jb < Config::kBlocksPerChunk; ++jb) {
      ForEachPart<Config::kUnrollParts>(Config::kParts, [&](int part) {
        AccumulatePart<Config>(sm, plane, chunk * Config::kBlocksPerChunk + jb,
                               part, kPlaneBits * (plane - first), pos, s);
      });
    }
    if (GroupEnds(plane, Config::kGroup, kPlanes)) {
      MF_UNROLL
      for (int j = 0; j < kThreadCols; ++j) {
        const uint32_t scale_byte =
            sm.act_scales[pos.tx + kThreadsX * j][chunk];
        MF_UNROLL
        for (int i = 0; i < kThreadRows; ++i) {
          Config::Act::Fold(acc[i][j], s[i][j], scale_byte, kPlaneBits * first);
          s[i][j] = 0;
        }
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
