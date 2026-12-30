// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The blocking of the Intel kernels, shared by the formats (output
// epilogues), the arithmetic (register tiles) and the driver.
//
// A product is cut into work items. An item is a group of kRowGroup weight
// rows (one scale block of the MF16-A output) times a panel of tokens. The
// K dimension goes in blocks of kKBlock elements, each of kBlockChunks chunks
// of kChunk elements; the decoded weights of one K block (8 KB per vector of
// eight rows) stay in L1 while the tokens of the item run over them. An
// activation scale block is one chunk.
//
// The sums of an item are exact 128-bit integers (TileSums), eight rows to a
// vector: the lanes of a vector are the rows, so no sum is ever reduced
// across lanes. Lane l of a vector holds the row l of its eight rows; the
// int64 sums of a vector are stored even lanes first (SumSlot).
#ifndef MF_KERNELS_CPU_INTEL_COMMON_TILING_HPP_
#define MF_KERNELS_CPU_INTEL_COMMON_TILING_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "mf/base.hpp"

namespace mf::intel {

// The elements of a decoded chunk, and of a block of activations that
// shares one scale byte.
constexpr size_t kChunk = 32;

// The pairs of consecutive elements of a chunk.
constexpr size_t kChunkPairs = kChunk / 2;

// The elements of a K block: 16 chunks.
constexpr size_t kKBlock = 512;

// The chunks of a K block.
constexpr size_t kBlockChunks = kKBlock / kChunk;

// The rows of one vector: the int32 lanes of a 256-bit register.
constexpr size_t kVectorRows = 8;

// The 64-bit lanes that hold the multiplier mu 2^xi of an activation block.
constexpr size_t kMultiplierLanes = 4;

// The rows of a work item: one scale block of the MF16-A output.
constexpr size_t kRowGroup = 32;

// The vectors of rows of a work item.
constexpr size_t kGroupVectors = kRowGroup / kVectorRows;

// Returns the int32 words of the panel of one vector of rows over a K block of
// weights of `planes` int16 planes: one word (a pair of weights) for each of
// the eight rows, each pair of elements and each plane, the planes of a pair
// together.
constexpr size_t PanelWords(int planes) {
  return kKBlock / 2 * kVectorRows * static_cast<size_t>(planes);
}

// Returns the blocks of `block` elements in a chunk, each with a relative
// code and so a T of its own: 4, 2 or 1.
constexpr size_t ChunkBlocks(int block) {
  return kChunk / static_cast<size_t>(block);
}

// Returns the sub-blocks of a chunk that the arithmetic sums apart:
// ChunkBlocks for MF8 weights (`wide`), which are weighted by T block by
// block; 1 otherwise, where T is folded into the weights.
constexpr size_t SubBlocksOf(bool wide, int block) {
  return wide ? ChunkBlocks(block) : 1;
}

// Returns the int32 words of the panel of T vectors of one vector of rows
// over a K block: one vector of eight T per block of a chunk.
constexpr size_t ScalePanelWords(size_t chunk_blocks) {
  return kBlockChunks * chunk_blocks * kVectorRows;
}

// Returns the position in the eight int64 sums of a vector of rows of the sum
// of row `row`: the products of the even lanes (vpmuldq) come first, the
// rows 0 2 4 6, then the odd lanes, the rows 1 3 5 7 (math/dot.hpp).
constexpr size_t SumSlot(size_t row) {
  return (row & ~size_t{7}) + ((row & 1) << 2) + ((row & 7) >> 1);
}

// Returns the planes of an activation operand: 1 for MF8-A, 2 for MF16-A
// (K16 = 256 hi + lo, each plane a dot product of its own).
constexpr int PlanesOf(int act_width) { return act_width == 8 ? 1 : 2; }

// Returns whether the exact sums of a work item need 128 bits: the two planes
// of MF16-A do, and so do the two planes of MF16 weights, and the weights with
// a large lattice (MF6 and MF8 of profile Q, K up to 1440) against MF8-A, whose
// int64 sum would overflow on a row of more than 2^18 elements.
constexpr bool Sums128(int act_width, int weight_planes, bool large_lattice) {
  return act_width == 16 || weight_planes == 2 || large_lattice;
}

// A part of the output: rows [row0, row0 + rows) of the weights and tokens
// [col0, col0 + cols).
struct WorkItem {
  size_t row0;
  size_t rows;
  size_t col0;
  size_t cols;

  // Returns the vectors of eight rows that cover the rows of the item.
  [[nodiscard]] size_t RowVectors() const {
    return (rows + kVectorRows - 1) / kVectorRows;
  }
};

// The exact sums of the rows and tokens of a work item, column-major: the
// sum of row i and token j is the 128-bit integer hi[s] 2^64 + lo[s] with
// s = j kRowGroup + SumSlot(i). `hi` is null when every sum fits 64 bits
// (Sums128 is false).
struct TileSums {
  const int64_t* lo;
  const int64_t* hi;

  // Returns the sum of row `row` and token `col` of the item.
  [[nodiscard]] i128 At(size_t col, size_t row) const {
    const size_t index = col * kRowGroup + SumSlot(row);
    if (hi == nullptr) return i128{lo[index]};
    return (i128{hi[index]} << 64) | i128{static_cast<uint64_t>(lo[index])};
  }
};

// The K range of a kernel call: chunks [chunk0, chunk0 + chunks) of the rows.
struct KRange {
  size_t chunk0;
  size_t chunks;

  // Returns the index of the first pair of elements of the range.
  [[nodiscard]] size_t Pair0() const { return chunk0 * kChunkPairs; }
};

// The register tile of a kernel: `row_vectors` vectors of eight rows times
// `tokens` tokens.
struct TileShape {
  int row_vectors;
  int tokens;
};

// Returns the most tokens that one tile takes. MF8 weights (`wide`) keep
// four chains per vector in all (their sub-blocks are summed apart to be
// weighted by T), so their tiles are narrower, and so are the tiles of the
// weights of two planes (`weight_planes`, MF16), whose products with the
// planes of the activations are chains of their own.
constexpr int MaxTokens(bool wide, int act_width, int weight_planes = 1) {
  if (wide) return act_width == 8 ? 3 : 1;
  const int planes = PlanesOf(act_width) * weight_planes;
  return planes == 1 ? 4 : planes == 2 ? 3 : 2;
}

// Returns the vectors of rows of a tile of `tokens` tokens: with few tokens
// the rest of the register budget goes to vectors of rows. The budget is the
// number of (vector, token) units of the tile, divided among the planes of the
// products.
constexpr int RowVectorsFor(bool wide, int act_width, int tokens,
                            int weight_planes = 1) {
  const int units = wide ? 3 : 4;
  const int budget = units / (PlanesOf(act_width) * weight_planes);
  if (tokens == 1) {
    if (budget >= 4) return 4;
    return budget >= 2 ? 2 : 1;
  }
  if (tokens == 2) return (budget >= 4 && !wide) ? 2 : 1;
  return 1;
}

// Returns the widest tile that fits the registers for `tokens` tokens
// (at most MaxTokens of them).
constexpr TileShape TileShapeFor(bool wide, int act_width, int tokens,
                                 int weight_planes = 1) {
  const int count = std::min(tokens, MaxTokens(wide, act_width, weight_planes));
  return {RowVectorsFor(wide, act_width, count, weight_planes), count};
}

}  // namespace mf::intel

#endif  // MF_KERNELS_CPU_INTEL_COMMON_TILING_HPP_
