// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The geometry of the GEMM tile (tile.cuh, tile_mfw.cuh), shared by the staging
// of the operands (operands.cuh) and the epilogue (epilogue.cuh): a CTA of 256
// threads computes 64 x 64 outputs, 4 x 4 per thread. A thread (tx = tid & 15,
// ty = tid >> 4) holds the outputs of the rows ty + 16 i and of the columns
// (tokens) tx + 16 j of the tile.
#ifndef MF_KERNELS_CUDA_DP4A_GEOMETRY_CUH_
#define MF_KERNELS_CUDA_DP4A_GEOMETRY_CUH_

namespace mf::cuda::kernels {

constexpr int kTileRows = 64;      // Weight rows of a CTA tile.
constexpr int kTileCols = 64;      // Tokens of a CTA tile.
constexpr int kTileKFull = 128;    // Elements of K per tile.
constexpr int kThreadRows = 4;     // Outputs of a thread, along the rows.
constexpr int kThreadCols = 4;     // Outputs of a thread, along the tokens.
constexpr int kTileThreads = 256;  // Threads of a CTA.
constexpr int kThreadsX = 16;      // Threads along the tokens.

struct ThreadPos {
  int tx, ty;
};

// The position of a CTA tile: its first weight row and first token, and the
// number of tokens of the product.
struct TileOrigin {
  unsigned row0, col0, tokens;
};

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_DP4A_GEOMETRY_CUH_
