// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The MF16-A epilogue of the GEMM tile (the output format: mf16a.cuh).
//
// A thread (tx = tid & 15, ty = tid >> 4) holds the exact sums of the rows
// ty + 16 i, i < kRows, and of the columns tx + 16 j, j < 4, of its CTA tile.
// The rows 32 b .. 32 b + 31 of the tile (a scale block) are i = 2 b, 2 b + 1
// of all 16 values of ty, which are 8 warps (a warp has two ty, the lanes xor
// 16). Per column the scale byte of a block is the maximum of the bytes its 32
// rows need: the two rows of the thread, the lane xor 16, and an atomic
// maximum in shared memory over the warps. The codes are then rounded from
// the registers into a shared tile [column][row] and stored as 16-byte
// vectors (8 rows of one token, contiguous in Y[n][m]). Rows past the last
// one are zero codes and absent in the maximum.
#ifndef MF_KERNELS_CUDA_DP4A_EPILOGUE_CUH_
#define MF_KERNELS_CUDA_DP4A_EPILOGUE_CUH_

#include <cstdint>

#include "kernels/cuda/common/args.hpp"
#include "kernels/cuda/common/limbs.cuh"
#include "kernels/cuda/common/portability.cuh"
#include "kernels/cuda/dp4a/geometry.cuh"
#include "kernels/cuda/formats/mf16.cuh"
#include "kernels/cuda/formats/mf16a.cuh"

namespace mf::cuda::kernels {

// The halfwords per column of the staging tile (80 bytes).
constexpr int kStagePad = 40;

// The scale Q of the weight row `row` that an output takes, as a policy of the
// epilogue: the lattice of the row codes for BSMF weights, 1 for weights
// without a row scale (MFW).
struct TableRowScale {
  MF_DEVICE static uint32_t Of(const Args& args, unsigned row) {
    return static_cast<uint32_t>(args.table_q[args.row_codes[row]]);
  }
};

struct UnitRowScale {
  MF_DEVICE static uint32_t Of(const Args& /*unused*/, unsigned /*unused*/) {
    return 1u;
  }
};

// The products |acc| Q |mt| of the outputs of one thread in a scale block:
// two rows, four columns.
struct BlockProducts {
  SignedProduct p[2][4];
};

// Forms the products of the scale block `block` and folds the scale byte each
// column needs into `block_scale[block]` (an atomic maximum).
template <int kRows, class Accumulator>
MF_DEVICE void FindScaleBytes(const Args& args,
                              const Accumulator (&acc)[kRows][4],
                              const RowTensor (&row_tensor)[kRows], int block,
                              const TileOrigin& tile, int tid,
                              unsigned (*block_scale)[64],
                              BlockProducts& products) {
  const unsigned tx = static_cast<unsigned>(tid) & 15;
  MF_UNROLL
  for (int j = 0; j < 4; ++j) {
    // The larger magnitude of the two rows: the byte is monotone in it.
    U128 key{0, 0, 0, 0};
    MF_UNROLL
    for (int ii = 0; ii < 2; ++ii) {
      const int i = 2 * block + ii;
      products.p[ii][j] = ScaleOutput(acc[i][j], row_tensor[i]);
      const bool in_range =
          tile.col0 + tx + static_cast<unsigned>(16 * j) < tile.tokens;
      if (in_range && IsGreater(products.p[ii][j].magnitude, key)) {
        key = products.p[ii][j].magnitude;
      }
    }
    uint32_t byte = ScaleByteNeeded(key, args.tensor_exponent + 3);
    byte = max(byte, __shfl_xor_sync(0xFFFFFFFFu, byte, 16));
    if ((tid & 16) == 0)
      atomicMax(&block_scale[block][tx + static_cast<unsigned>(16 * j)], byte);
  }
}

// Rounds the products of the scale block `block` under the scale bytes of
// `block_scale`, stages the codes in shared memory and stores them (and the
// exact values on request). Ends with a barrier that frees the staging tile.
template <int kRows, class Accumulator>
MF_DEVICE void RoundAndStore(const Args& args,
                             const Accumulator (&acc)[kRows][4],
                             const uint32_t (&row_scale)[kRows], int block,
                             const TileOrigin& tile, int tid,
                             const BlockProducts& products,
                             unsigned (*block_scale)[64],
                             uint16_t (*stage)[64][kStagePad]) {
  const unsigned tx = static_cast<unsigned>(tid) & 15,
                 ty = static_cast<unsigned>(tid >> 4);
  uint16_t(*y)[kStagePad] = stage[block & 1];
  MF_UNROLL
  for (int j = 0; j < 4; ++j) {
    const unsigned column = tile.col0 + tx + static_cast<unsigned>(16 * j);
    const uint32_t scale_byte =
        block_scale[block][tx + static_cast<unsigned>(16 * j)];
    MF_UNROLL
    for (int ii = 0; ii < 2; ++ii) {
      const int i = 2 * block + ii;
      const unsigned row = tile.row0 + ty + static_cast<unsigned>(16 * i);
      const bool valid = row < args.rows && column < tile.tokens;
      y[tx + static_cast<unsigned>(16 * j)]
       [ty + static_cast<unsigned>(16 * ii)] =
           valid
               ? RoundMf16A(products.p[ii][j], args.tensor_exponent, scale_byte)
               : uint16_t{0};
      if (valid && args.exact_hi != nullptr) {
        StoreOutput<true>(args, row * args.out_stride + column, acc[i][j],
                          row_scale[i]);
      }
    }
  }
  __syncthreads();
  const unsigned t = static_cast<unsigned>(tid);
  const unsigned token = tile.col0 + (t >> 2), q = t & 3;
  const unsigned first_row =
      tile.row0 + static_cast<unsigned>(32 * block) + 8 * q;
  if (token < tile.tokens && first_row < args.rows) {
    // The offset stays far below 2^32: a 32-bit multiply is enough.
    // NOLINTBEGIN(bugprone-implicit-widening-of-multiplication-result)
    *reinterpret_cast<uint4*>(args.codes + token * args.code_stride +
                              first_row) =
        *reinterpret_cast<const uint4*>(&y[t >> 2][8 * q]);
    // NOLINTEND(bugprone-implicit-widening-of-multiplication-result)
  }
}

// Writes the MF16-A output of a CTA tile of kRows x 4 sums per thread, the rows
// scaled by `RowScale`. `kOutputIsMf16a` only makes the call depend on a
// template parameter of the kernel, so that the kernels without MF16-A output
// do not instantiate it.
template <int kRows, bool kOutputIsMf16a, class RowScale, class Accumulator>
MF_DEVICE void EpilogueMf16a(const Args& args,
                             const Accumulator (&acc)[kRows][4],
                             const TileOrigin& tile, int tid,
                             unsigned (*block_scale)[64],
                             uint16_t (*stage)[64][kStagePad]) {
  static_assert(kOutputIsMf16a, "the MF16-A epilogue");
  uint32_t row_scale[kRows];    // Q of the rows, 0 past the last one.
  RowTensor row_tensor[kRows];  // Q mt of the rows.
  MF_UNROLL
  for (int i = 0; i < kRows; ++i) {
    const unsigned row = tile.row0 + (static_cast<unsigned>(tid) >> 4) +
                         static_cast<unsigned>(16 * i);
    row_scale[i] = row < args.rows ? RowScale::Of(args, row) : 0u;
    row_tensor[i] = RowTensorOf(args, row_scale[i]);
  }
  MF_UNROLL
  for (int block = 0; block < kRows / 2; ++block) {
    // Filled by the call below.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
    BlockProducts products;
    FindScaleBytes(args, acc, row_tensor, block, tile, tid, block_scale,
                   products);
    __syncthreads();
    const unsigned column = tile.col0 + static_cast<unsigned>(tid);
    const unsigned first_row = tile.row0 + static_cast<unsigned>(32 * block);
    if (tid < 64 && column < tile.tokens && first_row < args.rows) {
      StoreScaleByte(args, column, first_row / 32, block_scale[block][tid]);
    }
    RoundAndStore(args, acc, row_scale, block, tile, tid, products, block_scale,
                  stage);
  }
}

// Stores the static MF16 outputs (and the exact values on request) of a CTA
// tile of kThreadRows x kThreadCols sums per thread, the rows scaled by
// `RowScale`.
template <class RowScale, class Accumulator>
MF_DEVICE void StoreStaticOutputs(
    const Args& args, const TileOrigin& tile, const ThreadPos& pos,
    const Accumulator (&acc)[kThreadRows][kThreadCols]) {
  MF_UNROLL
  for (int i = 0; i < kThreadRows; ++i) {
    const unsigned row = tile.row0 + static_cast<unsigned>(pos.ty + 16 * i);
    if (row >= args.rows) continue;
    const uint32_t q = RowScale::Of(args, row);
    MF_UNROLL
    for (int j = 0; j < kThreadCols; ++j) {
      const unsigned column =
          tile.col0 + static_cast<unsigned>(pos.tx + kThreadsX * j);
      if (column >= tile.tokens) continue;
      StoreOutput(args, row * args.out_stride + column, acc[i][j], q);
    }
  }
}

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_DP4A_EPILOGUE_CUH_
