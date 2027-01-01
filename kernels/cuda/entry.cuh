// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The choice of the kernels for a product of one format of the weights and of
// the activations (host code). The GEMM tile computes the first activation
// rows (tokens), the GEMV kernels the last ones in groups of 8 from the end of
// the product. A group costs about the same at every number of tokens (at 8
// the GEMV kernels are bound by arithmetic, not by the weights they read
// again for every group), and so does a pass of the tile over 32 tokens, full
// or not. With G = GemvGroups<kWidth>::Count groups running faster than such
// a pass, the groups take all tokens up to 8 G, and otherwise the r tokens
// after the last full pass when ceil(r / 8) <= G.
//
// The kernels index every buffer with 32 bits: a product whose weights,
// activations or outputs reach kIndexLimit bytes (elements) is cut into
// pieces of weight rows (multiples of 64, so of the scale block of 32) and of
// activation rows that stay below it, each piece a product of its own that
// starts at a 64-bit pointer.
//
// An instance file of the build (kernels/cuda/instances.cmake) includes the
// headers of the formats and of the algorithm before this file.
#ifndef MF_KERNELS_CUDA_ENTRY_CUH_
#define MF_KERNELS_CUDA_ENTRY_CUH_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "kernels/cuda/common/args.hpp"
#include "kernels/cuda/dp4a/tuning.cuh"

namespace mf::cuda::kernels {

// Returns the number of tokens that the GEMV kernels take (some of them only
// if MayUseGemv(tokens)).
template <int kWidth, int kBlock>
unsigned GemvTokens(unsigned tokens) {
  const unsigned groups =
      static_cast<unsigned>(GemvGroups<kWidth>::Count(kBlock));
  const unsigned rest = tokens % kTilePassTokens;
  // With one group the two bounds are one.
  // NOLINTNEXTLINE(misc-redundant-expression)
  if (tokens <= 8 || tokens <= 8 * groups) return tokens;
  return rest != 0 && (rest + 7) / 8 <= groups ? rest : 0;
}

// Returns the arguments of the tokens n0 .. as a product of their own: the
// activations, their scale bytes and the outputs start at row (or column) n0.
inline Args TokenArgs(Args a, size_t n0) {
  if (a.plane0 != nullptr) {
    a.plane0 += n0 * a.cols;
    a.plane1 += n0 * a.cols;
  }
  if (a.act_codes != nullptr) a.act_codes += n0 * a.act_code_stride;
  a.act_scales += n0 * a.act_scale_stride;
  if (a.exact_hi != nullptr) {
    a.exact_hi += n0;
    a.exact_lo += n0;
  }
  if (a.out_scales != nullptr) {
    a.codes += n0 * a.code_stride;
    a.out_scales += n0 * a.scale_stride_out;
  } else {
    a.codes += n0;
  }
  return a;
}

// Returns the arguments of the weight rows m0 .. m0 + rows - 1 (m0 a multiple
// of 32) as a product of their own: the weights, the row codes and the
// outputs start at row (or code) m0. The strides of the outputs stay those of
// the whole product; `codes_left` and `scales_left` count what is left of a
// row of Y from here.
inline Args WeightRowArgs(Args a, size_t m0, unsigned rows) {
  a.elements += m0 * a.element_stride;
  if (a.row_codes != nullptr) {  // MF weights have no relative or row codes.
    a.relative_codes += m0 * a.relative_stride;
    a.row_codes += m0;
  }
  if (a.exact_hi != nullptr) {
    a.exact_hi += m0 * a.out_stride;
    a.exact_lo += m0 * a.out_stride;
  }
  if (a.out_scales != nullptr) {
    a.codes += m0;
    a.out_scales += m0 / 32;
    a.codes_left -= static_cast<unsigned>(m0);
    a.scales_left -= static_cast<unsigned>(m0 / 32);
  } else {
    a.codes += m0 * a.out_stride;
  }
  a.rows = rows;
  return a;
}

// Runs the GEMV kernel for `tokens` (1 .. 8) activation rows.
template <int kWidth, int kBlock, int kActBits>
void DispatchGemv(const Args& args, unsigned tokens, int rows_per_warp,
                  cudaStream_t stream) {
  if (rows_per_warp == 0) {
    rows_per_warp = GemvTuning<kWidth>::RowsPerWarp(
        kBlock, static_cast<int>(tokens), kActBits);
  }
  switch (tokens) {
    case 1:
      return RunGemv<kWidth, kBlock, 1, kActBits>(args, rows_per_warp, stream);
    case 2:
      return RunGemv<kWidth, kBlock, 2, kActBits>(args, rows_per_warp, stream);
    case 3:
      return RunGemv<kWidth, kBlock, 3, kActBits>(args, rows_per_warp, stream);
    case 4:
      return RunGemv<kWidth, kBlock, 4, kActBits>(args, rows_per_warp, stream);
    case 5:
      return RunGemv<kWidth, kBlock, 5, kActBits>(args, rows_per_warp, stream);
    case 6:
      return RunGemv<kWidth, kBlock, 6, kActBits>(args, rows_per_warp, stream);
    case 7:
      return RunGemv<kWidth, kBlock, 7, kActBits>(args, rows_per_warp, stream);
    default:
      return RunGemv<kWidth, kBlock, 8, kActBits>(args, rows_per_warp, stream);
  }
}

// Computes the product for the `tokens` activation rows of a piece: the tile
// for the first ones and the GEMV kernels on groups of 8 for the last
// GemvTokens. `tile_only` takes the tile for all of them, as does profile Q
// (kQ), which has no GEMV kernels.
template <int kWidth, int kBlock, int kActBits, bool kQ>
void GemmPiece(const Args& args, unsigned tokens, int rows_per_warp,
               bool tile_only, cudaStream_t stream) {
  // Without planes (activations borrowed as packed codes) the GEMV kernels
  // have nothing to read: the tile takes every token.
  if (args.plane0 == nullptr) {
    RunGemm<kWidth, kBlock, kActBits, kQ>(args, tokens, stream);
    return;
  }
  if constexpr (kQ) {
    RunGemm<kWidth, kBlock, kActBits, kQ>(args, tokens, stream);
  } else {
    const unsigned gemv = tile_only ? 0 : GemvTokens<kWidth, kBlock>(tokens);
    const unsigned tile_tokens = tokens - gemv;
    if (tile_tokens != 0) {
      RunGemm<kWidth, kBlock, kActBits, kQ>(args, tile_tokens, stream);
    }
    for (unsigned n0 = tile_tokens; n0 < tokens; n0 += 8) {
      DispatchGemv<kWidth, kBlock, kActBits>(TokenArgs(args, n0),
                                             std::min(8u, tokens - n0),
                                             rows_per_warp, stream);
    }
  }
}

// Returns the largest number of weight rows (tokens) of a piece, a multiple
// of 64, such that whatever a kernel indexes of the piece stays below `limit`:
// `per_row` units a row, and `slack` rows after the last one that a GEMV warp
// reads.
inline size_t PieceRows(uint64_t limit, uint64_t per_row, uint64_t slack = 0,
                        uint64_t quantum = 64) {
  const uint64_t rows = limit / std::max<uint64_t>(per_row, 1);
  return rows > slack ? static_cast<size_t>((rows - slack) / quantum * quantum)
                      : 0;
}

// The rows after the last weight row that the kernels read: the padding of the
// last group of 32 rows.
constexpr uint64_t kRowSlack = 31;

// Calls `piece(piece_args, piece_tokens)` for the pieces of the product of the
// `tokens` activation rows that the 32-bit indexes of the kernels reach.
// `limit` is the number of bytes or elements of a piece: kIndexLimit unless a
// test lowers it.
template <class Piece>
void ForEachPiece(const Args& args, size_t tokens, uint64_t limit,
                  const Piece& piece) {
  const size_t rows = args.rows;
  size_t weight_piece = PieceRows(limit, args.element_stride, kRowSlack);
  // GEMM maps tiles of 32 or 64 weight rows to grid.y (at most 65535).
  weight_piece = std::min(weight_piece, size_t{32767} * 64);
  size_t token_piece = std::min(PieceRows(limit, args.cols),
                                PieceRows(limit, args.act_scale_stride));
  if (args.act_codes != nullptr) {
    token_piece =
        std::min(token_piece, PieceRows(limit, args.act_code_stride, 0, 32));
  }
  if (args.out_scales == nullptr || args.exact_hi != nullptr) {
    weight_piece = std::min(weight_piece, PieceRows(limit, args.out_stride));
  }
  if (args.out_scales != nullptr) {
    token_piece = std::min({token_piece, PieceRows(limit, args.code_stride),
                            PieceRows(limit, args.scale_stride_out)});
  }
  if (weight_piece == 0 || token_piece == 0) {
    throw std::invalid_argument(
        "mf::cuda::Gemm:a row of the weights, the activations or the outputs "
        "is too long for the 32-bit indexes of the kernels");
  }
  for (size_t m0 = 0; m0 < rows; m0 += weight_piece) {
    const unsigned piece_rows =
        static_cast<unsigned>(std::min(weight_piece, rows - m0));
    const Args weights = WeightRowArgs(args, m0, piece_rows);
    for (size_t n0 = 0; n0 < tokens; n0 += token_piece) {
      const unsigned piece_tokens =
          static_cast<unsigned>(std::min(token_piece, tokens - n0));
      piece(TokenArgs(weights, n0), piece_tokens);
    }
  }
}

// Computes the product of the `tokens` activation rows of BSMF weights in
// pieces (ForEachPiece).
template <int kWidth, int kBlock, int kActBits, bool kQ>
void Gemm(const Args& args, size_t tokens, int rows_per_warp, bool tile_only,
          cudaStream_t stream, uint64_t limit = kIndexLimit) {
  ForEachPiece(args, tokens, limit, [&](const Args& piece, unsigned count) {
    GemmPiece<kWidth, kBlock, kActBits, kQ>(piece, count, rows_per_warp,
                                            tile_only, stream);
  });
}

// Computes the product of the `tokens` activation rows of MF weights of width
// kWidth in pieces: the tile at every number of tokens.
template <int kWidth, int kActBits, bool kQ>
void GemmMfw(const Args& args, size_t tokens, cudaStream_t stream,
             uint64_t limit = kIndexLimit) {
  ForEachPiece(args, tokens, limit, [&](const Args& piece, unsigned count) {
    RunGemmMfw<kWidth, kActBits, kQ>(piece, count, stream);
  });
}

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_ENTRY_CUH_
