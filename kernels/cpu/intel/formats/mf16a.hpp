// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// MF16-A for the Intel kernels (formats/mf16a.hpp of the library): the words
// that a code gives to a kernel as an activation, and the epilogue that
// rounds the exact sums of a work item into MF16-A outputs.
#ifndef MF_KERNELS_CPU_INTEL_FORMATS_MF16A_HPP_
#define MF_KERNELS_CPU_INTEL_FORMATS_MF16A_HPP_

#include <cstddef>
#include <cstdint>

#include "kernels/cpu/intel/common/tiling.hpp"
#include "mf/base.hpp"
#include "mf/formats/mf16.hpp"
#include "mf/formats/mf16a.hpp"
#include "mf/formats/scale.hpp"
#include "mf/out.hpp"

namespace mf::intel {

// The words of an MF16-A element: two planes of the lattice integer
// K16 = 256 hi + lo, hi and lo of the sign of K16 (|hi| <= 187, |lo| <= 255),
// so that both fit the signed int16 words of DotPairs. A plane is a dot
// product of its own; the arithmetic weighs them by 2^8 (math/dot.hpp).
class Mf16aWords {
 public:
  // The int16 words that an element puts in a pair of elements.
  static constexpr int kPlanes = 2;

  // Stores the words of the element with code `code`: `pair_words` points to
  // the words of its pair of elements (2 kPlanes int16), the hi words of the
  // pair first, then the lo words; `odd` is 0 for the first element of the
  // pair and 1 for the second.
  // A member, as the words of MF8-A: the packing calls it on an object.
  // NOLINTNEXTLINE(readability-convert-member-functions-to-static)
  void Store(uint32_t code, int16_t* pair_words, size_t odd) const {
    const int32_t magnitude = static_cast<int32_t>(Mf16K(code & 0x7FFFu));
    const int32_t sign = (code & 0x8000u) != 0 ? -1 : 1;
    pair_words[odd] = static_cast<int16_t>(sign * (magnitude >> 8));
    pair_words[2 + odd] = static_cast<int16_t>(sign * (magnitude & 255));
  }
};

// Returns |v|.
inline u128 Magnitude(i128 v) {
  return v < 0 ? u128{0} - static_cast<u128>(v) : static_cast<u128>(v);
}

// Returns the largest |acc_i| Q_i of token `col` over the rows of the item:
// the scale rule takes the largest |acc_i| Q_i mt, and mt is common to the
// rows. `q` holds the row scales Q of the rows of the item.
inline u128 BlockKey(const TileSums& sums, const uint64_t (&q)[kRowGroup],
                     const WorkItem& item, size_t col) {
  u128 key = 0;
  for (size_t i = 0; i < item.rows; ++i) {
    const u128 k = Magnitude(sums.At(col, i)) * q[i];
    if (k > key) key = k;
  }
  return key;
}

// Writes the MF16-A codes of token `col` of the item with the scale byte
// `scale_byte`, and the exact values acc Q when `out` asks for them.
// `total_cols` is the number of tokens of the product.
inline void WriteCodes(const Out& out, const TileSums& sums,
                       const uint64_t (&q)[kRowGroup], const WorkItem& item,
                       size_t col, size_t total_cols, uint32_t scale_byte) {
  const size_t n = item.col0 + col;
  for (size_t i = 0; i < item.rows; ++i) {
    const i128 v = sums.At(col, i) * i128{q[i]};
    if (out.exact != nullptr) out.exact[(item.row0 + i) * total_cols + n] = v;
    out.code[n * out.ystride + item.row0 + i] =
        Mf16aCode(v * i128{out.mt}, out.E, scale_byte);
  }
}

// Writes zero codes up to the row stride and zero scale bytes up to the scale
// stride after the last output of token `n` (the padding of the last block).
inline void ZeroPadding(const Out& out, size_t total_rows, size_t n) {
  for (size_t m = total_rows; m < out.ystride; ++m) {
    out.code[n * out.ystride + m] = 0;
  }
  for (size_t b = (total_rows + kRowGroup - 1) / kRowGroup; b < out.sstride;
       ++b) {
    out.scale[n * out.sstride + b] = 0;
  }
}

// Rounds the exact sums of a work item into MF16-A outputs. The item is one
// block of at most 32 output features (consecutive rows of the weights) and
// some tokens; each token gets one scale byte, the smallest that holds the
// largest of its outputs (Mf16aNeed of the largest |acc| q mt, a 128-bit
// product), then the codes are written. `row_scales(row)` is the row scale q of
// a row of the weights (BSMF: the lattice Q of the row code; MFW: 1);
// `total_rows` and `total_cols` the size of the output.
template <class RowScales>
inline void EmitMf16a(const Out& out, const RowScales& row_scales,
                      size_t total_rows, size_t total_cols,
                      const WorkItem& item, const TileSums& sums) {
  uint64_t q[kRowGroup];
  for (size_t i = 0; i < item.rows; ++i) {
    q[i] = static_cast<uint64_t>(row_scales(item.row0 + i));
  }
  const u128 mt = Magnitude(i128{out.mt});
  const bool last_block = item.row0 + item.rows >= total_rows;
  for (size_t col = 0; col < item.cols; ++col) {
    const size_t n = item.col0 + col;
    const uint32_t scale_byte =
        Mf16aNeed(BlockKey(sums, q, item, col) * mt, out.E + 3);
    out.scale[n * out.sstride + item.row0 / kRowGroup] =
        static_cast<uint8_t>(scale_byte);
    WriteCodes(out, sums, q, item, col, total_cols, scale_byte);
    if (last_block) ZeroPadding(out, total_rows, n);
  }
}

}  // namespace mf::intel

#endif  // MF_KERNELS_CPU_INTEL_FORMATS_MF16A_HPP_
