// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The region of the elements of the weight tensors that the kernels read
// (BSMF, bsmf.hpp; MF weights, mft.hpp): codes of w bits in groups of 32
// rows, chunks of 32 elements, w dwords to a row of a chunk. The last group is
// padded with rows of zeros, the last chunk with zero codes. Element e of a
// chunk occupies the bits [e w, (e + 1) w) of the stream of its w dwords, bit
// 0 the least significant bit of dword 0, the sign the top bit of a code.
//
//   Layout kLane   the dwords of a row are together, so that a lane (a row)
//                  loads its chunk with one vector load:
//                  elements[group][chunk][row][dword]
//   Layout kDword  the dwords of one index are together, so that a vector of
//                  eight rows is one load:
//                  elements[group][chunk][dword][row]
#ifndef MF_FORMATS_ELEMENTS_HPP_
#define MF_FORMATS_ELEMENTS_HPP_

#include <cstddef>
#include <cstdint>

namespace mf {

enum class Layout : uint8_t { kLane = 0, kDword = 1 };

constexpr size_t kGroupRows = 32;
constexpr size_t kChunkElements = 32;

// Returns the index of dword `j` of the chunk `chunk` of row `row` in the
// dwords of the region of the elements, for codes of `width` bits and rows of
// `chunks` chunks.
constexpr size_t ElementDwordIndex(int width, Layout layout, size_t chunks,
                                   size_t row, size_t chunk, size_t j) {
  const size_t group = row / kGroupRows, lane = row % kGroupRows;
  const size_t base = group * chunks + chunk;
  return layout == Layout::kLane
             ? (base * kGroupRows + lane) * size_t(width) + j
             : (base * size_t(width) + j) * kGroupRows + lane;
}

// Returns the byte of the bit `bit` of the stream of a chunk of a row.
template <class Byte>
Byte* ElementByte(Byte* elem, int width, Layout layout, size_t chunks,
                  size_t row, size_t chunk, size_t bit) {
  return elem +
         4 * ElementDwordIndex(width, layout, chunks, row, chunk, bit / 32) +
         (bit % 32) / 8;
}

// Returns the code (`width` bits) of element `col` of row `row` in `elem`.
inline uint32_t ReadElementCode(const uint8_t* elem, int width, Layout layout,
                                size_t chunks, size_t row, size_t col) {
  uint32_t code = 0;
  for (int t = 0; t < width; ++t) {
    const size_t bit = (col % kChunkElements) * size_t(width) + size_t(t);
    const uint8_t* p = ElementByte(elem, width, layout, chunks, row,
                                   col / kChunkElements, bit);
    code |= uint32_t((*p >> (bit & 7)) & 1u) << t;
  }
  return code;
}

// Sets the code of element `col` of row `row` in `elem`.
inline void WriteElementCode(uint8_t* elem, int width, Layout layout,
                             size_t chunks, size_t row, size_t col,
                             uint32_t code) {
  for (int t = 0; t < width; ++t) {
    const size_t bit = (col % kChunkElements) * size_t(width) + size_t(t);
    uint8_t* p = ElementByte(elem, width, layout, chunks, row,
                             col / kChunkElements, bit);
    const uint32_t mask = 1u << (bit & 7);
    *p = uint8_t((*p & ~mask) | (((code >> t) & 1u) << (bit & 7)));
  }
}

}  // namespace mf

#endif  // MF_FORMATS_ELEMENTS_HPP_
