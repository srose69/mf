// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// A vector of eight weight rows of a tensor in layout kDword
// (mf/formats/elements.hpp): the addresses of its dwords, and of its relative
// codes for BSMF.
//
// A chunk of a group of 32 rows is w dword vectors, one per dword index, 128
// bytes each. The eight rows of a vector take 32 bytes of each: one load of
// dword j is dword j of the eight rows, one row to a lane. This is all of an MF
// weight tensor (ElementRows). The relative codes of BSMF are in units, 32 rows
// apart: a unit is the u16 of a chunk (b = 8), the byte of a chunk (b = 16) or
// the byte of two chunks (b = 32, the even chunk in the low nibble); the eight
// rows are contiguous in a unit (RowVector).
#ifndef MF_KERNELS_CPU_INTEL_COMMON_ROW_HPP_
#define MF_KERNELS_CPU_INTEL_COMMON_ROW_HPP_

#include <cstddef>
#include <cstdint>

#include "mf/formats/bsmf.hpp"
#include "mf/formats/elements.hpp"
#include "mf/formats/mfw.hpp"

namespace mf::intel {

// The bytes between the dword vectors of one chunk: four bytes of each of the
// rows of a group.
constexpr size_t kDwordStride = kGroupRows * 4;

// The addresses of the dwords of eight rows.
struct ElementRows {
  const uint8_t* elements;  // Dword 0 of chunk 0.
  size_t chunk_stride;      // Bytes between the chunks of the elements.

  // Returns dword 0 of chunk `chunk`; dword j is kDwordStride j on.
  [[nodiscard]] const uint8_t* Chunk(size_t chunk) const {
    return elements + chunk * chunk_stride;
  }
};

// The addresses of the dwords and of the relative codes of eight rows.
struct RowVector {
  ElementRows rows;
  const uint8_t* relative;  // Relative unit 0.
  size_t unit_stride;       // Bytes between the relative units.

  // Returns dword 0 of chunk `chunk`; dword j is kDwordStride j on.
  [[nodiscard]] const uint8_t* Chunk(size_t chunk) const {
    return rows.Chunk(chunk);
  }

  // Returns the relative unit `unit`: the codes of the eight rows.
  [[nodiscard]] const uint8_t* Unit(size_t unit) const {
    return relative + unit * unit_stride;
  }
};

// Returns the eight rows from row `row0` of the elements `elements` of a tensor
// in layout kDword of the geometry `g` (BsmfGeometry or MfwGeometry); `row0` is
// a multiple of eight.
template <class Geometry>
inline ElementRows MakeElementRows(const uint8_t* elements, const Geometry& g,
                                   size_t row0) {
  return {elements + 4 * g.DwordIndex(row0, 0, 0), size_t(g.w) * kDwordStride};
}

// Returns the eight rows from row `row0` of `a`, a BSMF tensor in layout
// kDword; `row0` is a multiple of eight.
inline RowVector MakeRowVector(const BsmfView& a, size_t row0) {
  const BsmfGeometry& g = a.geometry;
  const size_t group = row0 / kGroupRows, lane = row0 % kGroupRows;
  const size_t unit0 = group * g.rel_units * kGroupRows + lane;
  return {MakeElementRows(a.elem, g, row0),
          a.relcode + unit0 * g.rel_unit_bytes, kGroupRows * g.rel_unit_bytes};
}

}  // namespace mf::intel

#endif  // MF_KERNELS_CPU_INTEL_COMMON_ROW_HPP_
