// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// MFW, MF weights without blocks: a tensor of rows x cols values of one MF
// format, width w in {4, 6, 8, 16} (mf.hpp), profile U or Q, with one exponent
// for the whole tensor. The value of element (i, k) is
//
//   (+/-) K[m] 2^e
//
// with the lattice integer K of its code and the exponent e of the tensor (the
// exponent of the tensor and the h of the format together). There is no block
// code, no row scale and no float: the product with MF-A activations is the
// integers K, scaled by the scale byte of the activation blocks alone.
// Little endian; every region starts on a 16-byte boundary.
//
//   header    32 bytes (profile U) or align16(24 + steps) (profile Q):
//               0   'MFWT'
//               4   w u8, layout u8 (Layout), profile u8 (Profile), 7: 0
//               8   rows u32, 12: cols u32, 16: e i16, 18-23: 0
//               24  profile Q: the steps D[0 .. H - 1], one byte each for
//                   w <= 8, two bytes (u16) each for w = 16
//   elements  the codes of the elements (elements.hpp)
//
// The elements are in the groups of 32 rows, the chunks of 32 elements and the
// layouts kLane and kDword of elements.hpp, as in BSMF.
#ifndef MF_FORMATS_MFW_HPP_
#define MF_FORMATS_MFW_HPP_

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "mf/base.hpp"
#include "mf/formats/elements.hpp"
#include "mf/formats/mf.hpp"
#include "mf/formats/scale.hpp"

namespace mf {

constexpr size_t kMfwHeaderFixed = 24;  // The bytes before the step table.

// The range of the exponent e of a tensor: -160 - 14 (the tensor exponent of
// the core library less the h of MF16-Q) up to 160.
constexpr int kMfwMinExponent = -174, kMfwMaxExponent = 160;

// Returns the largest lattice integer of the width `w` that the kernels take:
// MF4 127 (one int8 plane), MF6 and MF8 1440 (two planes of 7 bits), MF16
// 131071 (three planes of 7 bits and the sums of a block in 32 bits).
constexpr int32_t MaxMfwElement(int w) {
  return w == 4 ? 127 : w == 16 ? 131071 : 1440;
}

// Returns the bytes of a step of the table in the header: 1, 2 for MF16.
constexpr size_t MfwStepBytes(int w) { return w == 16 ? 2 : 1; }

// Returns the positions per range R of the width `w` (mf.hpp, with MF16).
constexpr int MfwPositions(int w) {
  return w == 4 ? 2 : w == 6 ? 4 : w == 8 ? 8 : 1024;
}

// Returns the ranges H of the width `w`.
constexpr int MfwRanges(int w) {
  return w == 4 ? 4 : w == 6 ? 8 : w == 8 ? 16 : 32;
}

// Returns the lattice integer K of magnitude index `m` in profile U.
constexpr int32_t MfwElementK(int w, uint32_t m) {
  const uint32_t knee = (1u << (w - 2)) + uint32_t(MfwPositions(w));
  return int32_t(m + (m > knee ? m - knee : 0));
}

// The lattice of one width and one step table: K(m) = A[G] + J D[G] of
// mf.hpp, for the widths 4, 6, 8 and 16.
struct MfwLattice {
  int w = 0;
  int log_positions = 0;   // log2 of the positions per range R.
  int ranges = 0;          // The ranges H.
  int32_t start[32] = {};  // A[g].
  int32_t step[32] = {};   // D[g].

  // Returns the lattice integer of the magnitude index `index`.
  [[nodiscard]] int32_t K(uint32_t index) const {
    const uint32_t range = index >> log_positions;
    const uint32_t position = index & ((uint32_t{1} << log_positions) - 1);
    return start[range] + int32_t(position) * step[range];
  }

  // Returns the largest lattice integer.
  [[nodiscard]] int32_t Top() const { return K((uint32_t{1} << (w - 1)) - 1); }

  // Returns the signed lattice integer of the code `code` of w bits.
  [[nodiscard]] int32_t SignedK(uint32_t code) const {
    const uint32_t sign = uint32_t{1} << (w - 1);
    const int32_t value = K(code & (sign - 1));
    return (code & sign) != 0 ? -value : value;
  }
};

// Returns the lattice of the width `w` with the steps D[0 .. H - 1] = `steps`.
// Throws std::invalid_argument for a step of 0 or a lattice integer above
// MaxMfwElement(w).
inline MfwLattice MakeMfwLattice(int w, const int32_t* steps) {
  MfwLattice lattice;
  lattice.w = w;
  lattice.ranges = MfwRanges(w);
  lattice.log_positions = w == 4 ? 1 : w == 6 ? 2 : w == 8 ? 3 : 10;
  int64_t start = 0;
  for (int g = 0; g < lattice.ranges; ++g) {
    if (steps[g] <= 0) throw std::invalid_argument("MFW: a step of 0");
    lattice.step[g] = steps[g];
    lattice.start[g] = int32_t(start);
    start += int64_t(MfwPositions(w)) * steps[g];
    if (start > int64_t{1} << 30) {
      throw std::invalid_argument("MFW: a lattice integer above the limit");
    }
  }
  if (lattice.Top() > MaxMfwElement(w)) {
    throw std::invalid_argument("MFW: a lattice integer above the limit");
  }
  return lattice;
}

// Writes the steps of profile U for the width `w` into `steps` (H entries): 1
// up to the range H / 2, 2 above.
inline void MfwStepsU(int w, int32_t* steps) {
  for (int g = 0; g < MfwRanges(w); ++g) {
    steps[g] = g <= MfwRanges(w) / 2 ? 1 : 2;
  }
}

// The sizes and the addresses of the regions of a tensor, from its header.
struct MfwGeometry {
  int w = 0;
  Profile profile = Profile::kU;
  Layout layout = Layout::kLane;
  size_t rows = 0, cols = 0;
  size_t groups = 0;  // Groups of 32 rows.
  size_t chunks = 0;  // Chunks of 32 elements of a row.
  size_t elem_offset = 0, size = 0;

  MfwGeometry() = default;

  // Throws std::invalid_argument for a width or a size that is not an MFW one.
  MfwGeometry(int width, size_t row_count, size_t col_count, Profile prof,
              Layout lay)
      : w(width), profile(prof), layout(lay), rows(row_count), cols(col_count) {
    if ((w != 4 && w != 6 && w != 8 && w != 16) || rows == 0 ||
        rows > 0xFFFFFFFFu || cols == 0 || cols > kMaxCols) {
      throw std::invalid_argument("bad MFW shape");
    }
    groups = (rows + kGroupRows - 1) / kGroupRows;
    chunks = (cols + kChunkElements - 1) / kChunkElements;
    elem_offset = Align16(
        kMfwHeaderFixed +
        (profile == Profile::kQ ? size_t(MfwRanges(w)) * MfwStepBytes(w) : 0));
    size = elem_offset + groups * chunks * kGroupRows * size_t(w) * 4;
  }

  // Returns the bytes of the elements: what a product reads of the weights.
  [[nodiscard]] size_t PayloadBytes() const { return size - elem_offset; }

  // Returns the index of dword `j` of the chunk `chunk` of row `row`, in the
  // dwords of the region of the elements.
  [[nodiscard]] size_t DwordIndex(size_t row, size_t chunk, size_t j) const {
    return ElementDwordIndex(w, layout, chunks, row, chunk, j);
  }

  // Returns the code (w bits) of element `col` of row `row` in `elem`, the
  // region of the elements.
  [[nodiscard]] uint32_t ReadCode(const uint8_t* elem, size_t row,
                                  size_t col) const {
    return ReadElementCode(elem, w, layout, chunks, row, col);
  }

  // Sets the code of element `col` of row `row` in `elem`.
  void WriteCode(uint8_t* elem, size_t row, size_t col, uint32_t code) const {
    WriteElementCode(elem, w, layout, chunks, row, col, code);
  }
};

// A parsed MFW tensor: the header fields and the region in the bytes.
struct MfwView {
  int w = 0;
  size_t rows = 0, cols = 0;
  int exponent = 0;  // e: the value of a code is K 2^e.
  Profile profile = Profile::kU;
  Layout layout = Layout::kLane;
  MfwGeometry geometry;
  MfwLattice lattice;  // K of every code.
  const uint8_t* elem = nullptr;

  // Returns the code of element `col` of row `row`.
  [[nodiscard]] uint32_t Code(size_t row, size_t col) const {
    return geometry.ReadCode(elem, row, col);
  }
};

// Writes the header of a tensor into `d` (geometry.size bytes, zeroed). `steps`
// are the steps D of profile Q (H entries), ignored for profile U.
inline void WriteMfwHeader(uint8_t* d, const MfwGeometry& g, int exponent,
                           const int32_t* steps) {
  const uint8_t head[] = {
      'M', 'F', 'W', 'T', uint8_t(g.w), uint8_t(g.layout), uint8_t(g.profile),
      0};
  std::memcpy(d, head, sizeof(head));
  const uint32_t rows = uint32_t(g.rows), cols = uint32_t(g.cols);
  std::memcpy(d + 8, &rows, 4);
  std::memcpy(d + 12, &cols, 4);
  const int16_t e = int16_t(exponent);
  std::memcpy(d + 16, &e, 2);
  if (g.profile != Profile::kQ || steps == nullptr) return;
  for (int s = 0; s < MfwRanges(g.w); ++s) {
    if (g.w == 16) {
      const uint16_t step = uint16_t(steps[s]);
      std::memcpy(d + kMfwHeaderFixed + 2 * size_t(s), &step, 2);
    } else {
      d[kMfwHeaderFixed + size_t(s)] = uint8_t(steps[s]);
    }
  }
}

// Returns a tensor of zero codes with the header of `g`. Throws if the
// geometry has not reserved room for the header.
inline std::vector<uint8_t> BlankMfw(const MfwGeometry& g, int exponent,
                                     const int32_t* steps) {
  const size_t step_bytes =
      g.profile == Profile::kQ ? size_t(MfwRanges(g.w)) * MfwStepBytes(g.w) : 0;
  if (g.size < kMfwHeaderFixed + step_bytes) {
    throw std::invalid_argument("bad MFW geometry");
  }
  std::vector<uint8_t> d(g.size, 0);
  WriteMfwHeader(d.data(), g, exponent, steps);
  return d;
}

// Returns the geometry of the tensor in `d`. Throws std::invalid_argument for
// anything that is not an MFW tensor.
inline MfwGeometry ParseMfwGeometry(const uint8_t* d, size_t size) {
  if (size < 32 || std::memcmp(d, "MFWT", 4) != 0) {
    throw std::invalid_argument("not an MFW tensor");
  }
  uint32_t rows = 0, cols = 0;
  std::memcpy(&rows, d + 8, 4);
  std::memcpy(&cols, d + 12, 4);
  if (d[5] > 1 || d[6] > 1 || d[7] != 0) {
    throw std::invalid_argument("bad MFW header");
  }
  for (int i = 18; i < 24; ++i) {
    if (d[i] != 0) throw std::invalid_argument("bad MFW header");
  }
  const MfwGeometry g(d[4], rows, cols, Profile(d[6]), Layout(d[5]));
  if (g.size > size) throw std::invalid_argument("MFW tensor truncated");
  return g;
}

// Returns the view of the tensor in `d`. The bytes must outlive the view.
inline MfwView ParseMfw(const uint8_t* d, size_t size) {
  MfwView v;
  v.geometry = ParseMfwGeometry(d, size);
  const MfwGeometry& g = v.geometry;
  v.w = g.w;
  v.rows = g.rows;
  v.cols = g.cols;
  v.profile = g.profile;
  v.layout = g.layout;
  int16_t exponent = 0;
  std::memcpy(&exponent, d + 16, 2);
  v.exponent = exponent;
  if (v.exponent < kMfwMinExponent || v.exponent > kMfwMaxExponent) {
    throw std::invalid_argument("bad MFW header");
  }
  int32_t steps[32] = {};
  if (g.profile == Profile::kQ) {
    for (int s = 0; s < MfwRanges(g.w); ++s) {
      if (g.w == 16) {
        uint16_t step = 0;
        std::memcpy(&step, d + kMfwHeaderFixed + 2 * size_t(s), 2);
        steps[s] = step;
      } else {
        steps[s] = d[kMfwHeaderFixed + size_t(s)];
      }
    }
  } else {
    MfwStepsU(g.w, steps);
  }
  v.lattice = MakeMfwLattice(g.w, steps);
  v.elem = d + g.elem_offset;
  return v;
}

// Returns the tensor `d` in the layout `to`: the header with the byte of the
// layout, the dwords of the elements permuted.
inline std::vector<uint8_t> RelayoutMfw(const uint8_t* d, size_t size,
                                        Layout to) {
  const MfwGeometry from = ParseMfwGeometry(d, size);
  MfwGeometry target = from;
  target.layout = to;
  std::vector<uint8_t> out(d, d + from.size);
  out[5] = uint8_t(to);
  for (size_t row = 0; row < from.groups * kGroupRows; ++row) {
    for (size_t chunk = 0; chunk < from.chunks; ++chunk) {
      for (size_t j = 0; j < size_t(from.w); ++j) {
        std::memcpy(out.data() + from.elem_offset +
                        4 * target.DwordIndex(row, chunk, j),
                    d + from.elem_offset + 4 * from.DwordIndex(row, chunk, j),
                    4);
      }
    }
  }
  return out;
}

// Writes the signed lattice integers of the row `r` (cols values) into `out`.
inline void DecodeMfwRow(const MfwView& v, size_t r, int32_t* out) {
  for (size_t c = 0; c < v.cols; ++c) {
    out[c] = v.lattice.SignedK(v.Code(r, c));
  }
}

// Writes the tensor as values: rows x cols floats, K 2^e rounded once to float.
inline void DecodeMfw(const MfwView& v, float* out) {
  for (size_t r = 0; r < v.rows; ++r) {
    for (size_t c = 0; c < v.cols; ++c) {
      out[r * v.cols + c] = float(
          std::ldexp(double(v.lattice.SignedK(v.Code(r, c))), v.exponent));
    }
  }
}

}  // namespace mf

#endif  // MF_FORMATS_MFW_HPP_
