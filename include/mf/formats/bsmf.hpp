// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// BSMF, block-scaled MF weights: a tensor of rows x cols values of width
// w in {4, 6, 8} in blocks of b in {8, 16, 32}. The value of element k of block
// j in row i is
//
//   (+/-) K[m] T[kappa_ij] Q[rho_i] t / 256
//
// (mf.hpp, scale.hpp). Little endian; every region starts on a 16-byte
// boundary.
//
//   header    32 bytes (profile U) or align16(24 + H) (profile Q):
//               0   'BSMF'
//               4   w, b, q (u8 each); 7: 0
//               8   rows u32, 12: cols u32, 16: t f32
//               20  layout u8 (Layout), 21: profile u8 (Profile), 22-23: 0
//               24  profile Q: the steps D[0 .. H - 1], one byte each
//   rowcode   rows rounded up to a multiple of 32 bytes, rho_i
//   relcode   the relative codes kappa, see below
//   elements  the codes of the elements, see below
//
// Rows are in groups of 32 (the scale block of the MF16-A output, a warp, four
// vectors of eight rows); the last group is padded with rows of zeros. The
// columns are in chunks of 32 elements; the last chunk is padded with zero
// codes. The elements are in the layouts kLane and kDword of elements.hpp.
//
// The relative codes are nibbles, low nibble first, in units of one byte (b =
// 16 and b = 32) or two bytes (b = 8), ordered [group][unit][row]: a unit is a
// chunk (b = 8: 4 blocks, b = 16: 2 blocks) or two chunks (b = 32: the even
// chunk in the low nibble). The layouts of the elements do not change them.
#ifndef MF_FORMATS_BSMF_HPP_
#define MF_FORMATS_BSMF_HPP_

#include <cstring>
#include <stdexcept>
#include <vector>

#include "mf/base.hpp"
#include "mf/formats/elements.hpp"
#include "mf/formats/mf.hpp"
#include "mf/formats/scale.hpp"

namespace mf {

// The format tag of BSMF weights of width W and block B at compile time.
template <int kW, int kB>
struct Bsmf {
  static_assert(kW == 4 || kW == 6 || kW == 8, "BSMF widths: 4, 6, 8");
  static_assert(kB == 8 || kB == 16 || kB == 32, "BSMF blocks: 8, 16, 32");
  static constexpr int kWidth = kW, kBlock = kB;
};

constexpr size_t kHeaderFixed = 24;  // The bytes before the step table.

// The sizes and the addresses of the regions of a tensor, from its header.
struct BsmfGeometry {
  int w = 0, b = 0;
  Profile profile = Profile::kU;
  Layout layout = Layout::kLane;
  size_t rows = 0, cols = 0;
  size_t groups = 0;          // Groups of 32 rows.
  size_t chunks = 0;          // Chunks of 32 elements of a row.
  size_t rel_units = 0;       // Units of relative codes per row of a group.
  size_t rel_unit_bytes = 0;  // Bytes of a unit: 2 (b = 8), 1 (b = 16, 32).
  size_t rowcode_offset = 0, relcode_offset = 0, elem_offset = 0, size = 0;

  BsmfGeometry() = default;

  // Throws std::invalid_argument for a width, a block or a size that is not
  // a BSMF one.
  BsmfGeometry(int width, int block, size_t row_count, size_t col_count,
               Profile prof, Layout lay)
      : w(width),
        b(block),
        profile(prof),
        layout(lay),
        rows(row_count),
        cols(col_count) {
    if ((w != 4 && w != 6 && w != 8) || (b != 8 && b != 16 && b != 32) ||
        rows == 0 || rows > 0xFFFFFFFFu || cols == 0 || cols > kMaxCols ||
        cols % size_t(b) != 0) {
      throw std::invalid_argument("bad BSMF shape");
    }
    groups = (rows + kGroupRows - 1) / kGroupRows;
    chunks = (cols + kChunkElements - 1) / kChunkElements;
    rel_unit_bytes = b == 8 ? 2 : 1;
    rel_units = b == 32 ? (chunks + 1) / 2 : chunks;
    const size_t header =
        Align16(kHeaderFixed + (profile == Profile::kQ ? size_t(kH(w)) : 0));
    rowcode_offset = header;
    relcode_offset = rowcode_offset + groups * kGroupRows;
    elem_offset =
        relcode_offset + groups * rel_units * kGroupRows * rel_unit_bytes;
    size = elem_offset + groups * chunks * kGroupRows * size_t(w) * 4;
  }

  // Returns the bytes of the row codes, the relative codes and the elements:
  // what a product reads of the weights.
  [[nodiscard]] size_t PayloadBytes() const { return size - rowcode_offset; }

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

  // Returns the relative code of block `block` of row `row` in `rel`, the
  // region of the relative codes.
  [[nodiscard]] uint8_t ReadRel(const uint8_t* rel, size_t row,
                                size_t block) const {
    size_t shift = 0;
    const uint8_t* p = RelByte(rel, row, block, &shift);
    return uint8_t((*p >> shift) & 15u);
  }

  // Sets the relative code of block `block` of row `row` in `rel`.
  void WriteRel(uint8_t* rel, size_t row, size_t block, uint8_t kappa) const {
    size_t shift = 0;
    uint8_t* p = RelByte(rel, row, block, &shift);
    *p = uint8_t((*p & ~(15u << shift)) | ((kappa & 15u) << shift));
  }

 private:
  // Returns the byte of the relative code of a block and the shift of its
  // nibble in `shift`.
  template <class Byte>
  [[nodiscard]] Byte* RelByte(Byte* rel, size_t row, size_t block,
                              size_t* shift) const {
    const size_t chunk = block * size_t(b) / kChunkElements;
    const size_t group = row / kGroupRows, lane = row % kGroupRows;
    size_t unit = chunk, nibble = 0;
    if (b == 32) {
      unit = chunk / 2;
      nibble = chunk % 2;
    } else {
      nibble = block - chunk * (kChunkElements / size_t(b));
    }
    *shift = 4 * (nibble % 2);
    return rel +
           ((group * rel_units + unit) * kGroupRows + lane) * rel_unit_bytes +
           nibble / 2;
  }
};

// A parsed BSMF tensor: the header fields and the regions in the bytes.
struct BsmfView {
  int w = 0, b = 0, q = 0;
  size_t rows = 0, cols = 0;
  float t = 1;
  Profile profile = Profile::kU;
  Layout layout = Layout::kLane;
  BsmfGeometry geometry;
  ElementLattice lattice;  // K of every code.
  int32_t T[16] = {};      // The table of the relative code.
  const uint8_t* rowcode = nullptr;
  const uint8_t* relcode = nullptr;
  const uint8_t* elem = nullptr;

  [[nodiscard]] size_t Nblk() const { return cols / size_t(b); }

  // Returns the code of element `col` of row `row`.
  [[nodiscard]] uint32_t Code(size_t row, size_t col) const {
    return geometry.ReadCode(elem, row, col);
  }

  // Returns the relative code of block `block` of row `row`.
  [[nodiscard]] uint8_t Rel(size_t row, size_t block) const {
    return geometry.ReadRel(relcode, row, block);
  }
};

// Writes the header of a tensor into `d` (geometry.size bytes, zeroed). `steps`
// are the steps D of profile Q (H bytes), ignored for profile U.
inline void WriteHeader(uint8_t* d, const BsmfGeometry& g, int q, float t,
                        const uint8_t* steps) {
  const uint8_t head[] = {'B',          'S',          'M',        'F',
                          uint8_t(g.w), uint8_t(g.b), uint8_t(q), 0};
  std::memcpy(d, head, sizeof(head));
  const uint32_t rows = uint32_t(g.rows), cols = uint32_t(g.cols);
  std::memcpy(d + 8, &rows, 4);
  std::memcpy(d + 12, &cols, 4);
  std::memcpy(d + 16, &t, 4);
  d[20] = uint8_t(g.layout);
  d[21] = uint8_t(g.profile);
  if (g.profile == Profile::kQ && steps != nullptr) {
    std::memcpy(d + kHeaderFixed, steps, size_t(kH(g.w)));
  }
}

// Returns a tensor of zero codes with the header of `g`. Throws if the
// geometry has not reserved room for the header.
inline std::vector<uint8_t> BlankBsmf(const BsmfGeometry& g, int q, float t,
                                      const uint8_t* steps) {
  const size_t header =
      kHeaderFixed + (g.profile == Profile::kQ ? size_t(kH(g.w)) : 0);
  if (g.size < header) throw std::invalid_argument("bad BSMF geometry");
  std::vector<uint8_t> d(g.size, 0);
  WriteHeader(d.data(), g, q, t, steps);
  return d;
}

// Returns the geometry of the tensor in `d`. Throws std::invalid_argument for
// anything that is not a BSMF tensor of this format.
inline BsmfGeometry ParseGeometry(const uint8_t* d, size_t size) {
  if (size < 32 || std::memcmp(d, "BSMF", 4) != 0) {
    throw std::invalid_argument("not a BSMF tensor");
  }
  uint32_t rows = 0, cols = 0;
  std::memcpy(&rows, d + 8, 4);
  std::memcpy(&cols, d + 12, 4);
  if (d[7] != 0 || d[20] > 1 || d[21] > 1 || d[22] != 0 || d[23] != 0) {
    throw std::invalid_argument("bad BSMF header");
  }
  const BsmfGeometry g(d[4], d[5], rows, cols, Profile(d[21]), Layout(d[20]));
  if (g.size > size) throw std::invalid_argument("BSMF tensor truncated");
  return g;
}

// Returns the view of the tensor in `d`. The bytes must outlive the view.
inline BsmfView ParseBsmf(const uint8_t* d, size_t size) {
  BsmfView v;
  v.geometry = ParseGeometry(d, size);
  const BsmfGeometry& g = v.geometry;
  v.w = g.w;
  v.b = g.b;
  v.q = d[6];
  v.rows = g.rows;
  v.cols = g.cols;
  v.profile = g.profile;
  v.layout = g.layout;
  std::memcpy(&v.t, d + 16, 4);
  if (v.q < kQMin || v.q > kQMax || !std::isfinite(v.t)) {
    throw std::invalid_argument("bad BSMF header");
  }
  RelTable(v.q, v.T);
  v.lattice = g.profile == Profile::kQ ? MakeLattice(g.w, d + kHeaderFixed)
                                       : MakeLatticeU(g.w);
  v.rowcode = d + g.rowcode_offset;
  v.relcode = d + g.relcode_offset;
  v.elem = d + g.elem_offset;
  return v;
}

// Returns the tensor `d` in the layout `to`: the header with the byte of the
// layout, the row and relative codes as they are, the dwords of the elements
// permuted.
inline std::vector<uint8_t> Relayout(const uint8_t* d, size_t size, Layout to) {
  const BsmfGeometry from = ParseGeometry(d, size);
  BsmfGeometry target = from;
  target.layout = to;
  std::vector<uint8_t> out(d, d + from.size);
  out[20] = uint8_t(to);
  const size_t dwords = size_t(from.w);
  for (size_t row = 0; row < from.groups * kGroupRows; ++row) {
    for (size_t chunk = 0; chunk < from.chunks; ++chunk) {
      for (size_t j = 0; j < dwords; ++j) {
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
inline void DecodeRow(const BsmfView& v, size_t r, int16_t* out) {
  for (size_t c = 0; c < v.cols; ++c) {
    out[c] = int16_t(v.lattice.SignedK(v.Code(r, c)));
  }
}

// Writes the relative codes of the row `r` (nblk values) into `out`.
inline void RelcodesRow(const BsmfView& v, size_t r, uint8_t* out) {
  for (size_t j = 0; j < v.Nblk(); ++j) out[j] = v.Rel(r, j);
}

// Writes rows x cols floats: K T is an integer, Q t / 256 is exact in double;
// their product is computed in double, then converted to float.
inline void DecodeBsmf(const BsmfView& v, float* out) {
  const size_t b = size_t(v.b);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (size_t r = 0; r < v.rows; ++r) {
    const double scale = double(kQ.q[v.rowcode[r]]) * double(v.t) / 256.0;
    for (size_t c = 0; c < v.cols; ++c) {
      const int64_t t = v.T[v.Rel(r, c / b)];
      const int64_t k = v.lattice.SignedK(v.Code(r, c));
      out[r * v.cols + c] = float(double(k * t) * scale);
    }
  }
}

}  // namespace mf

#endif  // MF_FORMATS_BSMF_HPP_
