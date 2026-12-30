// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The activations of a product: MF8-A and MF16-A, a scale byte mu 2^x per block
// of 32 values (8.25 and 16.25 bits per value). There are no static
// activations: the scale of a block cannot be known before the activations
// exist, and a tensor with outliers needs the scale of its own block.
//
//   MF8-A   (tag mf8a, w = 8)    MF8-U codes, sign in bit 7,
//           K = m + max(0, m - 72) up to 182:  value (+/-) K mu 2^x 2^(kx - 5)
//   MF16-A  (tag mf16a, w = 16)  MF16-U codes, 16 bits little endian, sign in
//           bit 15, K16 up to 48126 (mf16.hpp):
//           value (+/-) K16(m) mu 2^x 2^(kx - 16)
//
// The MF16-A value is that of the MF16-A output of a product with ko = kx, so
// the codes and the scale bytes of an output are the next activations as they
// are.
//
// Layout: a 16-byte header ('MFAC', w = 8 or 16 (u8), layout = 1 (u8: the scale
// bytes follow the codes), kx (i16), rows u32, cols u32), rows of cols codes
// (w / 8 bytes each, stride padded to 16 bytes), then rows of cols / 32 scale
// bytes (stride padded to 16 bytes): byte = 8 x + i, mu = 8 + i (i = 0 .. 7),
// x = 0 .. 15, bit 7 zero. cols % 32 == 0.
#ifndef MF_FORMATS_MF8A_HPP_
#define MF_FORMATS_MF8A_HPP_

#include <cstring>
#include <stdexcept>

#include "mf/base.hpp"
#include "mf/formats/scale.hpp"

namespace mf {

// The tags of the activation formats.
struct Mf8a {
  static constexpr int kWidth = 8;
};
struct Mf16a {
  static constexpr int kWidth = 16;
};

// A parsed activation tensor: rows of cols codes of w bits and the scale bytes
// of their blocks of 32.
struct ActView {
  int w = 8;  // Bits of a code.
  int kx = 0;
  size_t rows = 0, cols = 0;
  const uint8_t* codes = nullptr;
  size_t stride = 0;  // Bytes of a row of codes.
  const uint8_t* scale = nullptr;
  size_t sstride = 0;  // Bytes of a row of scale bytes.

  // Returns the code of element `k` of row `r` (8 or 16 bits).
  [[nodiscard]] uint32_t Code(size_t r, size_t k) const {
    const uint8_t* p = codes + r * stride + k * size_t(w / 8);
    return w == 16 ? uint32_t(p[0]) | uint32_t(p[1]) << 8 : uint32_t(p[0]);
  }

  // Returns the exponent that Mf16Scales takes: the values of MF16-A carry
  // 2^(kx - 16), those of MF8-A 2^(kx - 5), 11 more.
  [[nodiscard]] int Exponent() const { return w == 16 ? kx - 11 : kx; }
};

// Returns mu 2^x of a scale byte (below 2^19).
constexpr uint32_t Mf8aMm(uint8_t c) {
  return uint32_t(8 + (c & 7)) << ((c >> 3) & 15);
}

// Returns the view of the activation tensor in `d`. Throws
// std::invalid_argument for anything that is not an MF8-A or MF16-A tensor.
inline ActView ParseAct(const uint8_t* d, size_t size) {
  if (size < 16 || std::memcmp(d, "MFAC", 4) != 0) {
    throw std::invalid_argument("not an activation tensor");
  }
  ActView v;
  uint32_t rows = 0, cols = 0;
  int16_t kx = 0;
  v.w = d[4];
  std::memcpy(&kx, d + 6, 2);
  std::memcpy(&rows, d + 8, 4);
  std::memcpy(&cols, d + 12, 4);
  if (v.w != 8 && v.w != 16) {
    throw std::invalid_argument(
        "activations are MF8-A (w = 8) or MF16-A (w = 16)");
  }
  if (d[5] != 1) {
    throw std::invalid_argument(
        "activations need scale bytes: there are no static activations "
        "(layout 1)");
  }
  if (cols % 32 != 0) {
    throw std::invalid_argument("MF8-A and MF16-A need cols % 32 == 0");
  }
  v.kx = kx;
  v.rows = rows;
  v.cols = cols;
  v.stride = Align16(v.cols * size_t(v.w / 8));
  v.sstride = Align16(v.cols / 32);
  // The sizes come from the header: no wrap-around.
  size_t code_bytes = 0, scale_bytes = 0, need = 0;
  const bool truncated =
      __builtin_mul_overflow(v.stride, v.rows, &code_bytes) ||
      __builtin_add_overflow(size_t(16), code_bytes, &need) ||
      __builtin_mul_overflow(v.sstride, v.rows, &scale_bytes) ||
      __builtin_add_overflow(need, scale_bytes, &need);
  if (truncated || need > size) {
    throw std::invalid_argument("activation tensor truncated");
  }
  if (v.cols > kMaxCols) {
    throw std::invalid_argument("activation row longer than 2^20 elements");
  }
  v.codes = d + 16;
  v.scale = d + 16 + code_bytes;
  for (size_t r = 0; r < v.rows; ++r)
    for (size_t b = 0; b < v.cols / 32; ++b)
      if ((v.scale[r * v.sstride + b] & 128u) != 0)
        throw std::invalid_argument("activation scale byte has reserved bit 7");
  return v;
}

}  // namespace mf

#endif  // MF_FORMATS_MF8A_HPP_
