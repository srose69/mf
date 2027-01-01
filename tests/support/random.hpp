// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// Random valid BSMF weight tensors and MF8 activation tensors for the tests and
// the benchmarks, with the worst cases of the accumulators.
#pragma once
#include <algorithm>
#include <array>
#include <cstring>
#include <random>
#include <vector>

#include "mf/formats/bsmf.hpp"
#include "mf/formats/mf8a.hpp"
#include "mf/formats/mfw.hpp"
#include "mf/out.hpp"
// A valid tensor in the given layout (bsmf.hpp) with random element codes,
// relative codes and range q of the relative code; row codes in the upper half
// of the lattice, or all at the top if `extreme`. `steps` (the table D of
// profile Q) makes it a tensor of profile Q.
inline std::vector<uint8_t> RandomTensor(std::mt19937& g, size_t rows,
                                         size_t cols, int w, int b,
                                         bool extreme = false,
                                         mf::Layout layout = mf::Layout::kLane,
                                         const uint8_t* steps = nullptr) {
  const mf::BsmfGeometry geometry(
      w, b, rows, cols, steps ? mf::Profile::kQ : mf::Profile::kU, layout);
  const int q = mf::kQMin + int(g() % uint32_t(mf::kQMax - mf::kQMin + 1));
  std::vector<uint8_t> d = mf::BlankBsmf(geometry, q, 1.0f, steps);
  uint8_t* rowcode = d.data() + geometry.rowcode_offset;
  uint8_t* rel = d.data() + geometry.relcode_offset;
  uint8_t* el = d.data() + geometry.elem_offset;
  for (size_t i = 0; i < rows; ++i)
    rowcode[i] = extreme ? 255 : uint8_t(128 + g() % 128);
  for (size_t i = 0; i < rows;
       ++i) {  // only the blocks and the elements of the first `cols` columns;
               // padding stays zero
    for (size_t j = 0; j < cols / size_t(b); ++j)
      geometry.WriteRel(rel, i, j, extreme ? 0 : uint8_t(g() & 15));
    for (size_t k = 0; k < cols; ++k)
      geometry.WriteCode(el, i, k, uint32_t(g()) & ((1u << w) - 1));
  }
  return d;
}
// The steps D of a lattice of profile Q of the width w: random ones with the
// largest lattice integer within the limit, or with `largest` equal steps that
// bring it as close to the limit as equal steps can (the worst case of the sums
// of the kernels).
inline std::vector<uint8_t> RandomSteps(std::mt19937& g, int w, bool largest) {
  const int ranges = mf::kH(w), positions = mf::kR(w);
  std::vector<uint8_t> steps(size_t(ranges), 1);
  if (largest) {
    std::fill(steps.begin(), steps.end(),
              uint8_t(mf::MaxElement(w) / (positions * ranges - 1)));
    return steps;
  }
  for (;;) {
    int sum = 0;
    for (uint8_t& s : steps) {
      s = uint8_t(1 + g() % 40);
      sum += s;
    }
    if (positions * sum - steps.back() <= mf::MaxElement(w)) return steps;
  }
}
// A valid MF weight tensor (mfw.hpp) of width w in the given layout with random
// element codes and the exponent `exponent`; `steps` (the table D of profile Q,
// H entries) makes it a tensor of profile Q.
inline std::vector<uint8_t> RandomMfw(std::mt19937& g, size_t rows, size_t cols,
                                      int w, int exponent = 0,
                                      mf::Layout layout = mf::Layout::kLane,
                                      const int32_t* steps = nullptr) {
  const mf::MfwGeometry geometry(
      w, rows, cols, steps ? mf::Profile::kQ : mf::Profile::kU, layout);
  std::vector<uint8_t> d = mf::BlankMfw(geometry, exponent, steps);
  uint8_t* el = d.data() + geometry.elem_offset;
  for (size_t i = 0; i < rows; ++i) {
    for (size_t k = 0; k < cols; ++k) {
      geometry.WriteCode(el, i, k, uint32_t(g()) & ((1u << w) - 1));
    }
  }
  return d;
}
// The steps D of a lattice of profile Q of the MF weights of width w: random
// ones with the largest lattice integer within the limit, or with `largest`
// equal steps that bring it as close to the limit as equal steps can.
inline std::vector<int32_t> RandomMfwSteps(std::mt19937& g, int w,
                                           bool largest) {
  const int ranges = mf::MfwRanges(w), positions = mf::MfwPositions(w);
  const int32_t limit = mf::MaxMfwElement(w);
  std::vector<int32_t> steps(size_t(ranges), 1);
  if (largest) {
    std::fill(steps.begin(), steps.end(), limit / (positions * ranges - 1));
    return steps;
  }
  for (;;) {
    int64_t sum = 0;
    for (int32_t& s : steps) {
      s = int32_t(1 + g() % (w == 16 ? 6 : 40));
      sum += s;
    }
    if (positions * sum - steps.back() <= limit) return steps;
  }
}
// The same byte of the vector as a writable pointer: p is a pointer into d (a
// parsed view of it).
inline uint8_t* Writable(std::vector<uint8_t>& d, const uint8_t* p) {
  return d.data() + (p - d.data());
}
// Every element at the top node, positive sign (or random signs: neg_alt); with
// RandomTensor(..., extreme = true), which sets every relative code to 0 and
// every row code to the top, all products have the same sign and the largest
// magnitude.
inline void Saturate(std::vector<uint8_t>& d, bool neg_alt, std::mt19937& g) {
  const mf::BsmfView v = mf::ParseBsmf(d.data(), d.size());
  uint8_t* el = Writable(d, v.elem);
  for (size_t r = 0; r < v.rows; ++r) {
    for (size_t k = 0; k < v.cols; ++k) {
      const uint32_t top = (1u << (v.w - 1)) - 1,
                     code =
                         top | ((neg_alt && (g() & 1)) ? (1u << (v.w - 1)) : 0);
      v.geometry.WriteCode(el, r, k, code);
    }
  }
}
// Every element of an MF weight tensor at the top node, positive sign (or
// random signs: neg_alt).
inline void SaturateMfw(std::vector<uint8_t>& d, bool neg_alt,
                        std::mt19937& g) {
  const mf::MfwView v = mf::ParseMfw(d.data(), d.size());
  uint8_t* el = Writable(d, v.elem);
  for (size_t r = 0; r < v.rows; ++r) {
    for (size_t k = 0; k < v.cols; ++k) {
      const uint32_t top = (1u << (v.w - 1)) - 1,
                     code =
                         top | ((neg_alt && (g() & 1)) ? (1u << (v.w - 1)) : 0);
      v.geometry.WriteCode(el, r, k, code);
    }
  }
}
// Random activations of w bits (8: MF8-A, 16: MF16-A) with a scale byte per
// block of 32 (any byte 0..127): every code is valid; extreme: only the top
// magnitude with a random sign and one of the corner scale bytes x = 0 / 15
// with mu = 8 / 15. cols % 32 == 0.
inline std::vector<uint8_t> RandomAct(std::mt19937& g, size_t rows, size_t cols,
                                      int kx = 0, bool extreme = false,
                                      int w = 8) {
  const size_t bytes = size_t(w / 8), st = mf::Align16(cols * bytes),
               sst = mf::Align16(cols / 32);
  const int16_t k16 = int16_t(kx);
  const uint32_t r = uint32_t(rows), c = uint32_t(cols);
  std::array<uint8_t, 16> head{'M', 'F', 'A', 'C', uint8_t(w), 1};
  std::memcpy(head.data() + 6, &k16, 2);
  std::memcpy(head.data() + 8, &r, 4);
  std::memcpy(head.data() + 12, &c, 4);
  std::vector<uint8_t> d(head.begin(), head.end());
  d.resize(16 + st * rows + sst * rows, 0);
  for (size_t i = 0; i < rows; ++i)
    for (size_t k = 0; k < cols; ++k) {
      const uint32_t sign = uint32_t(g() & 1) << (w - 1),
                     top = (1u << (w - 1)) - 1;
      const uint32_t code =
          extreme ? (top | sign) : uint32_t(g()) & ((1u << w) - 1);
      for (size_t by = 0; by < bytes; ++by)
        d[16 + i * st + k * bytes + by] = uint8_t(code >> (8 * by));
    }
  static const uint8_t kCorner[4] = {0, 7, 120, 127};
  for (size_t i = 0; i < rows; ++i)
    for (size_t j = 0; j < cols / 32; ++j)
      d[16 + st * rows + i * sst + j] =
          extreme ? kCorner[g() & 3] : uint8_t(g() & 127);
  return d;
}
// Every activation at the top node with sign +, or with alternating random
// signs; every scale byte at the largest value (x = 15, mu = 15).
inline void SaturateAct(std::vector<uint8_t>& d, bool neg_alt,
                        std::mt19937& g) {
  const mf::ActView v = mf::ParseAct(d.data(), d.size());
  uint8_t *c = Writable(d, v.codes), *sc = Writable(d, v.scale);
  const size_t bytes = size_t(v.w / 8);
  for (size_t i = 0; i < v.rows; ++i)
    for (size_t k = 0; k < v.cols; ++k) {
      const uint32_t code = ((1u << (v.w - 1)) - 1) |
                            ((neg_alt && (g() & 1)) ? (1u << (v.w - 1)) : 0u);
      for (size_t by = 0; by < bytes; ++by)
        c[i * v.stride + k * bytes + by] = uint8_t(code >> (8 * by));
    }
  for (size_t i = 0; i < v.rows; ++i)
    for (size_t j = 0; j < v.cols / 32; ++j) sc[i * v.sstride + j] = 127;
}
// Operands for the scale rule of MF16-A at its exact boundary: each weight row
// has one nonzero element (K = 1, random sign, a row in eight holds zero, the
// first row of every block of 32 rows is positive), each token one nonzero
// activation (K = 1) with the scale byte 8 x' (mu 8, x' = 0 .. 5), the tensor
// scale t has the significand mt = 24063 2^9 (Kmax / 2 = 24063) and the row
// scale Q of a block is m 2^j (m = 8..15). The largest output of a block is
// then exactly (m - 8, x) of the scale rule for x = j + x' + const: moving the
// output scale ko moves the boundary over the exponents, and floor (x < 0) and
// saturation (x > 15) occur too. With `steps` (profile Q) the first step must
// be 1, so that the code 1 is the lattice integer 1.
inline void MakeBoundary(std::mt19937& g, int w, int b, size_t M, size_t N,
                         size_t K, std::vector<uint8_t>& da,
                         std::vector<uint8_t>& dx, int xw = 8,
                         mf::Layout layout = mf::Layout::kLane,
                         const uint8_t* steps = nullptr) {
  std::vector<int> good;
  for (int r = 1; r < 256; ++r) {
    int64_t q = mf::kQ.q[r];
    while (q >= 16 && !(q & 1)) q >>= 1;
    if (q >= 8 && q < 16) good.push_back(r);
  }
  da = RandomTensor(g, M, K, w, b, false, layout, steps);
  const mf::BsmfView A0 = mf::ParseBsmf(da.data(), da.size());
  const float t = 12320256.0f / 16777216.0f;
  std::memcpy(da.data() + 16, &t, 4);
  uint8_t* el = Writable(da, A0.elem);
  uint8_t* rc = Writable(da, A0.rowcode);
  uint8_t* rel = Writable(da, A0.relcode);
  std::memset(el, 0, A0.geometry.size - A0.geometry.elem_offset);
  std::memset(rel, 0, A0.geometry.elem_offset - A0.geometry.relcode_offset);
  std::vector<int> rho((M + 31) / 32);
  std::generate(rho.begin(), rho.end(),
                [&] { return good[g() % good.size()]; });
  for (size_t i = 0; i < M; ++i) {
    rc[i] = uint8_t(rho[i / 32]);
    const unsigned r = g() % 8;
    A0.geometry.WriteCode(el, i, 0,
                          r == 0 ? 0 : 1u | ((g() & 1) ? (1u << (w - 1)) : 0u));
  }
  for (size_t i = 0; i < M; i += 32) A0.geometry.WriteCode(el, i, 0, 1);
  dx = RandomAct(g, N, K, 0, false, xw);
  const mf::ActView X0 = mf::ParseAct(dx.data(), dx.size());
  uint8_t* xc = Writable(dx, X0.codes);
  uint8_t* xs = Writable(dx, X0.scale);
  for (size_t n = 0; n < N; ++n) {
    std::memset(xc + n * X0.stride, 0, X0.stride);
    xc[n * X0.stride] = 1;
    std::memset(xs + n * X0.sstride, 0, X0.sstride);
    xs[n * X0.sstride] = uint8_t(8 * (g() % 6));
  }
}
