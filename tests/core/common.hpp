// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// Shared test helpers: tensor filling, bitwise comparison; the cases run in
// parallel (support/harness.hpp), CHECK counts a failure with its place.
#pragma once
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>

#include "mf/core/gemm.hpp"
#include "support/harness.hpp"
using namespace mf::core;

enum Fill : uint8_t { kRandom, kExtreme, kZeros, kSparse };
inline Tensor Make(std::mt19937& g, size_t rows, size_t cols, Format f,
                   int scale, int block, Fill fill, bool negscale = false) {
  Tensor t(rows, cols, f, scale, block);
  const uint32_t n = 1u << BitsOf(f), sign = n >> 1;
  for (size_t i = 0; i < t.Size(); ++i) {
    uint32_t c;
    switch (fill) {
      case kRandom:
        c = mf_test::Draw(g) % n;
        break;
      case kExtreme:
        c = (g() % 3 == 0) ? (sign - 1) | (g() & 1 ? sign : 0)
                           : (sign - 1) | (i & 1 ? sign : 0);
        break;
      case kZeros:
        c = (g() % 2) ? 0 : sign;
        break;
      default:
        c = (g() % 8 == 0) ? mf_test::Draw(g) % n : ((g() % 2) ? 0 : sign);
        break;
    }
    t.Set(i, c);
  }
  if (block)
    for (size_t i = 0; i < rows * t.BlocksPerRow(); ++i) {
      const size_t nb = t.BlocksPerRow();
      uint32_t c = mf_test::Draw(g) % 0x8000u;
      if (negscale && g() % 4 == 0) c |= 0x8000u;
      if (fill == kExtreme && !negscale) c = 0x7fff - (mf_test::Draw(g) % 3);
      t.SetBscale(i / nb, i % nb, uint16_t(c));
    }
  return t;
}
// The floats and the 32-bit words hold the same bits.
inline bool SameBits(const std::vector<float>& f,
                     const std::vector<uint32_t>& w) {
  if (f.size() != w.size()) return false;
  for (size_t i = 0; i < f.size(); ++i) {
    uint32_t x;
    std::memcpy(&x, &f[i], sizeof x);
    if (x != w[i]) return false;
  }
  return true;
}
inline bool Same(const Tensor& a, const Tensor& b) {
  if (a.Rows() != b.Rows() || a.Cols() != b.Cols() || a.flags != b.flags ||
      a.format() != b.format() || a.Scale() != b.Scale())
    return false;
  return a.DenseBytes() == b.DenseBytes();
}

// Reference exact sums of all row pairs: M*N values (via ref::DotProduct).
inline std::vector<i128> RefDots(const Tensor& A, const Tensor& B) {
  const ref::Mat a(A), b(B);
  std::vector<i128> d(A.Rows() * B.Rows());
  for (size_t i = 0; i < A.Rows(); ++i)
    for (size_t j = 0; j < B.Rows(); ++j)
      d[i * B.Rows() + j] = ref::DotProduct(a, i, b, j).sum;
  return d;
}
// Output scale putting the largest |sum| near the top of the dst range (shifted
// by `jitter` binades).
inline int PickOutScale(const Tensor& A, const Tensor& B, Format dst,
                        int jitter) {
  auto d = RefDots(A, B);
  const u128 mx = std::accumulate(
      d.begin(), d.end(), u128(0),
      [](u128 m, i128 v) { return std::max(m, detail::Mag128(v)); });
  if (!mx) return 0;
  const int q = detail::DotExponent(A, B);
  // |dot| * 2^q ~ kmax * 2^(scale-h)  =>  scale = q + h + log2(mx) - log2(kmax)
  const int s = q + LatticeH(dst) + int(BitWidth(mx)) -
                int(BitWidth(u128(Qu(dst).kmax))) + 1 + jitter;
  return std::max(kMinScale, std::min(kMaxScale, s));
}
