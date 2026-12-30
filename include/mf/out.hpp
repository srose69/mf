// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// MF | the destination of the results of a dot-product kernel and the scales of
// the output. The result of a dot product of a BSMF row (row scale Q, tensor
// scale t) and an MF8 activation row (tensor exponent kx) is acc Q t / 256
// 2^(kx - 5) with an exact integer acc. With t = mt 2^e (mt the 24-bit
// significand of the float32) the output index is the nearest node of acc Q mt
// 2^E, E = e + kx - ko (the h of MF8 and MF16 cancel the 2^-8).
#ifndef MF_OUT_HPP_
#define MF_OUT_HPP_
#include <algorithm>
#include <cmath>

#include "mf/formats/mf16a.hpp"
namespace mf {
// The output format of a product: MF16 with a static scale 2^ko, or MF16-A (a
// scale byte per block of 32 outputs).
enum class Output : uint8_t { kMf16, kMf16a };
// Destination of a result: the exact 128-bit value acc Q (debug and tests, M x
// N: index m N + n) and / or the MF16 code with (mt, E) of the tensor scales.
// With `scale` set the codes are MF16-A: Y[n][m] at code[n ystride + m]
// (positions m .. ystride of the last block are written as zero) and the scale
// byte of block m / 32 of token n at scale[n sstride + m / 32].
struct Out {
  i128* exact = nullptr;
  uint16_t* code = nullptr;
  int64_t mt = 0;
  int E = 0;
  uint8_t* scale = nullptr;
  size_t ystride = 0, sstride = 0;
  MF_HDI void Put(size_t idx, int64_t acc, int64_t qa) const {
    const i128 v = i128(acc) * i128(qa);
    if (exact) exact[idx] = v;
    if (code && !scale) code[idx] = RoundMf16(v * i128(mt), E);
  }
  // The same for a sum that exceeds 64 bits (MF16-A activations: acc < 2^71 in
  // the worst case); acc Q < 2^93, times mt < 2^24.
  MF_HDI void Put(size_t idx, i128 acc, int64_t qa) const {
    const i128 v = acc * i128(qa);
    if (exact) exact[idx] = v;
    if (code && !scale) code[idx] = RoundMf16(v * i128(mt), E);
  }
};
// MF16-A encoding of M x N exact values num_j = acc Q mt (index m N + n) into
// the layout of Out (reference; the kernels fuse the same rule into their
// epilogues).
inline void Mf16aEncode(const i128* num, size_t M, size_t N, int E,
                        const Out& out) {
  const size_t ys = out.ystride, ss = out.sstride;
  for (size_t n = 0; n < N; ++n) {
    for (size_t b = 0; b * 32 < M; ++b) {
      u128 P = 0;
      for (size_t m = b * 32; m < std::min(M, b * 32 + 32); ++m) {
        const i128 v = num[m * N + n];
        const u128 a = v < 0 ? u128(0) - u128(v) : u128(v);
        if (a > P) P = a;
      }
      const uint32_t c = Mf16aNeed(P, E + 3);
      out.scale[n * ss + b] = uint8_t(c);
      for (size_t m = b * 32; m < std::min(M, b * 32 + 32); ++m)
        out.code[n * ys + m] = Mf16aCode(num[m * N + n], E, c);
    }
    for (size_t m = M; m < ys; ++m) out.code[n * ys + m] = 0;
    for (size_t b = (M + 31) / 32; b < ss; ++b) out.scale[n * ss + b] = 0;
  }
}
// Scales of a dot product: tensor scale t of the weights (float32), activation
// scale 2^kx, output scale 2^ko.
inline void Mf16Scales(float t, int kx, int ko, int64_t& mt, int& E) {
  int ex;
  const float f = std::frexp(std::fabs(t), &ex);
  mt = int64_t(std::ldexp(double(f), 24)) * (t < 0 ? -1 : 1);
  E = ex - 24 + kx - ko;
}
// Returns the exponent E of the exact sums of a product of MFW weights (their
// tensor exponent `exponent`, mfw.hpp) and activations (ActView::Exponent) for
// the output scale 2^ko: the sum acc is acc 2^(exponent + act_exponent - 5),
// the unit of the output 2^(ko - 13), so E = exponent + act_exponent + 8 - ko.
// The significand of the scale (Out::mt) is 1: MFW has no row scale and no
// float.
constexpr int MfwScales(int exponent, int act_exponent, int ko) {
  return exponent + act_exponent + 8 - ko;
}
}  // namespace mf
#endif  // MF_OUT_HPP_
