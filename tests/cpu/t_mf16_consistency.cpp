// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// The MF16-U rounding of the kernels (mf/formats/mf16.hpp, RoundMf16) against
// the encoder of the core MF library (mf/core/mf.hpp): same nodes, same ties
// toward the smaller magnitude, same saturation.
#include <cstdio>
#include <random>

#include "mf/core/mf.hpp"
#include "mf/formats/mf16.hpp"
#include "support/harness.hpp"

using mf::u128;
// Nearest MF16-U node to (-1)^neg * mag * 2^E, in units of the lattice integer
// of MF16-U, by the library encoder.
namespace {
uint16_t LibCode(u128 mag, bool neg, int E) {
  return uint16_t(mf::core::EncodeKey(mf::core::Format::kMF16U,
                                      mf::core::MakeKey(mag, E + 1), neg)
                      .code);
}
void Check(u128 mag, bool neg, int E) {
  const mf::i128 num = neg ? -mf::i128(mag) : mf::i128(mag);
  const uint16_t a = mf::RoundMf16(num, E), b = LibCode(mag, neg, E);
  const bool zero =
      (a & 0x7FFF) == 0 &&
      (b & 0x7FFF) == 0;  // the sign of a zero result is not part of this check
  MF_EXPECT(zero || a == b,
            "mag=%llu.%llu neg=%d E=%d: kernels %04x core library %04x",
            static_cast<unsigned long long>(mag >> 64),
            static_cast<unsigned long long>(mag), int(neg), E, a, b);
}
}  // namespace
int main() {
  std::mt19937_64 g(2026);
  constexpr uint32_t kNee = 17408, kTop = 32767;
  auto K = [&](uint32_t m) { return m <= kNee ? m : 2 * m - kNee; };
  // 1. random magnitudes of every bit length, every exponent that matters
  for (int rep = 0; rep < 400000; ++rep) {
    const int len = 1 + int(g() % 100);
    const u128 mag = (u128(g()) << 64 | g()) >> (128 - len);
    Check(mag, g() & 1, int(g() % 170) - 130);
  }
  // 2. exact midpoints between neighbouring nodes (ties) and the values one
  // unit either side, at several scales
  for (uint32_t m = 0; m < kTop; ++m) {
    const u128 k0 = K(m),
               k1 = K(m + 1);  // k1 - k0 is 1 below the knee and 2 above it
    for (int t = 0; t < 3; ++t) {
      const int sh = t == 0 ? 0 : int(g() % 40);
      const u128 mid2 = k0 + k1;  // twice the midpoint
      for (const u128 v : {mid2 - 1, mid2, mid2 + 1})
        for (const bool neg : {false, true}) Check(v << sh, neg, -1 - sh);
    }
  }
  // 3. saturation and the exponents at the ends
  for (const int E : {-130, -60, -20, 0, 1, 10, 40})
    for (const int len : {1, 16, 17, 31, 32, 33, 63, 64, 65, 100})
      for (const bool neg : {false, true}) Check(u128(1) << (len - 1), neg, E);
  // 4. a shift by s that leaves 2^64 - 1 and rounds up, in both shifts of
  // RoundMf16 (E = -s and 1 - s)
  for (int s = 1; s < 63; ++s) {
    const u128 big = u128(1) << (64 + s), h = u128(1) << (s - 1);
    for (const u128 m :
         {big + 1, big, big - 1, big - h + 1, big - h, big - h - 1})
      for (const int E : {-s, 1 - s})
        for (const bool neg : {false, true}) Check(m, neg, E);
  }
  return mf_test::Report(
      "MF16-U rounding, the kernels against the core library");
}
