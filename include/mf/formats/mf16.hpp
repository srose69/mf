// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// MF16-U, the output format of a dot product: 16-bit codes (sign in bit 15,
// magnitude index m), profile U with K = m + max(0, m - 17408) and h = 13,
// times a static output scale 2^ko: the value of a code is
// (+/-) K 2^(ko - 13). The exact result of a dot product, num 2^E (an integer
// num, see out.hpp), is rounded once to the nearest node, ties toward the
// smaller magnitude, saturating at the top node.
#ifndef MF_FORMATS_MF16_HPP_
#define MF_FORMATS_MF16_HPP_

#include <cmath>

#include "mf/base.hpp"

namespace mf {

// The knee m0 = 2^14 + 1024 and the largest magnitude index of MF16-U.
constexpr uint32_t kMf16Knee = 17408, kMf16Top = 32767;

// Returns n 2^-s (s may be negative) rounded to the nearest integer, ties
// toward zero; results above 2^40 are returned as 2^40. Works on the two 64-bit
// halves of n.
MF_HDI uint64_t RshiftNearest(u128 n, int s) {
  constexpr uint64_t kCap = uint64_t(1) << 40;
  const uint64_t hi = uint64_t(n >> 64), lo = uint64_t(n);
  if (!(hi | lo)) return 0;
  if (s <= 0) return (BitLength(n) - s > 40) ? kCap : uint64_t(n << (-s));
  uint64_t q, up;
  if (s < 64) {  // q = n >> s, the remainder in the low s bits of lo.
    if (hi >> s) return kCap;
    q = (hi << (64 - s)) | (lo >> s);
    const uint64_t rem = lo & ((uint64_t(1) << s) - 1);
    const uint64_t half = uint64_t(1) << (s - 1);
    up = rem > half;
  } else if (s < 128) {
    const int t = s - 64;
    q = hi >> t;
    if (t == 0) {
      up = lo > (uint64_t(1) << 63);
    } else {
      const uint64_t rh = hi & ((uint64_t(1) << t) - 1);
      const uint64_t hh = uint64_t(1) << (t - 1);
      up = rh > hh || (rh == hh && lo != 0);
    }
  } else {
    return 0;  // n < 2^127: below one half.
  }
  if (q >= kCap)
    return kCap;  // Before the increment: 2^64 - 1 would wrap to 0.
  q += up;
  return q > kCap ? kCap : q;
}

// Returns the MF16-U code (sign in bit 15) of the nearest node to num 2^E; zero
// gives code 0.
MF_HDI uint16_t RoundMf16(i128 num, int E) {
  const uint32_t sign = num < 0 ? 0x8000u : 0u;
  const u128 n = num < 0 ? u128(0) - u128(num) : u128(num);
  // The nodes are the integers up to the knee and the even integers above it.
  uint64_t m = RshiftNearest(n, -E);
  if (m > kMf16Knee) m = RshiftNearest(n, 1 - E) + kMf16Knee / 2;
  if (m > kMf16Top) m = kMf16Top;
  return m ? uint16_t(m | sign) : uint16_t(0);
}

// Returns the lattice integer of an MF16-U magnitude index.
MF_HDI uint32_t Mf16K(uint32_t m) {
  return m + (m > kMf16Knee ? m - kMf16Knee : 0u);
}

// Returns the value of a static output code under the output scale 2^ko (exact
// in float: K < 2^16).
MF_HDI float Mf16Value(uint16_t code, int ko) {
  const float v = ldexpf(float(Mf16K(code & 0x7FFFu)), ko - 13);
  return (code & 0x8000u) ? -v : v;
}

}  // namespace mf

#endif  // MF_FORMATS_MF16_HPP_
