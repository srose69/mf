// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// MF16-A: MF16-U codes with a scale byte per block of 32 outputs (consecutive
// output features of one token; absent elements of the last block are zero). A
// block of N_j = acc_j Q_j mt (exact, 128 bit; N_j 2^E is the position on the
// static lattice, see out.hpp) has the scale s = mu 2^x (mu = 8 .. 15,
// x = 0 .. 15, byte 8 x + i, mu = 8 + i), the smallest one with
// s Kmax / 8 >= max_j |N_j| 2^E (Kmax = 48126 = K16 of the top node; if even
// mu = 15, x = 15 is too small the byte is 127 and the elements saturate; an
// all-zero block has byte 0), and the element codes are the nearest nodes of
// N_j 2^(E - x + 3) / mu. The value of a code is (+/-) K16(m) s 2^(ko - 16):
// byte 0 (s = 8) is the static format.
//
// Layout: codes Y[n][m], one row of Mf16aYstride(M) uint16 per token; scale
// bytes, one row of Mf16aSstride(M) bytes per token.
#ifndef MF_FORMATS_MF16A_HPP_
#define MF_FORMATS_MF16A_HPP_

#include "mf/formats/mf16.hpp"

namespace mf {

constexpr uint32_t kMf16Kmax = 48126;  // K16(kMf16Top) = 32767 + 15359.
// s Kmax of the largest scale (mu = 15), in units of 2^x.
constexpr uint64_t kMf16aTop = uint64_t(kMf16Kmax) * 15;

// Returns the smallest scale byte c = 8 x + i (s = (8 + i) 2^x) with
// s Kmax >= P 2^(e3 - 3), P = max |N_j| the exact magnitude and e3 = E + 3
// (P 2^e3 <= (8 + i) Kmax 2^x); 0 for P = 0 and for every P below the first
// scale, 127 when even the largest scale is too small. c is monotone in P, so
// the byte of a block is the maximum of the bytes of its elements. With
// C = ceil(P 2^e3) the condition is C <= (8 + i) Kmax 2^x (the right side is
// an integer): x is the smallest exponent with C <= 15 Kmax 2^x, i the
// smallest mantissa index with (8 + i) Kmax >= ceil(C / 2^x).
//
// The mutation switches of the tests (CMake option MF_MUTATE) are
// MF_MUTATE_A_GT and MF_MUTATE_A_MU below.
MF_HDI uint32_t Mf16aNeed(u128 P, int e3) {
  if (P == 0) return 0;
  const int L = BitLength(P);
  if (L - 1 + e3 >= 35) return 127;  // P 2^e3 >= 2^35 > 15 Kmax 2^15.
  uint64_t C;
  if (e3 >= 0) {
    C = uint64_t(P) << e3;  // P < 2^(35 - e3).
  } else if (e3 <= -128) {
    C = 1;
  } else {
    const int s = -e3;
    C = uint64_t(P >> s) + (((P << (128 - s)) != 0) ? 1u : 0u);
  }
  const int lc = BitLength(C);  // 1 .. 35.
  // 15 Kmax < 2^20: x - 1 is too small, x + 1 is enough.
  int x = lc > 20 ? lc - 20 : 0;
#ifdef MF_MUTATE_A_GT  // A test build: the comparison at the boundary is
                       // strict.
  if (C >= (kMf16aTop << x)) ++x;
#else
  if (C > (kMf16aTop << x)) ++x;
#endif
  if (x > 15) return 127;
  const uint32_t q =
      uint32_t((C + ((uint64_t(1) << x) - 1)) >> x);  // <= 15 Kmax.
#ifdef MF_MUTATE_A_MU  // A test build: the mantissa rounded down.
  const uint32_t k = q / kMf16Kmax;
#else
  const uint32_t k = (q + kMf16Kmax - 1) / kMf16Kmax;  // 1 .. 15.
#endif
  return 8u * uint32_t(x) + (k > 8 ? k - 8 : 0u);
}

// Returns n 2^-s / mu (mu = 8 .. 15) rounded to the nearest integer, ties
// toward zero; 2^40 for results of 2^21 / 15 and above. With a = floor(n 2^-s)
// = q mu + r1 and the low s bits `low` of n, the fraction of the quotient is
// (r1 + low 2^-s) / mu, above one half iff t = 2 r1 - mu is positive, or zero
// with low != 0, or -1 with low above 2^(s-1) (t <= -2 never).
MF_HDI uint64_t RdivNearest(u128 n, int s, uint32_t mu) {
  constexpr uint64_t kCap = uint64_t(1) << 40, kLim = uint64_t(1) << 21;
  if (n == 0) return 0;
  uint64_t a;
  u128 low = 0;
  if (s <= 0) {
    if (BitLength(n) - s > 21) return kCap;
    a = uint64_t(n << (-s));
  } else if (s >= 128) {
    return 0;  // n < 2^127: below 1/16.
  } else {
    const u128 h = n >> s;
    if (h >= kLim) return kCap;
    a = uint64_t(h);
    low = n & ((u128(1) << s) - 1);
  }
  // a < 2^21: floor(a mg 2^-25) = floor(a / mu) as mg mu - 2^25 < mu.
  const uint32_t a32 = uint32_t(a);
  const uint32_t mg = ((uint32_t(1) << 25) + mu - 1) / mu;
  const uint32_t q = uint32_t((uint64_t(a32) * mg) >> 25);
  const uint32_t r1 = a32 - q * mu;
  const int t = 2 * int(r1) - int(mu);
  const bool up = t > 0 || (t == 0 && low != 0) ||
                  (t == -1 && s > 0 && low > (u128(1) << (s - 1)));
  return uint64_t(q) + (up ? 1u : 0u);
}

// Returns the MF16-U code (sign in bit 15) of the nearest node to num 2^E / mu,
// mu = 8 .. 15 (ties toward the smaller magnitude, saturating): RoundMf16 with
// an exact division.
MF_HDI uint16_t RoundMf16Div(i128 num, int E, uint32_t mu) {
  const uint32_t sign = num < 0 ? 0x8000u : 0u;
  const u128 n = num < 0 ? u128(0) - u128(num) : u128(num);
  uint64_t m = RdivNearest(n, -E, mu);
  if (m > kMf16Knee) m = RdivNearest(n, 1 - E, mu) + kMf16Knee / 2;
  if (m > kMf16Top) m = kMf16Top;
  return m ? uint16_t(m | sign) : uint16_t(0);
}

// Returns the element code of N_j = num under the scale byte c of its block
// (E: of the tensor scales).
MF_HDI uint16_t Mf16aCode(i128 num, int E, uint32_t c) {
  return RoundMf16Div(num, E - int(c >> 3) + 3, 8u + (c & 7u));
}

// Return the strides of the MF16-A output Y[n][m] (n tokens, M output
// features): the codes of a token start every ystride uint16 (16-byte rows),
// the scale bytes of a token every sstride bytes (16-byte rows).
constexpr size_t Mf16aYstride(size_t M) { return (M * 2 + 15) / 16 * 8; }
constexpr size_t Mf16aSstride(size_t M) {
  return ((M + 31) / 32 + 15) / 16 * 16;
}

// Returns the value of an MF16-A code under the scale byte c of its block and
// the output scale 2^ko (exact in float: K16 mu < 2^20).
MF_HDI float Mf16aValue(uint16_t code, uint8_t c, int ko) {
  const float v = ldexpf(float(Mf16K(code & 0x7FFFu) * (8u + (c & 7u))),
                         int((c >> 3) & 15u) + ko - 16);
  return (code & 0x8000u) ? -v : v;
}

}  // namespace mf

#endif  // MF_FORMATS_MF16A_HPP_
