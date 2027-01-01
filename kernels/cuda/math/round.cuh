// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The rounding of numbers m 2^e (math/swiglu.cuh: a 32-bit mantissa with the
// top bit set) into MF16-A: the scale byte of a block from its largest number
// and the codes of the numbers under that byte. The results are those of
// ScaleByteNeeded and RoundMf16A (formats/mf16a.cuh) for the magnitude m 2^32
// at the exponent e - 32 + 13 - ko, which this file computes in words of 32
// bits (and one of 64 for the scale rule), with no 128-bit value.
//
// Writing t = e + 16 - ko, the number is m 2^t in the units 2^(ko - 16) of the
// scale byte 0 with mu = 1; a byte with the exponent x and the mantissa mu
// (formats/mf16a.hpp) takes it to the node index m 2^(t - x) / mu.
#ifndef MF_KERNELS_CUDA_MATH_ROUND_CUH_
#define MF_KERNELS_CUDA_MATH_ROUND_CUH_

#include <cstdint>

#include "kernels/cuda/common/portability.cuh"
#include "kernels/cuda/math/swiglu.cuh"
#include "mf/formats/mf16a.hpp"

namespace mf::cuda::kernels {

// The exponent of a number is biased by this much in its key, so that the key
// of a larger number is larger.
constexpr int kKeyBias = 1 << 20;

// Returns the exponent key of a number, the exponent as a word that orders the
// numbers by magnitude (first by this key, then by the mantissa); 0 for zero.
// The largest number of a block is found in two independent words: the largest
// exponent key, then the largest mantissa among the numbers of that key.
MF_DEVICE uint32_t ExponentKey(const Num& n) {
  return n.m == 0 ? 0u : static_cast<uint32_t>(n.e + kKeyBias);
}

// The multiplier of the division by Kmax of a number below 2^20 in two
// shifts: floor(n M / 2^36) = floor(n / Kmax) (the excess of M Kmax over 2^36
// is below Kmax, and n below 2^20, so n times it is below 2^36).
constexpr uint32_t kInverseOfKmax =
    static_cast<uint32_t>(((uint64_t{1} << 36) + kMf16Kmax - 1) / kMf16Kmax);

// Returns the scale byte (formats/mf16a.hpp) of the block whose largest number
// has the exponent key `exponent_key` and the mantissa `m`, for the output
// scale 2^ko: the smallest byte with s Kmax >= the value, 0 for zero, 127 when
// none is large enough.
//
// With V = m 2^t the value (m of 32 bits, top bit set) and B = 15 Kmax, the
// byte s = (8 + i) 2^x needs V <= (8 + i) Kmax 2^x. The exponent x is the
// smallest with m <= B 2^d, d = x - t, and x >= 0: d is 12, or 13 for an m
// above B 2^12, or -t when that is more. The mantissa is
// ceil(m / (Kmax 2^d)) = floor((m - 1) 2^-d / Kmax) + 1, taken above 8.
MF_DEVICE uint32_t ScaleByteOfKey(uint32_t exponent_key, uint32_t m, int ko) {
  const int t = static_cast<int>(exponent_key) - kKeyBias + 16 - ko;
  const int d = max(12 + (m > (kMf16aTop << 12) ? 1 : 0), -t);
  const int x = d + t;
  const uint32_t n =
      __funnelshift_rc(m - 1, 0u, static_cast<uint32_t>(d));  // (m - 1) >> d.
  const uint32_t quotient = __umulhi(n << 12, kInverseOfKmax) >> 16;
  const uint32_t excess = quotient > 7 ? quotient - 7 : 0u;
  const uint32_t byte = 8u * static_cast<uint32_t>(x) + excess;
  return m == 0 ? 0u : (x > 15 ? 127u : byte);
}

// The constants of a block for the codes: the multiplier ceil(2^25 / mu) of
// the division by mu and mu itself, and the exponent x of the byte.
struct BlockRounding {
  uint32_t mu;
  uint32_t inverse;
  int x;
};

// Returns ceil(2^25 / mu) for mu = 8 .. 15.
constexpr uint32_t InverseOfMu(uint32_t mu) {
  return ((uint32_t{1} << 25) + mu - 1) / mu;
}

// The multipliers of the division by mu, indexed by mu - 8.
// InverseOfMu is constexpr: nothing runs and nothing throws at start.
// NOLINTNEXTLINE(cert-err58-cpp)
__constant__ const uint32_t kInverseOfMu[8] = {
    InverseOfMu(8),  InverseOfMu(9),  InverseOfMu(10), InverseOfMu(11),
    InverseOfMu(12), InverseOfMu(13), InverseOfMu(14), InverseOfMu(15)};

MF_DEVICE BlockRounding RoundingOfByte(uint32_t byte) {
  const uint32_t mu = 8u + (byte & 7u);
  return BlockRounding{mu, kInverseOfMu[byte & 7u],
                       static_cast<int>(byte >> 3)};
}

// Returns m 2^-s / mu rounded to the nearest integer, ties toward zero, or the
// cap for 2^21 / 15 and above (DivideNearest of formats/mf16a.cuh for the
// magnitude m 2^32).
MF_DEVICE uint32_t NodeIndex(uint32_t m, int s, const BlockRounding& b) {
  constexpr uint32_t kCap = uint32_t{1} << 30;
  uint32_t a;
  bool low_nonzero = false, low_above_half = false;
  if (s <= 0) {
    if (32 - __clz(static_cast<int>(m)) - s > 21) return kCap;
    a = m << -s;
  } else if (s >= 32) {
    return 0;  // Below 1/8 of a node: the quotient is 0 and rounds down.
  } else {
    a = m >> s;
    if (a >= (uint32_t{1} << 21)) return kCap;
    const uint32_t low = m & ((uint32_t{1} << s) - 1);
    low_nonzero = low != 0;
    low_above_half = ((low >> (s - 1)) & 1u) != 0 &&
                     (low & ((uint32_t{1} << (s - 1)) - 1)) != 0;
  }
  const uint32_t q = __umulhi(a << 7, b.inverse);
  const int twice_remainder_minus_mu =
      2 * static_cast<int>(a - q * b.mu) - static_cast<int>(b.mu);
  const bool up = twice_remainder_minus_mu > 0 ||
                  (twice_remainder_minus_mu == 0 && low_nonzero) ||
                  (twice_remainder_minus_mu == -1 && s > 0 && low_above_half);
  return q + (up ? 1u : 0u);
}

// Returns the MF16-A code of the number under the byte of its block:
// `exponent` is t = e + 16 - ko.
MF_DEVICE uint16_t CodeOfNum(const Num& n, int exponent,
                             const BlockRounding& b) {
  if (n.m == 0) return 0;
  const int s = b.x - exponent;
  // The node above the knee is two lattice units apart: the rounding takes
  // half the quotient, and the index counts from the knee. That is the case
  // when the quotient q = m 2^-s / mu rounds to more than the knee, that is
  // when q > knee + 1/2 (a tie rounds down): 2 m > (2 knee + 1) mu 2^s.
  const bool above =
      s <= 0 ||
      (s < 32 &&
       (static_cast<unsigned long long>(n.m) << 1) >
           ((static_cast<unsigned long long>(2 * kMf16Knee + 1) * b.mu) << s));
  uint32_t node = NodeIndex(n.m, s + (above ? 1 : 0), b);
  if (above) node += kMf16Knee / 2;
  if (node > kMf16Top) node = kMf16Top;
  if (node == 0) return 0;
  return static_cast<uint16_t>(node | (n.negative ? 0x8000u : 0u));
}

// Returns the node of a number m 2^e (m with the top bit set, or 0) under a
// byte of its block that is not 127, as CodeOfNum without its sign: `shift` is
// s - 1 = x + ko - 17 - e (s = x - e - 16 + ko of CodeOfNum).
//
// With the byte below 127 no number of the block exceeds the top node, so
// h = floor(2 v), v = m 2^-s / mu, is below 2^21 and every shift is that of a
// positive count (a count of 32 or more is a zero). One division gives h and
// whether 2 v is an integer; with H = h + [2 v is not an integer] the node
// below the knee is round(v) = H >> 1 and above it round(v / 2) = (H + 1) >> 2
// (the nearest, a tie toward the smaller), counted from the knee.
//
// `inverse_shifted` is ceil(2^25 / mu) 2^7, the multiplier of the division of
// whole by mu (kInverseOfMu shifted). The node never exceeds the top node: v is
// at most the largest lattice integer of the byte.
MF_DEVICE uint32_t FastNode(uint32_t m, int shift, uint32_t mu,
                            uint32_t inverse_shifted) {
  const uint32_t count = static_cast<uint32_t>(shift);
  const uint32_t whole = __funnelshift_rc(m, 0u, count);
  const uint32_t low = m ^ __funnelshift_lc(0u, whole, count);
  const uint32_t quotient = __umulhi(whole, inverse_shifted);
  const uint32_t remainder = whole - quotient * mu;
  const uint32_t half = quotient + ((remainder | low) != 0 ? 1u : 0u);
  const uint32_t above = ((half + 1) >> 2) + kMf16Knee / 2;
  return half >= 2 * kMf16Knee + 2 ? above : half >> 1;
}

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_MATH_ROUND_CUH_
