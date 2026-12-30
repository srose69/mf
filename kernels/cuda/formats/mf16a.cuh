// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// MF16-A (formats/mf16a.hpp), as the activations and as the output of a
// product.
//
// Activations: the codes are MF16 (mf16.cuh), held as three int8 planes
// K16 = x0 + 2^7 x1 + 2^14 x2 with the sign on every plane. A block of 32 has
// the scale byte of MF8-A.
//
// Output: the 32 outputs of a scale block (consecutive rows of one column)
// are rounded with one scale byte, the smallest that holds the largest of
// them. The byte is monotone in |acc Q mt|, so a block takes the maximum of
// the bytes of its outputs. The routines follow the host ones (Mf16aNeed,
// RdivNearest) and give their results.
#ifndef MF_KERNELS_CUDA_FORMATS_MF16A_CUH_
#define MF_KERNELS_CUDA_FORMATS_MF16A_CUH_

#include <cstdint>

#include "kernels/cuda/common/args.hpp"
#include "kernels/cuda/common/limbs.cuh"
#include "kernels/cuda/common/portability.cuh"
#include "kernels/cuda/common/wide.cuh"
#include "kernels/cuda/formats/act.cuh"
#include "kernels/cuda/formats/mf16.cuh"
#include "mf/formats/mf16a.hpp"

namespace mf::cuda::kernels {

template <>
struct ActFormat<16> {
  using Accumulator = Acc96;
  static constexpr int kPlanes = 3;
  static constexpr int kPasses = 3;

  // Adds the weighted sum `sum` of plane `pass` of a block with the scale byte
  // `scale_byte`: sum mu 2^(x + 7 pass) into the 96-bit sum (kMuFolded as in
  // ActFormat<8>).
  template <bool kWideFold, bool kMuFolded>
  MF_DEVICE static void Fold(Acc96& acc, int sum, uint32_t scale_byte,
                             int pass) {
    const int mu = 8 + static_cast<int>(scale_byte & 7);
    const uint32_t shift =
        ((scale_byte >> 3) & 15) + 7u * static_cast<uint32_t>(pass);
    if constexpr (kWideFold) {
      AddProductShifted(acc, sum, mu, shift);
    } else {
      AddShifted(acc, kMuFolded ? sum : sum * mu, shift);
    }
  }

  // Adds the sums of a half chunk whose weights already carry mu.
  MF_DEVICE static void FoldPremultiplied(Acc96& acc, const int (&sums)[3],
                                          uint32_t scale_byte) {
    const uint32_t shift = (scale_byte >> 3) & 15;
    MF_UNROLL
    for (int plane = 0; plane < 3; ++plane) {
      AddShifted(acc, sums[plane], shift + 7u * static_cast<uint32_t>(plane));
    }
  }
};

// Returns ceil(P 2^(e3 - x)) for P < 2^(x - e3 + 22): below 2^22.
MF_DEVICE uint32_t CeilShifted(const U128& p, int e3, int x) {
  const int s = x - e3;
  if (s <= 0) return ShiftLeft(p, -s).w0;
  return ShiftRight(p, s).w0 + (HasBitsBelow(p, s) ? 1u : 0u);
}

// Returns the scale byte c = 8 x + i (s = (8 + i) 2^x) of the smallest scale
// with s Kmax >= P 2^(e3 - 3) for the magnitude `p`: 0 for P = 0, 127 when
// none suffices. With C = ceil(P 2^e3), the smallest x has
// ceil(C 2^-x) = ceil(P 2^(e3 - x)) <= 15 Kmax. P 2^(e3 - x) < 2^20 needs
// x >= base - 20 for base = bits(P) + e3, and x = base - 19 always suffices,
// so x is one of two candidates, and q = ceil(P 2^(e3 - x)) fits 21 bits.
MF_DEVICE uint32_t ScaleByteNeeded(const U128& p, int e3) {
  if (IsZero(p)) return 0;
  const int length = BitLength(p), base = length + e3;
  if (length - 1 + e3 >= 35) return 127;  // P 2^e3 >= 2^35 > 15 Kmax 2^15.
  int x = base > 20 ? base - 20 : 0;
  uint32_t q = CeilShifted(p, e3, x);
#ifdef MF_MUTATE_A_GT
  // A test build: the comparison at the boundary is strict.
  const bool next = q >= static_cast<uint32_t>(kMf16aTop);
#else
  const bool next = q > static_cast<uint32_t>(kMf16aTop);
#endif
  if (next) q = CeilShifted(p, e3, ++x);
  if (x > 15) return 127;
#ifdef MF_MUTATE_A_MU
  // A test build: the mantissa is rounded down.
  const uint32_t k = q / kMf16Kmax;
#else
  const uint32_t k = (q + kMf16Kmax - 1) / kMf16Kmax;  // 1 .. 15.
#endif
  return 8u * static_cast<uint32_t>(x) + (k > 8 ? k - 8 : 0u);
}

// Returns n 2^-s / mu rounded to the nearest integer, ties toward zero, or
// kRoundingCap for results of 2^21 / 15 and above. The division is the
// multiplication by ceil(2^25 / mu): for a < 2^21,
// floor(a ceil(2^25 / mu) 2^-25) = floor(a / mu).
MF_DEVICE uint32_t DivideNearest(const U128& n, int s, uint32_t mu) {
  constexpr uint32_t kLimit = uint32_t{1} << 21;
  if (IsZero(n)) return 0;
  uint32_t a;
  bool low_nonzero = false, low_above_half = false;
  if (s <= 0) {
    if (BitLength(n) - s > 21) return kRoundingCap;
    a = ShiftLeft(n, -s).w0;
  } else if (s >= 128) {
    return 0;
  } else {
    const U128 h = ShiftRight(n, s);
    if ((h.w1 | h.w2 | h.w3) != 0 || h.w0 >= kLimit) return kRoundingCap;
    a = h.w0;
    low_nonzero = HasBitsBelow(n, s);
    low_above_half =
        (ShiftRight(n, s - 1).w0 & 1) != 0 && HasBitsBelow(n, s - 1);
  }
  const uint32_t inverse = ((uint32_t{1} << 25) + mu - 1) / mu;
  const uint32_t q = __umulhi(a << 7, inverse);  // (a 2^7) inverse 2^-32.
  const int twice_remainder_minus_mu =
      2 * static_cast<int>(a - q * mu) - static_cast<int>(mu);
  const bool up = twice_remainder_minus_mu > 0 ||
                  (twice_remainder_minus_mu == 0 && low_nonzero) ||
                  (twice_remainder_minus_mu == -1 && s > 0 && low_above_half);
  return q + (up ? 1u : 0u);
}

// Returns the code of p 2^`exponent` under the scale byte `scale_byte` of its
// block: the nearest node of p 2^(exponent - x + 3) / mu.
MF_DEVICE uint16_t RoundMf16A(const SignedProduct& p, int exponent,
                              uint32_t scale_byte) {
  const int shifted = exponent - static_cast<int>(scale_byte >> 3) + 3;
  const uint32_t mu = 8u + (scale_byte & 7u);
  uint32_t m = DivideNearest(p.magnitude, -shifted, mu);
  if (m > kMf16Knee) {
    m = DivideNearest(p.magnitude, 1 - shifted, mu) + kMf16Knee / 2;
  }
  if (m > kMf16Top) m = kMf16Top;
  if (m == 0) return 0;
  return static_cast<uint16_t>(m | (p.negative ? 0x8000u : 0u));
}

// Stores the scale byte of block `block` of the token `token`, and after the
// last block the zero bytes up to the stride.
MF_DEVICE void StoreScaleByte(const Args& args, unsigned token, unsigned block,
                              uint32_t scale_byte) {
  const unsigned row = token * args.scale_stride_out;
  args.out_scales[row + block] = static_cast<uint8_t>(scale_byte);
  if ((block + 1) * 32 >= args.rows) {
    for (unsigned k = block + 1; k < args.scales_left; ++k) {
      args.out_scales[row + k] = 0;
    }
  }
}

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_FORMATS_MF16A_CUH_
