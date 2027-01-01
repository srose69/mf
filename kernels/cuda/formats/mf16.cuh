// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// MF16 codes (formats/mf16.hpp): a code is 16 bits, the sign in bit 15 and the
// magnitude index m in bits 0..14 (32 ranges of 1024 positions). Profile U has
// the knee 17408 and the largest lattice integer 48126, K(m) = m + max(0,
// m - 17408), the value (+/-) K 2^-13.
//
// This file has two parts:
//   Elements  the weights of width 16 (mfw.cuh): Elem<16, ProfileU> and
//             Elem<16, ProfileQ> of mf.cuh, three int8 planes of 7 bits.
//   Output    the rounding of an exact result p 2^E to the nearest node (ties
//             toward the smaller magnitude, saturating) and the store of the
//             outputs of a product. The routines follow the host ones
//             (RshiftNearest, RoundMf16) and give their results; the tests run
//             both on the same values.
#ifndef MF_KERNELS_CUDA_FORMATS_MF16_CUH_
#define MF_KERNELS_CUDA_FORMATS_MF16_CUH_

#include <cstdint>

#include "kernels/cuda/common/args.hpp"
#include "kernels/cuda/common/limbs.cuh"
#include "kernels/cuda/common/load.cuh"
#include "kernels/cuda/common/portability.cuh"
#include "kernels/cuda/common/ptx.cuh"
#include "kernels/cuda/formats/mf.cuh"
#include "mf/formats/mf16.hpp"

namespace mf::cuda::kernels {

// ------------------------------------------------------------------ Elements
//
// A lattice integer of MF16 is K = x0 + 2^7 x1 + 2^14 x2 in three int8
// planes with the sign on every plane (|x0|, |x1| <= 127; |x2| <= 2 for
// profile U, <= 7 for profile Q, K <= 131071, formats/mfw.hpp). A chunk of 32
// elements is 512 bits: four 16-byte loads, sixteen dwords of two codes each,
// the elements 2 i and 2 i + 1 in dword i, the lower code first.

// ---------------------------------------------------------------- Profile U

static_assert(kMf16Knee == 17408 && kMf16Top == 32767,
              "the decoder holds the constants of profile U");

// Returns the planes with the sign `negative` (0xFF in the bytes of a negative
// element) applied: the digits are below 128, so no carry leaves a byte.
MF_DEVICE uint32_t ApplySign(uint32_t digits, uint32_t negative) {
  return ((digits | 0x80808080u) - ((digits & negative) << 1)) ^ 0x80808080u;
}

// Decodes the codes of the dwords `a` (elements 0 and 1) and `b` (2 and 3)
// into the three int8 planes of their lattice integers, byte j the element j.
// K = m + max(0, m - 17408) < 2^16 is formed in both halves of a dword at once
// (a saturating halfword subtract, a 32-bit add: no carry leaves a half), the
// digits are masked out of it, and a byte permute puts the digits of the four
// elements in the four bytes of a plane.
MF_DEVICE void DecodeMf16U(uint32_t a, uint32_t b, uint32_t& plane0,
                           uint32_t& plane1, uint32_t& plane2) {
  constexpr uint32_t kKnee = (kMf16Knee << 16) | kMf16Knee;
  constexpr uint32_t kDigit = 0x007F007Fu, kTop = 0x00030003u;
  const uint32_t ma = a & 0x7FFF7FFFu, mb = b & 0x7FFF7FFFu;
  const uint32_t ka = ma + __vsubus2(ma, kKnee);
  const uint32_t kb = mb + __vsubus2(mb, kKnee);
  const uint32_t negative = Permute(__byte_perm(a, b, 0x7531u), 0, 0xBA98u);
  plane0 = ApplySign(__byte_perm(ka & kDigit, kb & kDigit, 0x6420u), negative);
  plane1 = ApplySign(
      __byte_perm((ka >> 7) & kDigit, (kb >> 7) & kDigit, 0x6420u), negative);
  plane2 = ApplySign(__byte_perm((ka >> 14) & kTop, (kb >> 14) & kTop, 0x6420u),
                     negative);
}

// w[8 p + i] is plane p of the elements 4 i .. 4 i + 3.
template <>
struct Elem<16, ProfileU> {
  static constexpr int kPlanes = 3;
  static constexpr int kPlaneShift = 7;

  MF_DEVICE static void Load(const uint8_t* chunk, const int16_t* /*lattice*/,
                             uint32_t (&w)[24]) {
    uint32_t words[16];
    LoadGlobalWords<16>(chunk, words);
    MF_UNROLL
    for (int i = 0, dword = 0; i < 8; ++i, dword += 2) {
      DecodeMf16U(words[dword], words[dword + 1], w[i], w[8 + i], w[16 + i]);
    }
  }
};

// ---------------------------------------------------------------- Profile Q

// The lattice integer is K = A[G] + J D[G] with G = m >> 10 and J = m & 1023
// (formats/mfw.hpp): `table` holds A[0 .. 31] and then D[0 .. 31], in shared
// memory. K reaches 131071, which does not fit the halves of a dword, so the
// four elements of a word are decoded one at a time.
template <>
struct Elem<16, ProfileQ> {
  static constexpr int kPlanes = 3;
  static constexpr int kPlaneShift = 7;

  MF_DEVICE static void Load(const uint8_t* chunk, const int32_t* table,
                             uint32_t (&w)[24]) {
    uint32_t words[16];
    LoadGlobalWords<16>(chunk, words);
    MF_UNROLL
    for (int i = 0, dword = 0; i < 8; ++i, dword += 2) {
      uint32_t plane0 = 0, plane1 = 0, plane2 = 0;
      MF_UNROLL
      for (int e = 0; e < 4; ++e) {
        const uint32_t code =
            (words[dword + e / 2] >> (16 * (e & 1))) & 0xFFFFu;
        const uint32_t m = code & 0x7FFFu, range = m >> 10;
        const uint32_t k = static_cast<uint32_t>(
            table[range] + static_cast<int32_t>(m & 1023u) * table[32 + range]);
        const uint32_t negative = (code >> 15) != 0 ? 0xFFFFFFFFu : 0u;
        plane0 |= Digit(k & 127u, negative) << (8 * e);
        plane1 |= Digit((k >> 7) & 127u, negative) << (8 * e);
        plane2 |= Digit(k >> 14, negative) << (8 * e);
      }
      w[i] = plane0;
      w[8 + i] = plane1;
      w[16 + i] = plane2;
    }
  }

 private:
  // Returns the byte of the digit `digit` with the sign `negative`.
  MF_DEVICE static uint32_t Digit(uint32_t digit, uint32_t negative) {
    return ((digit ^ negative) - negative) & 0xFFu;
  }
};

// -------------------------------------------------------------------- Output

// The roundings saturate at 2^30: a result above the top node is the top
// node, whatever it is.
constexpr uint32_t kRoundingCap = uint32_t{1} << 30;

// Returns n 2^-s rounded to the nearest integer, ties toward zero, or
// kRoundingCap for results of kRoundingCap and above.
MF_DEVICE uint32_t ShiftRightNearest(const U128& n, int s) {
  if (IsZero(n)) return 0;
  if (s <= 0) {
    return BitLength(n) - s > 30 ? kRoundingCap : ShiftLeft(n, -s).w0;
  }
  if (s >= 128) return 0;  // n < 2^127: below one half.
  const U128 h = ShiftRight(n, s);
  if ((h.w1 | h.w2 | h.w3) != 0 || h.w0 >= kRoundingCap) return kRoundingCap;
  // The remainder exceeds half iff bit s - 1 is set and a bit below it is.
  const U128 h1 = ShiftRight(n, s - 1);
  const bool up = (h1.w0 & 1) != 0 && HasBitsBelow(n, s - 1);
  return h.w0 + (up ? 1u : 0u);
}

// Returns the code of p 2^`exponent`. The nodes are the integers up to the
// knee and the even integers above it.
MF_DEVICE uint16_t RoundMf16(const SignedProduct& p, int exponent) {
  uint32_t m = ShiftRightNearest(p.magnitude, -exponent);
  if (m > kMf16Knee) {
    m = ShiftRightNearest(p.magnitude, 1 - exponent) + kMf16Knee / 2;
  }
  if (m > kMf16Top) m = kMf16Top;
  if (m == 0) return 0;
  return static_cast<uint16_t>(m | (p.negative ? 0x8000u : 0u));
}

// Returns |mt|, the significand of the tensor scale (constant for a launch).
MF_DEVICE uint32_t TensorMantissaAbs(const Args& args) {
  const int64_t mt = args.tensor_mantissa;
  return static_cast<uint32_t>(mt < 0 ? -mt : mt);
}

// Returns the scale q mt of an output row for the row scale `q` (below 2^21, 0
// past the last row) and the tensor significand: the product of an exact sum
// with it is formed once per output, the scale once per row.
MF_DEVICE RowTensor RowTensorOf(const Args& args, uint32_t q) {
  return MakeRowTensor(q, TensorMantissaAbs(args), args.tensor_mantissa < 0);
}

// Returns the product acc q mt of an exact sum with the scale of its row.
template <class Accumulator>
MF_DEVICE SignedProduct ScaleOutput(const Accumulator& acc,
                                    const RowTensor& scale) {
  return ScaleByRowTensor(ToAcc96(acc), scale);
}

// Returns the product acc q mt of an exact sum with the row scale `q` and the
// tensor significand.
template <class Accumulator>
MF_DEVICE SignedProduct ScaleOutput(const Args& args, const Accumulator& acc,
                                    uint32_t q) {
  return ScaleOutput(acc, RowTensorOf(args, q));
}

// Stores the result of the output at `index`: the exact acc Q on request
// (`exact_hi` not null), and the MF16 code unless the codes are written by an
// MF16-A epilogue (kCodesElsewhere).
template <bool kCodesElsewhere = false, class Accumulator>
MF_DEVICE void StoreOutput(const Args& args, unsigned index,
                           const Accumulator& acc, uint32_t q) {
  if (args.exact_hi != nullptr) {
    const ExactValue v = ToExactValue(ScaleByRow(ToAcc96(acc), q));
    args.exact_hi[index] = v.hi;
    args.exact_lo[index] = v.lo;
  }
  if constexpr (!kCodesElsewhere) {
    args.codes[index] =
        RoundMf16(ScaleOutput(args, acc, q), args.tensor_exponent);
  }
}

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_FORMATS_MF16_CUH_
