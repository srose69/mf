// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// MF8 elements (mf/formats/mf.hpp). A code is a byte: the sign in bit 7 and
// the magnitude index m in bits 0..6 (16 ranges of 8 positions). These are
// also the codes of the MF8-A activations (mf8a.cuh).
//
// Profile U (MF8_U of the core library): K(m) = m + max(0, m - 72) =
// 0 .. 72, 74 .. 182, the value (+/-) K 2^-5. K does not fit an int8, so an
// element is two planes, K = w0 + 2 w1. No table, the constants below are
// literals. Profile Q (a step table in the tensor header) is Elem<8, ProfileQ>
// of mf.cuh.
#ifndef MF_KERNELS_CUDA_FORMATS_MF8_CUH_
#define MF_KERNELS_CUDA_FORMATS_MF8_CUH_

#include <cstdint>

#include "kernels/cuda/common/load.cuh"
#include "kernels/cuda/common/portability.cuh"
#include "kernels/cuda/common/ptx.cuh"
#include "kernels/cuda/formats/mf.cuh"
#include "mf/formats/mf.hpp"

namespace mf::cuda::kernels {

// ---------------------------------------------------------------- Profile U

static_assert(ElementK(8, 72) == 72 && ElementK(8, 73) == 74 &&
                  ElementK(8, 127) == 182 &&
                  0x38383838u == 0x01010101u * (128 - 72),
              "the decoder holds the constants of profile U");

// Decodes the four codes of the word `v` (byte j the element j) into the two
// int8 planes of their lattice integers, byte j the element j: `plane0` is K
// for K <= 127 and `plane1` is K / 2 above (those K are even), 0 elsewhere;
// both planes carry the sign. K is formed in all four bytes at once (no carry
// leaves a byte, K <= 182) and the signs are applied without borrows.
MF_DEVICE void DecodeMf8U(uint32_t v, uint32_t& plane0, uint32_t& plane1) {
  const uint32_t m = v & 0x7F7F7F7Fu, q = m + 0x38383838u;
  const uint32_t k = m + (q & Permute(q, 0, 0xBA98u) & 0x7F7F7F7Fu);
  const uint32_t big = Permute(k, 0, 0xBA98u);       // Bytes with K > 127.
  const uint32_t negative = Permute(v, 0, 0xBA98u);  // Bytes with the sign.
  const uint32_t k0 = k & ~big, k1 = (k >> 1) & 0x7F7F7F7Fu & big;
  plane0 = ((k0 | 0x80808080u) - ((k0 & negative) << 1)) ^ 0x80808080u;
  plane1 = ((k1 | 0x80808080u) - ((k1 & negative) << 1)) ^ 0x80808080u;
}

// A chunk of 32 elements is 256 bits (two 16-byte loads, eight words);
// w[i] and w[8 + i] are the planes 0 and 1 of the elements 4 i .. 4 i + 3.
template <>
struct Elem<8, ProfileU> {
  static constexpr int kPlanes = 2;
  static constexpr int kPlaneShift = 1;

  MF_DEVICE static void Load(const uint8_t* chunk, const int16_t* /*unused*/,
                             uint32_t (&w)[16]) {
    uint32_t words[8];
    LoadGlobalWords<8>(chunk, words);
    MF_UNROLL
    for (int i = 0; i < 8; ++i) DecodeMf8U(words[i], w[i], w[8 + i]);
  }
};

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_FORMATS_MF8_CUH_
