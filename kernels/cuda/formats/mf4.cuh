// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// MF4 elements (mf/formats/mf.hpp). A code has 4 bits: the sign in bit 3
// and the magnitude index m in bits 0..2 (4 ranges of 2 positions). In a
// tensor the codes are a dense little-endian stream, low nibble first: a
// 32-bit word holds the elements 8 i .. 8 i + 7, element 8 i + j at the bits
// 4 j .. 4 j + 3.
//
// Profile U (MF4_U of the core library): K(m) = m + max(0, m - 6) =
// 0 1 2 3 4 5 6 8, the value (+/-) K 2^-1. No table, the constants below are
// literals. Profile Q (a step table in the tensor header) is Elem<4, ProfileQ>
// of mf.cuh.
#ifndef MF_KERNELS_CUDA_FORMATS_MF4_CUH_
#define MF_KERNELS_CUDA_FORMATS_MF4_CUH_

#include <cstdint>

#include "kernels/cuda/common/load.cuh"
#include "kernels/cuda/common/portability.cuh"
#include "kernels/cuda/common/ptx.cuh"
#include "kernels/cuda/formats/mf.cuh"
#include "mf/formats/mf.hpp"

namespace mf::cuda::kernels {

// ---------------------------------------------------------------- Profile U

static_assert(ElementK(4, 6) == 6 && ElementK(4, 7) == 8,
              "the decoder holds the constants of profile U");

// Decodes the eight codes of the word `v` into two words of four int8 lattice
// integers: `w0` the elements 0..3 of the word, `w1` the elements 4..7 (byte
// j is element j). The magnitudes and their negatives are looked up by byte
// permutes (the three magnitude bits of every nibble select from the tables
// 0 1 2 3 and 4 5 6 8), the sign masks come from permutes in sign-replicate
// mode, one lop3 selects.
MF_DEVICE void DecodeMf4U(uint32_t v, uint32_t& w0, uint32_t& w1) {
  const uint32_t low_half = v & 0x7777u, high_half = (v >> 16) & 0x7777u;
  const uint32_t shifted = v << 4;
  const uint32_t sign_low = Permute(shifted, v, 0xD9C8u);
  const uint32_t sign_high = Permute(shifted, v, 0xFBEAu);
  w0 = BitSelect(__byte_perm(0x03020100u, 0x08060504u, low_half),
                 __byte_perm(0xFDFEFF00u, 0xF8FAFBFCu, low_half), sign_low);
  w1 = BitSelect(__byte_perm(0x03020100u, 0x08060504u, high_half),
                 __byte_perm(0xFDFEFF00u, 0xF8FAFBFCu, high_half), sign_high);
}

// A chunk of 32 elements is 128 bits (one 16-byte load, four words);
// w[2 i] and w[2 i + 1] are the elements 8 i .. 8 i + 7.
template <>
struct Elem<4, ProfileU> {
  static constexpr int kPlanes = 1;
  static constexpr int kPlaneShift = 1;

  MF_DEVICE static void Load(const uint8_t* chunk, const int16_t* /*unused*/,
                             uint32_t (&w)[8]) {
    uint32_t words[4];
    LoadGlobalWords<4>(chunk, words);
    MF_UNROLL
    // The offset stays far below 2^32: a 32-bit multiply is enough.
    // NOLINTBEGIN(bugprone-implicit-widening-of-multiplication-result)
    for (int i = 0; i < 4; ++i) DecodeMf4U(words[i], w[2 * i], w[2 * i + 1]);
    // NOLINTEND(bugprone-implicit-widening-of-multiplication-result)
  }
};

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_FORMATS_MF4_CUH_
