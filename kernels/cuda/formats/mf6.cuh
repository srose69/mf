// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// MF6 elements (mf/formats/mf.hpp). A code has 6 bits: the sign in bit 5
// and the magnitude index m in bits 0..4 (8 ranges of 4 positions). In a
// tensor the codes are a dense little-endian stream: four codes occupy three
// bytes, element j of a group of four at the bits 6 j .. 6 j + 5 of the 24.
//
// Profile U (MF6_U of the core library): K(m) = m + max(0, m - 20) =
// 0 .. 20, 22, 24 .. 42, the value (+/-) K 2^-3. No table, the constants
// below are literals. Profile Q (a step table in the tensor header) is
// Elem<6, ProfileQ> of mf.cuh.
#ifndef MF_KERNELS_CUDA_FORMATS_MF6_CUH_
#define MF_KERNELS_CUDA_FORMATS_MF6_CUH_

#include <cstdint>

#include "kernels/cuda/common/load.cuh"
#include "kernels/cuda/common/portability.cuh"
#include "kernels/cuda/common/ptx.cuh"
#include "kernels/cuda/formats/mf.cuh"
#include "mf/formats/mf.hpp"

namespace mf::cuda::kernels {

// ---------------------------------------------------------------- Profile U

static_assert(ElementK(6, 20) == 20 && ElementK(6, 21) == 22 &&
                  0x6C6C6C6Cu == 0x01010101u * (128 - 20),
              "the decoder holds the constants of profile U");

// Decodes the four codes in the bytes kOffset .. kOffset + 2 of the eight
// bytes (`lo`, `hi`) into four int8 lattice integers, byte j the element j.
// The three bytes are spread to one code per byte (a byte permute and three
// selects), K = m + max(0, m - 20) is formed in all four bytes at once (no
// carry leaves a byte, K <= 42) and the sign is applied without borrows.
template <int kOffset>
MF_DEVICE uint32_t DecodeMf6U(uint32_t lo, uint32_t hi) {
  constexpr uint32_t kSelector = kOffset == 0   ? 0x2110u
                                 : kOffset == 1 ? 0x3221u
                                 : kOffset == 2 ? 0x4332u
                                                : 0x5443u;  // b0 b1 b1 b2
  const uint32_t x = __byte_perm(lo, hi, kSelector);
  uint32_t r = BitSelect(x, x << 2, 0x3F00u);
  r = BitSelect(r, x >> 4, 0x3F0000u);
  r = BitSelect(r, x >> 2, 0x3F000000u);
  r &= 0x3F3F3F3Fu;  // The four codes, one per byte.
  const uint32_t m = r & 0x1F1F1F1Fu, q = m + 0x6C6C6C6Cu;
  const uint32_t k = m + (q & Permute(q, 0, 0xBA98u) & 0x7F7F7F7Fu);
  const uint32_t negative = k & Permute(r << 2, 0, 0xBA98u);
  return ((k | 0x80808080u) - (negative << 1)) ^ 0x80808080u;
}

// A chunk of 32 elements is 192 bits (three 8-byte loads, six words p);
// w[i] are the elements 4 i .. 4 i + 3, from the bytes 3 i .. 3 i + 2.
template <>
struct Elem<6, ProfileU> {
  static constexpr int kPlanes = 1;
  static constexpr int kPlaneShift = 1;

  MF_DEVICE static void Load(const uint8_t* chunk, const int16_t* /*unused*/,
                             uint32_t (&w)[8]) {
    uint32_t t0[2], t1[2], t2[2];
    LoadGlobalWords<2>(chunk, t0);
    LoadGlobalWords<2>(chunk + 8, t1);
    LoadGlobalWords<2>(chunk + 16, t2);
    const uint32_t p[6] = {t0[0], t0[1], t1[0], t1[1], t2[0], t2[1]};
    w[0] = DecodeMf6U<0>(p[0], p[1]);
    w[1] = DecodeMf6U<3>(p[0], p[1]);
    w[2] = DecodeMf6U<2>(p[1], p[2]);
    w[3] = DecodeMf6U<1>(p[2], p[3]);
    w[4] = DecodeMf6U<0>(p[3], p[4]);
    w[5] = DecodeMf6U<3>(p[3], p[4]);
    w[6] = DecodeMf6U<2>(p[4], p[5]);
    w[7] = DecodeMf6U<1>(p[5], p[5]);
  }
};

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_FORMATS_MF6_CUH_
