// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The MF family (mf/formats/mf.hpp): the codes of widths 4, 6, 8 and 16 are
// positions on an integer grid, and a value is (+/-) K 2^-h for the lattice
// integer K of the code. The weights of BSMF (bsmf.cuh) and the activations
// (mf8a.cuh, mf16a.cuh) are built on it.
//
// The interface of the elements of the weights is Elem<kWidth, Profile>.
//
//   ProfileU  the lattice integer follows from the code by a comparison, a
//             shift and an addition: K = m + max(0, m - m0); no table. One
//             specialization per width (mf4.cuh, mf6.cuh, mf8.cuh).
//   ProfileQ  the lattice integer is A[G] + J D[G] with a step table D in the
//             header of the tensor (paper, section 3.2): the table of K of the
//             tensor is read from shared memory. One definition for the three
//             widths (below).
//
// A specialization has:
//   kPlanes      the int8 planes of the lattice integers.
//   kPlaneShift  plane p counts 2^(kPlaneShift p): K = w0 + 2^kPlaneShift w1.
//   Load()       the 32 elements of a chunk (4 kWidth bytes in global memory,
//                the layout of the tensor) as int8x4 words, plane p in
//                w[8 p .. 8 p + 7]; the sign is on every plane. `lattice` is
//                the table of K of profile Q (2^(kWidth - 1) int16 values),
//                unused by profile U.
#ifndef MF_KERNELS_CUDA_FORMATS_MF_CUH_
#define MF_KERNELS_CUDA_FORMATS_MF_CUH_

#include <cstdint>
#include <type_traits>

#include "kernels/cuda/common/load.cuh"
#include "kernels/cuda/common/portability.cuh"

namespace mf::cuda::kernels {

struct ProfileU {};
struct ProfileQ {};

// Returns the tag of the profile: Q for kQ, U otherwise.
template <bool kQ>
using ProfileOf = std::conditional_t<kQ, ProfileQ, ProfileU>;

template <int kWidth, class Profile = ProfileU>
struct Elem;

// Loads the kWidth dwords of the 32 codes of a chunk.
template <int kWidth>
MF_DEVICE void LoadChunkWords(const uint8_t* chunk, uint32_t (&words)[kWidth]) {
  if constexpr (kWidth == 6) {
    uint32_t a[2], b[2], c[2];
    LoadGlobalWords<2>(chunk, a);
    LoadGlobalWords<2>(chunk + 8, b);
    LoadGlobalWords<2>(chunk + 16, c);
    words[0] = a[0];
    words[1] = a[1];
    words[2] = b[0];
    words[3] = b[1];
    words[4] = c[0];
    words[5] = c[1];
  } else {
    LoadGlobalWords<kWidth>(chunk, words);
  }
}

// ---------------------------------------------------------------- Profile Q

// Returns the code of element `e` of a chunk of kWidth dwords: the bits
// e kWidth .. e kWidth + kWidth - 1 of the stream, which may cross a dword.
template <int kWidth>
MF_DEVICE uint32_t CodeOf(const uint32_t (&words)[kWidth], int e) {
  const int bit = e * kWidth, word = bit / 32, shift = bit % 32;
  uint32_t code = words[word] >> shift;
  if (shift + kWidth > 32) code |= words[word + 1] << (32 - shift);
  return code & ((1u << kWidth) - 1);
}

// MF4-Q has one plane (K <= 127), MF6-Q and MF8-Q two (K = k0 + 128 k1).
template <int kWidth>
struct Elem<kWidth, ProfileQ> {
  static constexpr int kPlanes = kWidth == 4 ? 1 : 2;
  static constexpr int kPlaneShift = 7;

  MF_DEVICE static void Load(const uint8_t* chunk, const int16_t* lattice,
                             uint32_t (&w)[8 * kPlanes]) {
    uint32_t words[kWidth];
    LoadChunkWords<kWidth>(chunk, words);
    MF_UNROLL
    for (int i = 0; i < 8 * kPlanes; ++i) w[i] = 0;
    MF_UNROLL
    for (int e = 0; e < 32; ++e) {
      const uint32_t code = CodeOf<kWidth>(words, e);
      const uint32_t k =
          static_cast<uint32_t>(lattice[code & ((1u << (kWidth - 1)) - 1)]);
      const bool negative = (code >> (kWidth - 1)) != 0;
      MF_UNROLL
      for (int p = 0; p < kPlanes; ++p) {
        const uint32_t digit = (k >> (kPlaneShift * p)) & 127u;
        const uint32_t byte = (negative ? 0u - digit : digit) & 0xFFu;
        w[8 * p + e / 4] |= byte << (8 * (e % 4));
      }
    }
  }
};

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_FORMATS_MF_CUH_
