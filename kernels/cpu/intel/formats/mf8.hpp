// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// MF8 elements for the Intel kernels (mf/formats/mf.hpp). A code is a byte: the
// sign in bit 7 and the magnitude index m in bits 0..6 (16 ranges of 8
// positions). A chunk is 8 dword vectors, a dword four codes, one to a byte
// (formats/mf.hpp for the interface of the elements).
//
// Profile U (MF8_U of the core library): K(m) = m + max(0, m - 72) =
// 0 .. 72, 74 .. 182, the value (+/-) K 2^-5. No table: the constants below
// are literals. K does not fit an int8 but fits the int16 word of a pair.
//
// Profile Q: the step table D of the header of the tensor gives the lattice
// integers, K <= 1440 (MaxElement): the lookups of LatticeRegisters.
#ifndef MF_KERNELS_CPU_INTEL_FORMATS_MF8_HPP_
#define MF_KERNELS_CPU_INTEL_FORMATS_MF8_HPP_

#include <immintrin.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include "kernels/cpu/intel/common/intrinsics.hpp"
#include "kernels/cpu/intel/common/row.hpp"
#include "kernels/cpu/intel/common/tiling.hpp"
#include "kernels/cpu/intel/formats/mf.hpp"
#include "mf/formats/mf.hpp"

namespace mf::intel {

// ------------------------------------------------------------- Both profiles

// Pair p = 2j + s holds the elements 4j + s and 4j + s + 2.
inline constexpr std::array<uint8_t, kChunk> kMf8Order =
    MakePerm([](size_t q) { return q / 4 * 4 + q % 4 / 2 + q % 2 * 2; });

// Calls group(j, codes) for the eight dword vectors j = 0 .. 7 of the chunk at
// `chunk`, `codes` the four codes of each of the eight rows (the elements
// 4j .. 4j + 3).
template <class Group>
inline void ForEachGroup8(const uint8_t* chunk, const Group& group) {
#pragma GCC unroll 8
  for (int j = 0; j < 8; ++j) {
    group(j, Load(chunk + static_cast<size_t>(j) * kDwordStride));
  }
}

// ---------------------------------------------------------------- Profile U

// The decoder holds the knee of profile U, m0 = 72, as a constant.
static_assert(ElementK(8, 72) == 72 && ElementK(8, 73) == 74,
              "decoder constants");

// Returns the two pair vectors of the four codes of every row in `codes`:
// the magnitude m = code & 127 of every byte gives K = m + max(0, m - 72)
// <= 182 as an unsigned byte. The sign of the code, as +1 or -1 in the even
// bytes of each pair of bytes (vpsignb of 1, 0 by the code; 0 for the code 0,
// whose K is 0), is multiplied by K and the products of a pair of bytes summed
// by vpmaddubsw: the other byte of the pair has the factor 0, so the int16 is
// the signed K of one byte. The first vector takes byte 0 and byte 2 of the
// dword, the second byte 1 and byte 3.
inline void DecodeMf8U(__m256i codes, __m256i (&pairs)[2]) {
  const __m256i magnitude = _mm256_set1_epi8(127);
  const __m256i knee = _mm256_set1_epi8(72);
  const __m256i even = _mm256_set1_epi16(0x0001);
  const __m256i odd = _mm256_set1_epi16(0x0100);
  const __m256i m = _mm256_and_si256(codes, magnitude);
  const __m256i k = _mm256_add_epi8(m, _mm256_subs_epu8(m, knee));
  pairs[0] = _mm256_maddubs_epi16(k, _mm256_sign_epi8(even, codes));
  pairs[1] = _mm256_maddubs_epi16(k, _mm256_sign_epi8(odd, codes));
}

template <>
struct Elem<8, ProfileU> {
  static constexpr int kPlanes = 1;
  static constexpr int kGroup = 2;

  template <class Emit>
  static void Load(const uint8_t* chunk, const LatticeTables& /*tables*/,
                   const Emit& emit) {
    ForEachGroup8(chunk, [&](int j, __m256i codes) {
      __m256i pairs[2];
      DecodeMf8U(codes, pairs);
      emit(2 * j, 4 * j, pairs);
    });
  }

  static const uint8_t* Perm() { return kMf8Order.data(); }
};

// ---------------------------------------------------------------- Profile Q

// Returns the two pair vectors of the four codes of every row in `codes` by the
// lookups of the lattice of the tensor: the codes of the bytes 0 and 2, then of
// the bytes 1 and 3, each to an int16 lane.
inline void DecodeMf8Q(__m256i codes, const LatticeRegisters& lattice,
                       __m256i (&pairs)[2]) {
  pairs[0] = lattice.Signed<8>(_mm256_shuffle_epi8(codes, EvenCodes()));
  pairs[1] = lattice.Signed<8>(_mm256_shuffle_epi8(codes, OddCodes()));
}

template <>
struct Elem<8, ProfileQ> {
  static constexpr int kPlanes = 1;
  static constexpr int kGroup = 2;

  template <class Emit>
  static void Load(const uint8_t* chunk, const LatticeTables& tables,
                   const Emit& emit) {
    const LatticeRegisters lattice(tables);
    ForEachGroup8(chunk, [&](int j, __m256i codes) {
      __m256i pairs[2];
      DecodeMf8Q(codes, lattice, pairs);
      emit(2 * j, 4 * j, pairs);
    });
  }

  static const uint8_t* Perm() { return kMf8Order.data(); }
};

}  // namespace mf::intel

#endif  // MF_KERNELS_CPU_INTEL_FORMATS_MF8_HPP_
