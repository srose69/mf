// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// MF4 elements for the Intel kernels (mf/formats/mf.hpp). A code has 4 bits:
// the sign in bit 3 and the magnitude index m in bits 0..2 (4 ranges of 2
// positions). A dword of a row is 8 codes, two to a byte, the low nibble first:
// element 8 j + 2 i of the dword j is the low nibble of its byte i, element
// 8 j + 2 i + 1 the high nibble. A chunk is 4 dword vectors (formats/mf.hpp
// for the interface of the elements).
//
// Profile U (MF4_U of the core library): K(m) = m + max(0, m - 6) =
// 0 1 2 3 4 5 6 8, the value (+/-) K 2^-1. The signed K of the 16 codes is a
// constant table of a byte shuffle.
//
// Profile Q: the step table D of the header of the tensor gives the lattice
// integers, K <= 127; the signed K of the 16 codes is the table of the same
// byte shuffle, made from the header (LatticeTables::signed_k).
#ifndef MF_KERNELS_CPU_INTEL_FORMATS_MF4_HPP_
#define MF_KERNELS_CPU_INTEL_FORMATS_MF4_HPP_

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

// Pair p = 4j + s holds the elements 8j + s and 8j + s + 4.
inline constexpr std::array<uint8_t, kChunk> kMf4Order =
    MakePerm([](size_t q) { return q / 8 * 8 + q % 8 / 2 + q % 2 * 4; });

// Returns the pair vectors of the dword vector `dwords` (the eight codes of
// each of the eight rows): `table` is the signed lattice integer of every code
// for a byte shuffle. A shuffle by the low nibbles gives the lattice integers
// of the even elements of the dword as bytes, by the high nibbles those of the
// odd ones; vpmaddubsw widens the byte 0 and the byte 2 of every dword (the
// pair vectors 0 and 1), or the byte 1 and the byte 3 (2 and 3), to the int16
// words of a pair. The vectors 0 .. 3 hold the pairs (8j + s, 8j + s + 4).
inline void LookupMf4(__m256i dwords, __m256i table, __m256i (&pairs)[4]) {
  const __m256i nibble = _mm256_set1_epi8(15);
  const __m256i even = _mm256_set1_epi16(0x0001);
  const __m256i odd = _mm256_set1_epi16(0x0100);
  const __m256i low_k =
      _mm256_shuffle_epi8(table, _mm256_and_si256(dwords, nibble));
  const __m256i high_k = _mm256_shuffle_epi8(
      table, _mm256_and_si256(_mm256_srli_epi16(dwords, 4), nibble));
  pairs[0] = _mm256_maddubs_epi16(even, low_k);
  pairs[1] = _mm256_maddubs_epi16(even, high_k);
  pairs[2] = _mm256_maddubs_epi16(odd, low_k);
  pairs[3] = _mm256_maddubs_epi16(odd, high_k);
}

// Decodes the chunk at `chunk` with the lattice table `table` into the groups
// of four pair vectors, one group a dword vector: the group j has the
// elements 8j .. 8j + 7.
template <class Emit>
inline void LoadMf4(const uint8_t* chunk, __m256i table, const Emit& emit) {
#pragma GCC unroll 4
  for (int j = 0; j < 4; ++j) {
    __m256i pairs[4];
    LookupMf4(Load(chunk + static_cast<size_t>(j) * kDwordStride), table,
              pairs);
    emit(4 * j, 8 * j, pairs);
  }
}

// ---------------------------------------------------------------- Profile U

// The decoder holds the knee of profile U, m0 = 6, as the constants of the
// table.
static_assert(ElementK(4, 6) == 6 && ElementK(4, 7) == 8, "decoder constants");

// Returns the signed lattice integer of every MF4 code of profile U (the sign
// is the bit 3 of the code).
constexpr std::array<int8_t, 16> Mf4LatticeU() {
  std::array<int8_t, 16> table = {};
  for (uint32_t code = 0; code < 16; ++code) {
    const int8_t k = static_cast<int8_t>(ElementK(4, code & 7));
    table[code] = (code & 8) != 0 ? static_cast<int8_t>(-k) : k;
  }
  return table;
}

template <>
struct Elem<4, ProfileU> {
  static constexpr int kPlanes = 1;
  static constexpr int kGroup = 4;

  template <class Emit>
  static void Load(const uint8_t* chunk, const LatticeTables& /*tables*/,
                   const Emit& emit) {
    static constexpr std::array<int8_t, 16> kLattice = Mf4LatticeU();
    LoadMf4(chunk, BroadcastTable(kLattice.data()), emit);
  }

  static const uint8_t* Perm() { return kMf4Order.data(); }
};

// ---------------------------------------------------------------- Profile Q

template <>
struct Elem<4, ProfileQ> {
  static constexpr int kPlanes = 1;
  static constexpr int kGroup = 4;

  template <class Emit>
  static void Load(const uint8_t* chunk, const LatticeTables& tables,
                   const Emit& emit) {
    LoadMf4(chunk, BroadcastTable(tables.signed_k), emit);
  }

  static const uint8_t* Perm() { return kMf4Order.data(); }
};

}  // namespace mf::intel

#endif  // MF_KERNELS_CPU_INTEL_FORMATS_MF4_HPP_
