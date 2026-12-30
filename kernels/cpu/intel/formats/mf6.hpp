// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// MF6 elements for the Intel kernels (mf/formats/mf.hpp). A code has 6 bits:
// the sign in bit 5 and the magnitude index m in bits 0..4 (8 ranges of 4
// positions). The codes of a row are a dense little-endian stream: four codes
// occupy three bytes, so a code can span two dwords. A chunk is 6 dword
// vectors, 16 codes in three of them (formats/mf.hpp for the interface of the
// elements).
//
// Profile U (MF6_U of the core library): K(m) = m + max(0, m - 20) =
// 0 .. 20, 22, 24 .. 42, the value (+/-) K 2^-3. No table: the constants below
// are literals.
//
// Profile Q: the step table D of the header of the tensor gives the lattice
// integers, K <= 1440 (MaxElement): the lookups of LatticeRegisters.
#ifndef MF_KERNELS_CPU_INTEL_FORMATS_MF6_HPP_
#define MF_KERNELS_CPU_INTEL_FORMATS_MF6_HPP_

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

// Pair p = 2g + s holds the elements 4g + 1 - s and 4g + 3 - s.
inline constexpr std::array<uint8_t, kChunk> kMf6Order =
    MakePerm([](size_t q) { return q / 4 * 4 + 1 - q % 4 / 2 + q % 2 * 2; });

// Returns the byte shuffle that makes of bytes 0 .. 2 of every dword the word
// (b0, b1, b1, b2): the three bytes of a group of four codes, the middle byte
// twice.
inline __m256i LowGroupShuffle() {
  return _mm256_setr_epi8(0, 1, 1, 2, 4, 5, 5, 6, 8, 9, 9, 10, 12, 13, 13, 14,
                          0, 1, 1, 2, 4, 5, 5, 6, 8, 9, 9, 10, 12, 13, 13, 14);
}

// Returns the same shuffle of bytes 1 .. 3 of every dword.
inline __m256i HighGroupShuffle() {
  return _mm256_setr_epi8(1, 2, 2, 3, 5, 6, 6, 7, 9, 10, 10, 11, 13, 14, 14, 15,
                          1, 2, 2, 3, 5, 6, 6, 7, 9, 10, 10, 11, 13, 14, 14,
                          15);
}

// Returns the four 6-bit codes of the group in the 24 bits that `shuffle`
// takes of every dword of `word`, as four bytes with a code in the low six bits
// of each, in the order (c1, c0, c3, c2). The shuffle makes the 16-bit halves
// (b0 b1) and (b1 b2); a multiply by 2^k, taking the high or the low half of
// the product, moves a masked code to its byte.
inline __m256i SpreadGroup6(__m256i word, __m256i shuffle) {
  const __m256i mask_high =
      _mm256_set1_epi32(static_cast<int32_t>(0xFC000FC0u));
  const __m256i scale_high = _mm256_set1_epi32(0x00400400);
  const __m256i mask_low = _mm256_set1_epi32(0x03F0003F);
  const __m256i scale_low = _mm256_set1_epi32(0x00100100);
  const __m256i d = _mm256_shuffle_epi8(word, shuffle);
  const __m256i high =
      _mm256_mulhi_epu16(_mm256_and_si256(d, mask_high), scale_high);
  const __m256i low =
      _mm256_mullo_epi16(_mm256_and_si256(d, mask_low), scale_low);
  return _mm256_or_si256(high, low);
}

// Calls group(g, codes) for the eight groups g = 0 .. 7 of four codes (the
// elements 4g .. 4g + 3) of the chunk at `chunk`, `codes` the spread codes of
// the eight rows (SpreadGroup6). The 96 bits of a row in three dword vectors
// are four groups of 24 bits: group 0 is the bytes 0 .. 2 of the dword 0,
// group 3 the bytes 1 .. 3 of the dword 2; group 1 is the last byte of the
// dword 0 and the first two of the dword 1, group 2 the last two of the dword 1
// and the first of the dword 2: the neighbouring dwords are put together by two
// 32-bit shifts and an or, and the shuffle takes the bytes. The chunk is two
// such thirds, the elements 0 .. 15 and 16 .. 31.
template <class Group>
inline void ForEachGroup6(const uint8_t* chunk, const Group& group) {
  const __m256i low = LowGroupShuffle();
  const __m256i high = HighGroupShuffle();
#pragma GCC unroll 2
  for (int third = 0; third < 2; ++third) {
    const uint8_t* dwords =
        chunk + static_cast<size_t>(third) * 3 * kDwordStride;
    const __m256i d0 = Load(dwords);
    const __m256i d1 = Load(dwords + kDwordStride);
    const __m256i d2 = Load(dwords + 2 * kDwordStride);
    const __m256i g1 =
        _mm256_or_si256(_mm256_srli_epi32(d0, 16), _mm256_slli_epi32(d1, 16));
    const __m256i g2 =
        _mm256_or_si256(_mm256_srli_epi32(d1, 16), _mm256_slli_epi32(d2, 16));
    group(4 * third, SpreadGroup6(d0, low));
    group(4 * third + 1, SpreadGroup6(g1, high));
    group(4 * third + 2, SpreadGroup6(g2, low));
    group(4 * third + 3, SpreadGroup6(d2, high));
  }
}

// ---------------------------------------------------------------- Profile U

// The decoder holds the knee of profile U, m0 = 20, as a constant.
static_assert(ElementK(6, 20) == 20 && ElementK(6, 21) == 22,
              "decoder constants");

// Returns the two pair vectors of a group of spread codes (SpreadGroup6): the
// magnitude m = code & 31 gives K = m + max(0, m - 20) <= 42, negated by
// vpsignb where the sign, the bit 5 moved to the bit 7, is set (K is 0 where
// the code is 0). The first vector takes the bytes 0 and 2 (c1 and c3) widened
// to int16 by vpmaddubsw, the second the bytes 1 and 3 (c0 and c2).
inline void DecodeMf6U(__m256i codes, __m256i (&pairs)[2]) {
  const __m256i magnitude = _mm256_set1_epi8(31);
  const __m256i knee = _mm256_set1_epi8(20);
  const __m256i even = _mm256_set1_epi16(0x0001);
  const __m256i odd = _mm256_set1_epi16(0x0100);
  const __m256i m = _mm256_and_si256(codes, magnitude);
  const __m256i k = _mm256_add_epi8(m, _mm256_subs_epu8(m, knee));
  const __m256i signed_k = _mm256_sign_epi8(k, _mm256_slli_epi16(codes, 2));
  pairs[0] = _mm256_maddubs_epi16(even, signed_k);
  pairs[1] = _mm256_maddubs_epi16(odd, signed_k);
}

template <>
struct Elem<6, ProfileU> {
  static constexpr int kPlanes = 1;
  static constexpr int kGroup = 2;

  template <class Emit>
  static void Load(const uint8_t* chunk, const LatticeTables& /*tables*/,
                   const Emit& emit) {
    ForEachGroup6(chunk, [&](int g, __m256i codes) {
      __m256i pairs[2];
      DecodeMf6U(codes, pairs);
      emit(2 * g, 4 * g, pairs);
    });
  }

  static const uint8_t* Perm() { return kMf6Order.data(); }
};

// ---------------------------------------------------------------- Profile Q

// Returns the two pair vectors of a group of spread codes (SpreadGroup6) by the
// lookups of the lattice of the tensor: the codes c1 and c3, then c0 and c2,
// each to an int16 lane.
inline void DecodeMf6Q(__m256i codes, const LatticeRegisters& lattice,
                       __m256i (&pairs)[2]) {
  pairs[0] = lattice.Signed<6>(_mm256_shuffle_epi8(codes, EvenCodes()));
  pairs[1] = lattice.Signed<6>(_mm256_shuffle_epi8(codes, OddCodes()));
}

template <>
struct Elem<6, ProfileQ> {
  static constexpr int kPlanes = 1;
  static constexpr int kGroup = 2;

  template <class Emit>
  static void Load(const uint8_t* chunk, const LatticeTables& tables,
                   const Emit& emit) {
    const LatticeRegisters lattice(tables);
    ForEachGroup6(chunk, [&](int g, __m256i codes) {
      __m256i pairs[2];
      DecodeMf6Q(codes, lattice, pairs);
      emit(2 * g, 4 * g, pairs);
    });
  }

  static const uint8_t* Perm() { return kMf6Order.data(); }
};

}  // namespace mf::intel

#endif  // MF_KERNELS_CPU_INTEL_FORMATS_MF6_HPP_
