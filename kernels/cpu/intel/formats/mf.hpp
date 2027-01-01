// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The MF family for the Intel kernels (mf/formats/mf.hpp): the codes of the
// widths 4, 6 and 8 are positions on an integer grid, and a value is
// (+/-) K 2^-h for the lattice integer K of the code. The weights of BSMF
// (bsmf.hpp) are built on it. This layer holds the element codes and nothing
// of the scales of a tensor: it turns the bit stream of a chunk of eight rows
// into the signed lattice integers, as the int16 pairs that DotPairs reads, a
// row to a lane; the weighting by T is the business of the tensor format
// (bsmf4.hpp, bsmf6.hpp, bsmf8.hpp).
//
// The interface of the elements is Elem<kWidth, Profile> (mf4.hpp, mf6.hpp,
// mf8.hpp), one file per width with both profiles in it:
//
//   ProfileU  the lattice integer follows from the code by a comparison, a
//             shift and an addition: K = m + max(0, m - m0); no table.
//   ProfileQ  the lattice integer is A[G] + J D[G] with a step table D in the
//             header of the tensor (paper, section 3.2): the tables of this
//             file (LatticeTables), read by byte shuffles. K <= 127 for MF4 and
//             1440 for MF6 and MF8 (MaxElement).
//
// A specialization has:
//   kPlanes   the int16 planes of the lattice integers: 1 (K itself), 2 for
//             MF16 (K = 256 hi + lo, hi in -512 .. 511, lo in 0 .. 255). The
//             vector of the plane p of the pair i of a panel is the vector
//             kPlanes i + p.
//   kGroup    the pair vectors that one call of the emitter takes.
//   Load()    decodes the chunk of eight rows at `chunk` (dword 0 of the chunk,
//             RowVector::Chunk); the groups of pair vectors go to the emitter
//             `emit(first, element, pairs)`: `pairs` are the vectors
//             first .. first + kGroup - 1 of the panel of the chunk, and
//             `element` is the first element of the group: all its elements
//             are in one block of the tensor. `tables` are the tables of the
//             lattice of the tensor, unused by profile U.
//   Perm()    the element at each position of a decoded chunk.
#ifndef MF_KERNELS_CPU_INTEL_FORMATS_MF_HPP_
#define MF_KERNELS_CPU_INTEL_FORMATS_MF_HPP_

#include <immintrin.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "kernels/cpu/intel/common/intrinsics.hpp"
#include "kernels/cpu/intel/common/tiling.hpp"
#include "mf/formats/mf.hpp"
#include "mf/formats/mfw.hpp"

namespace mf::intel {

struct ProfileU {};
struct ProfileQ {};

// Returns the tag of the profile: Q for kQ, U otherwise.
template <bool kQ>
using ProfileOf = std::conditional_t<kQ, ProfileQ, ProfileU>;

template <int kWidth, class Profile = ProfileU>
struct Elem;

// The elements of a decoded chunk: `element_at(q)` is the element at
// position q, for the pairs 2p, 2p + 1 of the panel at positions 2p, 2p + 1.
template <class F>
constexpr std::array<uint8_t, kChunk> MakePerm(F element_at) {
  std::array<uint8_t, kChunk> perm = {};
  for (size_t q = 0; q < kChunk; ++q) {
    perm[q] = static_cast<uint8_t>(element_at(q));
  }
  return perm;
}

// ---------------------------------------------------------------- Profile Q

// The lattice of profile Q as the decoders read it: byte tables of 16 entries
// for vpshufb, and for MF16 tables of 32 words for vpermd, made once per
// product from the header of the tensor.
struct LatticeTables {
  // MF4: the signed lattice integer of every code (K <= 127).
  alignas(16) int8_t signed_k[16];
  // MF6 and MF8: the start A[G] of every range, as two byte tables.
  alignas(16) uint8_t start_low[16];
  alignas(16) uint8_t start_high[16];
  // MF6 and MF8: the step D[G] of every range.
  alignas(16) uint8_t step[16];
  // MF16: the start A[G] and the step D[G] of the 32 ranges.
  alignas(32) int32_t start_word[32];
  alignas(32) int32_t step_word[32];
};

// Returns the tables of `lattice` (the lattice of a BSMF tensor, of any
// profile).
inline LatticeTables MakeTables(const ElementLattice& lattice) {
  LatticeTables tables = {};
  const int ranges = kH(lattice.w), positions = kR(lattice.w);
  for (int g = 0; g < ranges; ++g) {
    const int32_t start =
        lattice.k[static_cast<size_t>(g) * static_cast<size_t>(positions)];
    tables.start_low[g] = static_cast<uint8_t>(start & 255);
    tables.start_high[g] = static_cast<uint8_t>(start >> 8);
    tables.step[g] = lattice.steps[g];
  }
  if (lattice.w == 4) {
    for (uint32_t code = 0; code < 16; ++code) {
      const int32_t k = lattice.k[code & 7];
      tables.signed_k[code] = static_cast<int8_t>((code & 8) != 0 ? -k : k);
    }
  }
  return tables;
}

// Returns the tables of `lattice` (the lattice of an MF weight tensor of any
// width and profile).
inline LatticeTables MakeTables(const MfwLattice& lattice) {
  LatticeTables tables = {};
  for (int g = 0; g < lattice.ranges; ++g) {
    if (lattice.w == 16) {
      tables.start_word[g] = lattice.start[g];
      tables.step_word[g] = lattice.step[g];
    } else {
      tables.start_low[g] = static_cast<uint8_t>(lattice.start[g] & 255);
      tables.start_high[g] = static_cast<uint8_t>(lattice.start[g] >> 8);
      tables.step[g] = static_cast<uint8_t>(lattice.step[g]);
    }
  }
  if (lattice.w == 4) {
    for (uint32_t code = 0; code < 16; ++code) {
      tables.signed_k[code] = static_cast<int8_t>(lattice.SignedK(code));
    }
  }
  return tables;
}

// Returns the 16 bytes at `p` in both 128-bit halves (a table for vpshufb).
inline __m256i BroadcastTable(const void* p) {
  return _mm256_broadcastsi128_si256(Load128(p));
}

// A table of 32 int32 entries in four registers, for the lookups of the ranges
// of MF16: eight entries to a vpermd (which reads the low three bits of a
// lane), the choice among the four by the bits 3 and 4 (vblendvps reads the
// sign bit).
class WordTable32 {
 public:
  explicit WordTable32(const int32_t* t)
      : first_(Load(t)),
        second_(Load(t + 8)),
        third_(Load(t + 16)),
        fourth_(Load(t + 24)) {}

  // Returns the entries of the indices `index` (int32 lanes, 0..31).
  [[nodiscard]] __m256i Lookup(__m256i index) const {
    const __m256i bit3 = _mm256_slli_epi32(index, 28);
    const __m256i bit4 = _mm256_slli_epi32(index, 27);
    const __m256i low =
        Blend(_mm256_permutevar8x32_epi32(first_, index),
              _mm256_permutevar8x32_epi32(second_, index), bit3);
    const __m256i high =
        Blend(_mm256_permutevar8x32_epi32(third_, index),
              _mm256_permutevar8x32_epi32(fourth_, index), bit3);
    return Blend(low, high, bit4);
  }

 private:
  // Returns `b` where the sign bit of the lane of `select` is set, else `a`.
  static __m256i Blend(__m256i a, __m256i b, __m256i select) {
    return _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(a),
                                                _mm256_castsi256_ps(b),
                                                _mm256_castsi256_ps(select)));
  }

  __m256i first_;
  __m256i second_;
  __m256i third_;
  __m256i fourth_;
};

// Returns the shuffle that puts the bytes 0 and 2 of every dword in the low
// bytes of its two int16 words (zero in the high bytes).
inline __m256i EvenCodes() {
  return _mm256_setr_epi8(0, -128, 2, -128, 4, -128, 6, -128, 8, -128, 10, -128,
                          12, -128, 14, -128, 0, -128, 2, -128, 4, -128, 6,
                          -128, 8, -128, 10, -128, 12, -128, 14, -128);
}

// Returns the same shuffle of the bytes 1 and 3 of every dword.
inline __m256i OddCodes() {
  return _mm256_setr_epi8(1, -128, 3, -128, 5, -128, 7, -128, 9, -128, 11, -128,
                          13, -128, 15, -128, 1, -128, 3, -128, 5, -128, 7,
                          -128, 9, -128, 11, -128, 13, -128, 15, -128);
}

// The lookups of the lattice integers of profile Q for the widths 6 and 8: the
// three tables of the header in registers.
//
// K = A[G] + J D[G], the range G = m >> log2 R and the position J of the
// magnitude index m. The step D (an unsigned byte) and the start A (two bytes)
// of the range are three vpshufb on G, the product J D one vpmaddubsw (J is
// below 8, D below 256), and the sum an int16 add: exact for K below 2^15.
class LatticeRegisters {
 public:
  explicit LatticeRegisters(const LatticeTables& tables)
      : start_low_(BroadcastTable(tables.start_low)),
        start_high_(BroadcastTable(tables.start_high)),
        step_(BroadcastTable(tables.step)) {}

  // Returns the signed lattice integers of the 16 codes of `codes`, one code to
  // an int16 lane in its low byte (the high byte is zero): the sign is the
  // bit kWidth - 1 of the code, and the lane of the code 0 is 0.
  template <int kWidth>
  [[nodiscard]] __m256i Signed(__m256i codes) const {
    constexpr int kRangeShift = (kWidth - 2) / 2;
    const __m256i m =
        _mm256_and_si256(codes, _mm256_set1_epi16((1 << (kWidth - 1)) - 1));
    const __m256i range = _mm256_srli_epi16(m, kRangeShift);
    const __m256i position =
        _mm256_and_si256(m, _mm256_set1_epi16(kR(kWidth) - 1));
    const __m256i low = _mm256_shuffle_epi8(start_low_, range);
    const __m256i high = _mm256_shuffle_epi8(start_high_, range);
    const __m256i start =
        _mm256_or_si256(_mm256_and_si256(low, _mm256_set1_epi16(0x00FF)),
                        _mm256_slli_epi16(high, 8));
    const __m256i step = _mm256_shuffle_epi8(step_, range);
    const __m256i k =
        _mm256_add_epi16(start, _mm256_maddubs_epi16(step, position));
    return _mm256_sign_epi16(k, _mm256_slli_epi16(codes, 16 - kWidth));
  }

 private:
  __m256i start_low_;
  __m256i start_high_;
  __m256i step_;
};

}  // namespace mf::intel

#endif  // MF_KERNELS_CPU_INTEL_FORMATS_MF_HPP_
