// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// MF16 codes for the Intel kernels (formats/mf16.hpp of the library): a code is
// 16 bits, the sign in bit 15 and the magnitude index m in bits 0..14 (32
// ranges of 1024 positions). Profile U has the knee 17408 and the largest
// lattice integer 48126, K(m) = m + max(0, m - 17408), the value (+/-) K 2^-13.
//
// This file has two parts:
//   Elements  the weights of width 16 (formats/mfw.hpp): Elem<16, ProfileU> and
//             Elem<16, ProfileQ> of mf.hpp, two int16 planes.
//   Output    the static MF16 output of a product: the code of an exact result
//             acc q mt 2^E, one rounding, and the exact value on request
//             (Out::Put).
#ifndef MF_KERNELS_CPU_INTEL_FORMATS_MF16_HPP_
#define MF_KERNELS_CPU_INTEL_FORMATS_MF16_HPP_

#include <immintrin.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include "kernels/cpu/intel/common/intrinsics.hpp"
#include "kernels/cpu/intel/common/row.hpp"
#include "kernels/cpu/intel/common/tiling.hpp"
#include "kernels/cpu/intel/formats/mf.hpp"
#include "mf/formats/mfw.hpp"
#include "mf/out.hpp"

namespace mf::intel {

// ------------------------------------------------------------------ Elements
//
// A chunk of 32 elements is 512 bits: sixteen dword vectors, the elements 2i
// and 2i + 1 in the dword i of a row, the lower code first. The lattice integer
// is K = 256 hi + lo in two int16 planes, hi = K >> 8 (an arithmetic shift) and
// lo = K & 255, the sign in K: |hi| <= 187 and |lo| <= 255 for profile U,
// -512 <= hi <= 511 for profile Q (K <= 131071). A pair vector of a plane holds
// the words of the elements 2i and 2i + 1 of the eight rows; the two planes of
// a pair are the vectors 2i (hi) and 2i + 1 (lo) of the panel.
//
// A decoded chunk is in the order of the elements (Perm is the identity).

// The elements of a decoded chunk of MF16 weights, in order.
inline constexpr std::array<uint8_t, kChunk> kMf16Order =
    MakePerm([](size_t q) { return q; });

// Calls emit(2 i, 2 i, planes) for the sixteen dword vectors i of the chunk at
// `chunk`: `planes` are the pair vectors (hi, lo) of the elements 2i and 2i + 1
// of the eight rows. `signed_k` maps the codes of the int32 lanes (a code in
// the low 16 bits) to their signed lattice integers.
template <class Lattice, class Emit>
inline void LoadMf16(const uint8_t* chunk, const Lattice& signed_k,
                     const Emit& emit) {
  const __m256i half = _mm256_set1_epi32(0xFFFF);
  const __m256i digit = _mm256_set1_epi32(255);
#pragma GCC unroll 16
  for (int i = 0; i < 16; ++i) {
    const __m256i dwords = Load(chunk + static_cast<size_t>(i) * kDwordStride);
    const __m256i first = signed_k(_mm256_and_si256(dwords, half));
    const __m256i second = signed_k(_mm256_srli_epi32(dwords, 16));
    __m256i planes[2];
    planes[0] =
        _mm256_or_si256(_mm256_and_si256(_mm256_srai_epi32(first, 8), half),
                        _mm256_slli_epi32(_mm256_srai_epi32(second, 8), 16));
    planes[1] =
        _mm256_or_si256(_mm256_and_si256(first, digit),
                        _mm256_slli_epi32(_mm256_and_si256(second, digit), 16));
    emit(2 * i, 2 * i, planes);
  }
}

// ---------------------------------------------------------------- Profile U

// The decoder holds the knee of profile U, m0 = 17408, as a constant.
static_assert(MfwElementK(16, 17408) == 17408 &&
                  MfwElementK(16, 17409) == 17410 &&
                  MfwElementK(16, 32767) == 48126,
              "decoder constants");

// Returns the signed lattice integers of the codes in the low 16 bits of the
// int32 lanes of `codes`: K = m + max(0, m - 17408) of the magnitude
// m = code & 0x7FFF, negated where the sign bit is set (the lane of the code 0
// is 0).
inline __m256i SignedMf16U(__m256i codes) {
  const __m256i knee = _mm256_set1_epi32(17408);
  const __m256i m = _mm256_and_si256(codes, _mm256_set1_epi32(0x7FFF));
  const __m256i k =
      _mm256_add_epi32(m, _mm256_sub_epi32(_mm256_max_epi32(m, knee), knee));
  return _mm256_sign_epi32(k, _mm256_slli_epi32(codes, 16));
}

template <>
struct Elem<16, ProfileU> {
  static constexpr int kPlanes = 2;
  static constexpr int kGroup = 2;

  template <class Emit>
  static void Load(const uint8_t* chunk, const LatticeTables& /*tables*/,
                   const Emit& emit) {
    LoadMf16(chunk, [](__m256i codes) { return SignedMf16U(codes); }, emit);
  }

  static const uint8_t* Perm() { return kMf16Order.data(); }
};

// ---------------------------------------------------------------- Profile Q

// The lookups of the lattice of profile Q of MF16: the start A[G] and the step
// D[G] of the 32 ranges in registers.
//
// K = A[G] + J D[G], the range G = m >> 10 and the position J of the magnitude
// m, the steps of the header below 129 (K <= 131071 at the top of the range).
// The product J D is a vpmulld: K needs 17 bits, more than an int16 lane.
class Mf16Lattice {
 public:
  explicit Mf16Lattice(const LatticeTables& tables)
      : start_(tables.start_word), step_(tables.step_word) {}

  // Returns the signed lattice integers of the codes in the low 16 bits of the
  // int32 lanes of `codes`.
  [[nodiscard]] __m256i Signed(__m256i codes) const {
    const __m256i m = _mm256_and_si256(codes, _mm256_set1_epi32(0x7FFF));
    const __m256i range = _mm256_srli_epi32(m, 10);
    const __m256i position = _mm256_and_si256(m, _mm256_set1_epi32(1023));
    const __m256i k =
        _mm256_add_epi32(start_.Lookup(range),
                         _mm256_mullo_epi32(position, step_.Lookup(range)));
    return _mm256_sign_epi32(k, _mm256_slli_epi32(codes, 16));
  }

 private:
  WordTable32 start_;
  WordTable32 step_;
};

template <>
struct Elem<16, ProfileQ> {
  static constexpr int kPlanes = 2;
  static constexpr int kGroup = 2;

  template <class Emit>
  static void Load(const uint8_t* chunk, const LatticeTables& tables,
                   const Emit& emit) {
    const Mf16Lattice lattice(tables);
    LoadMf16(chunk, [&](__m256i codes) { return lattice.Signed(codes); }, emit);
  }

  static const uint8_t* Perm() { return kMf16Order.data(); }
};

// -------------------------------------------------------------------- Output

// Writes the outputs of a work item: the MF16 code of each sum, and the exact
// value acc q when `out` asks for it. `row_scales(row)` is the row scale q of
// a row of the weights (BSMF: the lattice Q of the row code; MFW: 1),
// `total_cols` the number of tokens of the product (the output is row-major,
// M x N).
template <class RowScales>
inline void EmitMf16(const Out& out, const RowScales& row_scales,
                     size_t total_cols, const WorkItem& item,
                     const TileSums& sums) {
  for (size_t i = 0; i < item.rows; ++i) {
    const int64_t q = static_cast<int64_t>(row_scales(item.row0 + i));
    for (size_t j = 0; j < item.cols; ++j) {
      const size_t index = (item.row0 + i) * total_cols + item.col0 + j;
      out.Put(index, sums.At(j, i), q);
    }
  }
}

}  // namespace mf::intel

#endif  // MF_KERNELS_CPU_INTEL_FORMATS_MF16_HPP_
