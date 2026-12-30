// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The table T of the relative block codes of a BSMF tensor, as the two
// registers of a lookup of eight codes at once.
#ifndef MF_KERNELS_CPU_INTEL_COMMON_TTAB_HPP_
#define MF_KERNELS_CPU_INTEL_COMMON_TTAB_HPP_

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

namespace mf::intel {

// The table T (16 entries). A lookup takes eight relative codes, one to an
// int32 lane, and gives the eight T in the lanes. The entries are int32, or
// for `duplicate` the int16 T in both halves of the int32 (the lane is then
// the pair of scales that multiplies a pair of int16 weights).
class TTab {
 public:
  TTab(const int32_t* t, bool duplicate)
      : low_(Entries(t, duplicate)), high_(Entries(t + 8, duplicate)) {}

  // Returns T of the codes `code` (int32 lanes, 0..15): two vpermd, which
  // read the low three bits of a lane, and the choice between them by bit 3.
  [[nodiscard]] __m256i Lookup(__m256i code) const {
    const __m256i first = _mm256_permutevar8x32_epi32(low_, code);
    const __m256i second = _mm256_permutevar8x32_epi32(high_, code);
    const __m256i second_wins = _mm256_slli_epi32(code, 28);
    return _mm256_castps_si256(_mm256_blendv_ps(
        _mm256_castsi256_ps(first), _mm256_castsi256_ps(second),
        _mm256_castsi256_ps(second_wins)));
  }

 private:
  // Returns the eight entries `t[0 .. 7]`.
  static __m256i Entries(const int32_t* t, bool duplicate) {
    int32_t words[8];
    for (int i = 0; i < 8; ++i) {
      const uint32_t value = static_cast<uint32_t>(t[i]);
      words[i] = static_cast<int32_t>(duplicate ? (value & 0xFFFFu) * 0x10001u
                                                : value);
    }
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(words));
  }

  __m256i low_;
  __m256i high_;
};

}  // namespace mf::intel

#endif  // MF_KERNELS_CPU_INTEL_COMMON_TTAB_HPP_
