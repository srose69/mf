// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The accumulation of the int64 sums of a K block into the sums of a work
// item. The sums of a K block of kKBlock = 512 elements are below 2^47 16
// (MF8-A) and 2^56 16 (MF16-A): int64. The sums of the item are int64 for
// MF8-A, and 128-bit (hi, lo) for MF16-A, where the int64 sums of the blocks
// are added with a carry, so the sums of rows up to 2^20 elements are exact
// for both formats.
#ifndef MF_KERNELS_CPU_INTEL_MATH_SUMS_HPP_
#define MF_KERNELS_CPU_INTEL_MATH_SUMS_HPP_

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

#include "kernels/cpu/intel/common/intrinsics.hpp"
#include "kernels/cpu/intel/common/tiling.hpp"

namespace mf::intel {

// Adds the eight int64 sums `s` to the int64 sums `lo`.
inline void Add64(int64_t* lo, const int64_t* s) {
  for (size_t k = 0; k < kVectorRows; k += 4) {
    Store(lo + k, _mm256_add_epi64(Load(lo + k), Load(s + k)));
  }
}

// Adds the eight int64 sums `s` to the eight 128-bit sums (hi, lo): the low
// words are added, a carry (the low sum wrapped, r < a unsigned) is
// subtracted from the high words, and the sign extension of `s` (all ones
// when s < 0) is added to them.
inline void Add128(int64_t* lo, int64_t* hi, const int64_t* s) {
  const __m256i bias = _mm256_set1_epi64x(INT64_MIN);
  for (size_t k = 0; k < kVectorRows; k += 4) {
    const __m256i a = Load(lo + k);
    const __m256i v = Load(s + k);
    const __m256i r = _mm256_add_epi64(a, v);
    const __m256i carry = _mm256_cmpgt_epi64(_mm256_xor_si256(a, bias),
                                             _mm256_xor_si256(r, bias));
    const __m256i negative = _mm256_cmpgt_epi64(_mm256_setzero_si256(), v);
    Store(lo + k, r);
    Store(hi + k,
          _mm256_sub_epi64(_mm256_add_epi64(Load(hi + k), negative), carry));
  }
}

}  // namespace mf::intel

#endif  // MF_KERNELS_CPU_INTEL_MATH_SUMS_HPP_
