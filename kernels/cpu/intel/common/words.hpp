// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The 32-bit word arithmetic of the chains of kernels/reference (functions.hpp)
// on eight lanes: the 32 x 32 -> 64 bit products of unsigned and signed words
// (vpmuludq and vpmuldq of the even lanes and, after a shift, of the odd
// lanes), their high and low words, the product of two offsets from 1, the
// number of bits of a word, and the comparisons of unsigned words that AVX2
// lacks.
#ifndef MF_KERNELS_CPU_INTEL_COMMON_WORDS_HPP_
#define MF_KERNELS_CPU_INTEL_COMMON_WORDS_HPP_

#include <immintrin.h>

#include <cstdint>

namespace mf::intel {

// The eight 64-bit products of two vectors of eight words: the products of the
// even lanes, and those of the odd lanes (each in the 64-bit lane of its
// pair).
struct Products {
  __m256i even;
  __m256i odd;
};

// Returns the products of the unsigned words `a` and `b`.
inline Products MulUnsigned(__m256i a, __m256i b) {
  return {_mm256_mul_epu32(a, b),
          _mm256_mul_epu32(_mm256_srli_epi64(a, 32), _mm256_srli_epi64(b, 32))};
}

// Returns the products of the signed words `a` and `b`.
inline Products MulSigned(__m256i a, __m256i b) {
  return {_mm256_mul_epi32(a, b),
          _mm256_mul_epi32(_mm256_srli_epi64(a, 32), _mm256_srli_epi64(b, 32))};
}

// Returns the high words of the products.
inline __m256i HighWords(const Products& p) {
  return _mm256_blend_epi32(_mm256_srli_epi64(p.even, 32), p.odd, 0xAA);
}

// Returns the low words of the products.
inline __m256i LowWords(const Products& p) {
  return _mm256_blend_epi32(p.even, _mm256_slli_epi64(p.odd, 32), 0xAA);
}

// Returns the high words of the products of the unsigned words `a` and `b`.
inline __m256i MulHi(__m256i a, __m256i b) {
  return HighWords(MulUnsigned(a, b));
}

// Returns the high words of the products of the signed words `a` and `b`.
inline __m256i MulHiSigned(__m256i a, __m256i b) {
  return HighWords(MulSigned(a, b));
}

// Returns (1 + u) (1 + e) - 1 for the offsets u and e from 1 with 32
// fractional bits (signed), rounded to the nearest, saturating at -1/2 (the
// word's end), as Compounded of reference/functions.hpp. The sum is taken
// modulo 2^32; the only result outside the range is one that rounds a few
// steps below -1/2, which shows as a large positive word (the legitimate
// positive offsets stay below 2^21).
inline __m256i Compounded(__m256i u, __m256i e) {
  const Products p = MulSigned(u, e);
  const __m256i half = _mm256_set1_epi64x(int64_t{1} << 31);
  const __m256i high =
      _mm256_blend_epi32(_mm256_srli_epi64(_mm256_add_epi64(p.even, half), 32),
                         _mm256_add_epi64(p.odd, half), 0xAA);
  const __m256i sum = _mm256_add_epi32(_mm256_add_epi32(u, e), high);
  const __m256i wrapped =
      _mm256_cmpgt_epi32(sum, _mm256_set1_epi32(0x40000000));
  return _mm256_blendv_epi8(sum, _mm256_set1_epi32(INT32_MIN), wrapped);
}

// Returns the sum of the unsigned words `a` and `b`, saturating at 2^32 - 1:
// the smaller of `a` and the room left by `b` is what fits.
inline __m256i SaturatedAdd(__m256i a, __m256i b) {
  return _mm256_add_epi32(
      _mm256_min_epu32(a, _mm256_xor_si256(b, _mm256_set1_epi32(-1))), b);
}

// Returns all ones in the lanes where the unsigned word `a` is below `b`.
inline __m256i LessUnsigned(__m256i a, __m256i b) {
  const __m256i bias = _mm256_set1_epi32(INT32_MIN);
  return _mm256_cmpgt_epi32(_mm256_xor_si256(b, bias),
                            _mm256_xor_si256(a, bias));
}

// Returns the number of bits of every word of `v` (0 for 0), for words below
// 2^24: the biased exponent of the word as a float, which is exact there (a
// word of 2^(b-1) up to 2^b - 1 has the exponent field 126 + b).
inline __m256i BitWidth(__m256i v) {
  const __m256i exponent =
      _mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(v)), 23);
  return _mm256_max_epi32(_mm256_sub_epi32(exponent, _mm256_set1_epi32(126)),
                          _mm256_setzero_si256());
}

// Returns the largest signed word of the eight lanes.
inline int32_t MaxLane(__m256i v) {
  __m128i m =
      _mm_max_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
  m = _mm_max_epi32(m, _mm_shuffle_epi32(m, 0x4E));
  m = _mm_max_epi32(m, _mm_shuffle_epi32(m, 0xB1));
  return _mm_cvtsi128_si32(m);
}

// Returns the largest unsigned word of the eight lanes.
inline uint32_t MaxLaneUnsigned(__m256i v) {
  __m128i m =
      _mm_max_epu32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
  m = _mm_max_epu32(m, _mm_shuffle_epi32(m, 0x4E));
  m = _mm_max_epu32(m, _mm_shuffle_epi32(m, 0xB1));
  return static_cast<uint32_t>(_mm_cvtsi128_si32(m));
}

}  // namespace mf::intel

#endif  // MF_KERNELS_CPU_INTEL_COMMON_WORDS_HPP_
