// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The vector kernels of the BSMF search (kernels/reference/bsmf_search.hpp) on
// AVX2 and FMA: eight elements of a block at a time, the operations and their
// order those of the scalar kernels, so that the results are the same bits. The
// nearest node is found without a search: the run of the lattice that holds
// y = a / s is picked by a compare and a blend per run (two for profile U),
// then one rounding, one fused multiply-add and the clip to the top node give
// the node, and the same for the index.
#ifndef MF_KERNELS_CPU_INTEL_ENCODE_BSMF_HPP_
#define MF_KERNELS_CPU_INTEL_ENCODE_BSMF_HPP_

#include <immintrin.h>

#include <cstdint>

#include "kernels/reference/bsmf_search.hpp"

namespace mf::intel {

struct SearchKernels {
  // The lattice with every constant broadcast to a vector.
  struct Prepared {
    int segments;
    __m256 start[reference::kSearchMaxSegments];
    __m256 step[reference::kSearchMaxSegments];
    __m256 inverse_step[reference::kSearchMaxSegments];
    __m256 first_index[reference::kSearchMaxSegments];
    __m256 top, last_index;
  };

  static Prepared Prepare(const reference::SearchLattice& l) {
    Prepared p = {};
    p.segments = l.segments;
    for (int g = 0; g < l.segments; ++g) {
      p.start[g] = _mm256_set1_ps(l.start[g]);
      p.step[g] = _mm256_set1_ps(l.step[g]);
      p.inverse_step[g] = _mm256_set1_ps(l.inverse_step[g]);
      p.first_index[g] = _mm256_set1_ps(l.first_index[g]);
    }
    p.top = _mm256_set1_ps(l.top);
    p.last_index = _mm256_set1_ps(l.last_index);
    return p;
  }

  // The nearest node of every lane of y >= 0; the index of the node in *index
  // when it is not null.
  static __m256 Nearest(__m256 y, const Prepared& p, __m256* index) {
    __m256 start = p.start[0], step = p.step[0], inverse = p.inverse_step[0],
           first = p.first_index[0];
    for (int g = 1; g < p.segments; ++g) {
      const __m256 inside = _mm256_cmp_ps(y, p.start[g], _CMP_GE_OQ);
      start = _mm256_blendv_ps(start, p.start[g], inside);
      step = _mm256_blendv_ps(step, p.step[g], inside);
      inverse = _mm256_blendv_ps(inverse, p.inverse_step[g], inside);
      first = _mm256_blendv_ps(first, p.first_index[g], inside);
    }
    const __m256 t = _mm256_mul_ps(_mm256_sub_ps(y, start), inverse);
    const __m256 j = _mm256_ceil_ps(_mm256_sub_ps(t, _mm256_set1_ps(0.5f)));
    const __m256 node = _mm256_fmadd_ps(j, step, start);
    if (index != nullptr) {
      *index = _mm256_min_ps(_mm256_add_ps(first, j), p.last_index);
    }
    return _mm256_min_ps(node, p.top);
  }

  // The sum of the eight lanes, ((0 + 4) + (2 + 6)) + ((1 + 5) + (3 + 7)).
  static float Sum(__m256 lane) {
    const __m128 four = _mm_add_ps(_mm256_castps256_ps128(lane),
                                   _mm256_extractf128_ps(lane, 1));
    const __m128 two = _mm_add_ps(four, _mm_movehl_ps(four, four));
    return _mm_cvtss_f32(_mm_add_ss(two, _mm_shuffle_ps(two, two, 1)));
  }

  static float BlockError(const float* a, int b, float s, float inverse_s,
                          const Prepared& p) {
    const __m256 vs = _mm256_set1_ps(s), vinverse = _mm256_set1_ps(inverse_s);
    __m256 lane = _mm256_setzero_ps();
    for (int i = 0; i < b; i += 8) {
      const __m256 v = _mm256_loadu_ps(a + i);
      const __m256 node = Nearest(_mm256_mul_ps(v, vinverse), p, nullptr);
      const __m256 d = _mm256_fnmadd_ps(node, vs, v);
      lane = _mm256_fmadd_ps(d, d, lane);
    }
    return Sum(lane);
  }

  static float CollapsedSum(const float* a, int b, float limit) {
    const __m256 vlimit = _mm256_set1_ps(limit);
    __m256 lane = _mm256_setzero_ps();
    for (int i = 0; i < b; i += 8) {
      const __m256 v = _mm256_loadu_ps(a + i);
      const __m256 kept =
          _mm256_and_ps(v, _mm256_cmp_ps(v, vlimit, _CMP_LE_OQ));
      lane = _mm256_fmadd_ps(kept, kept, lane);
    }
    return Sum(lane);
  }

  // The dwords of the stream of a chunk of 32 codes of `width` bits
  // (ScalarKernels::PackChunk). Eight bits are the codes themselves; four bits
  // are two codes per byte (multiply-add with 1 and 16), six bits are four
  // codes in 24 bits (multiply-add with 1 and 64, then with 1 and 4096) and
  // the six dwords are cut from eight such groups.
  static void PackChunk(const uint8_t* codes, int width, uint32_t* dwords) {
    const __m256i v =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes));
    if (width == 8) {
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dwords), v);
    } else if (width == 4) {
      const __m256i pairs = _mm256_maddubs_epi16(v, _mm256_set1_epi16(0x1001));
      const __m256i bytes =
          _mm256_permute4x64_epi64(_mm256_packus_epi16(pairs, pairs), 0x08);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(dwords),
                       _mm256_castsi256_si128(bytes));
    } else {
      const __m256i pairs = _mm256_maddubs_epi16(v, _mm256_set1_epi16(0x4001));
      const __m256i quads =
          _mm256_madd_epi16(pairs, _mm256_set1_epi32(0x10000001));
      alignas(32) uint32_t g[8];
      _mm256_store_si256(reinterpret_cast<__m256i*>(g), quads);
      for (size_t h = 0; h < 2; ++h) {
        const uint32_t* q = g + 4 * h;
        uint32_t* out = dwords + 3 * h;
        out[0] = q[0] | (q[1] << 24);
        out[1] = (q[1] >> 8) | (q[2] << 16);
        out[2] = (q[2] >> 16) | (q[3] << 8);
      }
    }
  }

  static void BlockIndex(const float* a, int b, float inverse_s,
                         const Prepared& p, int32_t* index) {
    const __m256 vinverse = _mm256_set1_ps(inverse_s);
    for (int i = 0; i < b; i += 8) {
      __m256 idx;
      Nearest(_mm256_mul_ps(_mm256_loadu_ps(a + i), vinverse), p, &idx);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(index + i),
                          _mm256_cvttps_epi32(idx));
    }
  }
};

}  // namespace mf::intel

#endif  // MF_KERNELS_CPU_INTEL_ENCODE_BSMF_HPP_
