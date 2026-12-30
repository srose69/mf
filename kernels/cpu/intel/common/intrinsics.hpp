// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The primitives of the Intel kernels (AVX2, and AVX-VNNI when the build has
// it): loads, stores, the int16 pair product, the 32 x 32 -> 64 bit product
// and the software prefetch. This is the only file of the kernels with inline
// assembly and compiler builtins; the other files call these wrappers.
#ifndef MF_KERNELS_CPU_INTEL_COMMON_INTRINSICS_HPP_
#define MF_KERNELS_CPU_INTEL_COMMON_INTRINSICS_HPP_

#if !defined(__AVX2__)
#error "the Intel kernels need AVX2 (-march=native, or -mavx2 -mfma)"
#endif

#include <immintrin.h>

namespace mf::intel {

// Returns the 256 bits at `p` (unaligned address).
inline __m256i Load(const void* p) {
  return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
}

// Returns the 128 bits at `p` (unaligned address).
inline __m128i Load128(const void* p) {
  return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
}

// Returns the 64 bits at `p` in the low half (unaligned address).
inline __m128i Load64(const void* p) {
  return _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
}

// Returns the 128 bits at `p`, a 16-byte aligned address.
inline __m128i LoadAligned128(const void* p) {
  return _mm_load_si128(reinterpret_cast<const __m128i*>(p));
}

// Stores the 256 bits of `v` at `p` (unaligned address).
inline void Store(void* p, __m256i v) {
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v);
}

// Stores the 256 bits of `v` at `p`, a 32-byte aligned address.
inline void StoreAligned(void* p, __m256i v) {
  _mm256_store_si256(reinterpret_cast<__m256i*>(p), v);
}

// Returns `acc` plus the products of the int16 pairs of `a` and `b`: lane i
// of the result is acc[i] + a[2i] b[2i] + a[2i+1] b[2i+1]. This function is
// vpdpwssd with AVX-VNNI, else vpmaddwd and vpaddd; both are exact while the
// int32 lane stays below 2^31 (the bounds are in formats/bsmf.hpp).
inline __m256i DotPairs(__m256i acc, __m256i a, __m256i b) {
#if defined(__AVXVNNI__)
  return _mm256_dpwssd_avx_epi32(acc, a, b);
#else
  return _mm256_add_epi32(acc, _mm256_madd_epi16(a, b));
#endif
}

// Returns the signed 64-bit products of the even 32-bit lanes of `a` and `b`
// (vpmuldq). The instruction is written out because Clang (icpx) rewrites the
// intrinsic _mm256_mul_epi32, next to the product of the odd lanes and the
// 64-bit sum, into three vpmuludq with corrections of the sign.
inline __m256i MulEven(__m256i a, __m256i b) {
  __m256i product;
  asm("vpmuldq %2, %1, %0" : "=x"(product) : "x"(a), "x"(b));
  return product;
}

// Returns the signed 64-bit products of the odd 32-bit lanes of `a` and the
// even lanes of `b`: the odd lanes of `a` are moved down, then MulEven.
inline __m256i MulOdd(__m256i a, __m256i b) {
  return MulEven(_mm256_shuffle_epi32(a, 0xF5), b);
}

// Prefetches the cache line at `p` for reading. `kLocality` is that of
// __builtin_prefetch (3: all cache levels, prefetcht0; 2: from L2 on,
// prefetcht1); the instruction takes it as an immediate.
template <int kLocality>
inline void PrefetchRead(const void* p) {
  __builtin_prefetch(p, 0, kLocality);
}

}  // namespace mf::intel

#endif  // MF_KERNELS_CPU_INTEL_COMMON_INTRINSICS_HPP_
