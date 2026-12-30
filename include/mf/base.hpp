// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// MF | the integer types, the host-device qualifiers and the helpers that every
// part of the library shares.
#ifndef MF_BASE_HPP_
#define MF_BASE_HPP_
#include <cstddef>
#include <cstdint>
#if !defined(__SIZEOF_INT128__)
#error "MF requires a compiler with 128-bit integer support"
#endif
#ifdef __CUDACC__
#define MF_HDI __host__ __device__ __forceinline__
#else
#define MF_HDI inline
#endif
#define MF_VERSION_MAJOR 3
#define MF_VERSION_MINOR 0
#define MF_VERSION_PATCH 0
#define MF_VERSION_STRING "3.0.0"

namespace mf {
__extension__ using i128 = __int128;  // a GNU extension (GCC, Clang, nvcc): the
                                      // exact sums need 128 bits
__extension__ using u128 = unsigned __int128;
constexpr size_t Align16(size_t x) { return (x + 15) / 16 * 16; }
// The 128-bit value of two's complement halves (the shift is unsigned).
MF_HDI i128 Join128(int64_t hi, uint64_t lo) {
  return i128((u128(uint64_t(hi)) << 64) | lo);
}
MF_HDI int BitLength(u128 n) {
  const uint64_t hi = uint64_t(n >> 64), lo = uint64_t(n);
#ifdef __CUDA_ARCH__
  return hi ? 128 - __clzll(static_cast<long long>(hi))
            : (lo ? 64 - __clzll(static_cast<long long>(lo)) : 0);
#else
  return hi ? 128 - __builtin_clzll(hi) : (lo ? 64 - __builtin_clzll(lo) : 0);
#endif
}
}  // namespace mf
#endif  // MF_BASE_HPP_
