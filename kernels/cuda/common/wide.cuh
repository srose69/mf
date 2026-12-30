// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// Exact sums on 32-bit words. An accumulator is the words the registers hold
// (two or three, two's complement), added with the carry in the condition
// code. No 64-bit or 128-bit type is on the way, also between lanes: every
// word travels by its own shuffle.
#ifndef MF_KERNELS_CUDA_COMMON_WIDE_CUH_
#define MF_KERNELS_CUDA_COMMON_WIDE_CUH_

#include <cstdint>

#include "kernels/cuda/common/portability.cuh"

namespace mf::cuda::kernels {

struct Acc64 {
  uint32_t lo, hi;
};

struct Acc96 {
  uint32_t w0, w1, w2;
};

// Adds t 2^x to `a` for a signed 32-bit `t` and x < 32. Acc64 needs
// |t 2^x| < 2^63, Acc96 needs x <= 29 (the third word takes the sign).
MF_DEVICE void AddShifted(Acc64& a, int t, uint32_t x) {
  const uint32_t t_bits = static_cast<uint32_t>(t);
  const uint32_t sign = static_cast<uint32_t>(t >> 31);
  const uint32_t low = t_bits << x;
  const uint32_t high = __funnelshift_l(t_bits, sign, x);
  asm("add.cc.u32 %0, %0, %2; addc.u32 %1, %1, %3;"
      : "+r"(a.lo), "+r"(a.hi)
      : "r"(low), "r"(high));
}

MF_DEVICE void AddShifted(Acc96& a, int t, uint32_t x) {
  const uint32_t t_bits = static_cast<uint32_t>(t);
  const uint32_t sign = static_cast<uint32_t>(t >> 31);
  const uint32_t low = t_bits << x;
  const uint32_t high = __funnelshift_l(t_bits, sign, x);
  asm("add.cc.u32 %0, %0, %3; addc.cc.u32 %1, %1, %4; addc.u32 %2, %2, %5;"
      : "+r"(a.w0), "+r"(a.w1), "+r"(a.w2)
      : "r"(low), "r"(high), "r"(sign));
}

// Adds s m 2^x for signed 32-bit `s` and `m`, the product formed as its two
// words (mul.lo, mul.hi). Acc64 needs |s m 2^x| < 2^63; Acc96 takes the whole
// shifted product, x <= 31 and |s m| < 2^63.
MF_DEVICE void AddProductShifted(Acc64& a, int s, int m, uint32_t x) {
  const uint32_t product_low = static_cast<uint32_t>(s * m);
  const uint32_t product_high = static_cast<uint32_t>(__mulhi(s, m));
  const uint32_t low = product_low << x;
  const uint32_t high = __funnelshift_l(product_low, product_high, x);
  asm("add.cc.u32 %0, %0, %2; addc.u32 %1, %1, %3;"
      : "+r"(a.lo), "+r"(a.hi)
      : "r"(low), "r"(high));
}

MF_DEVICE void AddProductShifted(Acc96& a, int s, int m, uint32_t x) {
  const uint32_t product_low = static_cast<uint32_t>(s * m);
  const uint32_t product_high = static_cast<uint32_t>(__mulhi(s, m));
  const uint32_t sign = (product_high >> 31) != 0 ? 0xFFFFFFFFu : 0u;
  const uint32_t low = product_low << x;
  const uint32_t high = __funnelshift_l(product_low, product_high, x);
  const uint32_t top = __funnelshift_l(product_high, sign, x);
  asm("add.cc.u32 %0, %0, %3; addc.cc.u32 %1, %1, %4; addc.u32 %2, %2, %5;"
      : "+r"(a.w0), "+r"(a.w1), "+r"(a.w2)
      : "r"(low), "r"(high), "r"(top));
}

// Returns a + b.
MF_DEVICE Acc64 Add(Acc64 a, const Acc64& b) {
  asm("add.cc.u32 %0, %0, %2; addc.u32 %1, %1, %3;"
      : "+r"(a.lo), "+r"(a.hi)
      : "r"(b.lo), "r"(b.hi));
  return a;
}

MF_DEVICE Acc96 Add(Acc96 a, const Acc96& b) {
  asm("add.cc.u32 %0, %0, %3; addc.cc.u32 %1, %1, %4; addc.u32 %2, %2, %5;"
      : "+r"(a.w0), "+r"(a.w1), "+r"(a.w2)
      : "r"(b.w0), "r"(b.w1), "r"(b.w2));
  return a;
}

// Returns the value of the lane xor `mask` (a shuffle of every word).
MF_DEVICE Acc64 ShuffleXor(const Acc64& v, int mask) {
  return Acc64{__shfl_xor_sync(0xFFFFFFFFu, v.lo, mask),
               __shfl_xor_sync(0xFFFFFFFFu, v.hi, mask)};
}

MF_DEVICE Acc96 ShuffleXor(const Acc96& v, int mask) {
  return Acc96{__shfl_xor_sync(0xFFFFFFFFu, v.w0, mask),
               __shfl_xor_sync(0xFFFFFFFFu, v.w1, mask),
               __shfl_xor_sync(0xFFFFFFFFu, v.w2, mask)};
}

// Returns `a` if `condition` holds and `b` otherwise (selects, no branch).
MF_DEVICE Acc64 Select(bool condition, const Acc64& a, const Acc64& b) {
  return Acc64{condition ? a.lo : b.lo, condition ? a.hi : b.hi};
}

MF_DEVICE Acc96 Select(bool condition, const Acc96& a, const Acc96& b) {
  return Acc96{condition ? a.w0 : b.w0, condition ? a.w1 : b.w1,
               condition ? a.w2 : b.w2};
}

// Returns the least significant word.
MF_DEVICE uint32_t LowWord(const Acc64& a) { return a.lo; }

MF_DEVICE uint32_t LowWord(const Acc96& a) { return a.w0; }

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_COMMON_WIDE_CUH_
