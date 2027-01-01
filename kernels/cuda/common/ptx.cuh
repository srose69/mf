// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// PTX instructions in a form the CUDA intrinsics do not give.
#ifndef MF_KERNELS_CUDA_COMMON_PTX_CUH_
#define MF_KERNELS_CUDA_COMMON_PTX_CUH_

#include <cstdint>

#include "kernels/cuda/common/portability.cuh"

namespace mf::cuda::kernels {

// Returns c + a . b over four signed int8 lanes of `a` and `b` (dp4a).
MF_DEVICE int Dp4a(uint32_t a, uint32_t b, int c) {
  int r;
  asm volatile("dp4a.s32.s32 %0, %1, %2, %3;"
               : "=r"(r)
               : "r"(a), "r"(b), "r"(c));
  return r;
}

// Two signed int16 lanes times the low/high pair of signed int8 lanes.
template <bool kHigh>
MF_DEVICE int Dp2a(uint32_t a, uint32_t b, int c) {
  int r;
  if constexpr (kHigh) {
    asm("dp2a.hi.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  } else {
    asm("dp2a.lo.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  }
  return r;
}

// Returns a b for a and b below 2^16: one 16-bit multiply, where the 32-bit
// product takes three.
MF_DEVICE uint32_t Mul16(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("{\n\t.reg .u16 x, y;\n\t"
      "cvt.u16.u32 x, %1;\n\tcvt.u16.u32 y, %2;\n\t"
      "mul.wide.u16 %0, x, y;\n\t}"
      : "=r"(r)
      : "r"(a), "r"(b));
  return r;
}

// Returns c + a b for a signed `a` and a signed `b`, both in the range of an
// int16.
MF_DEVICE int MulAdd16(int a, int b, int c) {
  int r;
  asm("{\n\t.reg .s16 x, y;\n\t"
      "cvt.s16.s32 x, %1;\n\tcvt.s16.s32 y, %2;\n\t"
      "mad.wide.s16 %0, x, y, %3;\n\t}"
      : "=r"(r)
      : "r"(a), "r"(b), "r"(c));
  return r;
}

// Returns the bits of `b` where `mask` is set and of `a` elsewhere (one lop3).
MF_DEVICE uint32_t BitSelect(uint32_t a, uint32_t b, uint32_t mask) {
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0xCA;" : "=r"(r) : "r"(mask), "r"(b), "r"(a));
  return r;
}

// Permutes the bytes of the pair (`a`, `b`) by the nibbles of `selector`, in
// the native form of prmt: a nibble with the top bit set replicates the sign
// bit of the selected byte (the intrinsic masks that bit off).
MF_DEVICE uint32_t Permute(uint32_t a, uint32_t b, uint32_t selector) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(selector));
  return r;
}

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_COMMON_PTX_CUH_
