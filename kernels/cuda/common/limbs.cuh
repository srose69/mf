// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// Unsigned 128-bit arithmetic on four 32-bit words (limbs), with no 64-bit or
// 128-bit type: shifts, the product with a 32-bit factor, and the product of
// an exact sum with the row scale Q and the tensor significand |mt|.
// Sizes: an exact sum |acc| < 2^71 (3 words), Q < 2^21 and |mt| < 2^24, so
// |acc| Q |mt| < 2^116.
#ifndef MF_KERNELS_CUDA_COMMON_LIMBS_CUH_
#define MF_KERNELS_CUDA_COMMON_LIMBS_CUH_

#include <cstdint>

#include "kernels/cuda/common/portability.cuh"
#include "kernels/cuda/common/wide.cuh"

namespace mf::cuda::kernels {

// An unsigned 128-bit integer, `w0` the least significant word.
struct U128 {
  uint32_t w0, w1, w2, w3;
};

// A signed value as its magnitude and sign.
struct SignedProduct {
  U128 magnitude;
  bool negative;
};

// The exact two's complement value of a signed 128-bit result.
struct ExactValue {
  int64_t hi;
  uint64_t lo;
};

// Returns the sum sign-extended to 96 bits.
MF_DEVICE Acc96 ToAcc96(const Acc96& a) { return a; }

MF_DEVICE Acc96 ToAcc96(const Acc64& a) {
  return Acc96{a.lo, a.hi,
               static_cast<uint32_t>(static_cast<int32_t>(a.hi) >> 31)};
}

MF_DEVICE bool IsZero(const U128& a) {
  return (a.w0 | a.w1 | a.w2 | a.w3) == 0;
}

MF_DEVICE bool IsEqual(const U128& a, const U128& b) {
  return ((a.w0 ^ b.w0) | (a.w1 ^ b.w1) | (a.w2 ^ b.w2) | (a.w3 ^ b.w3)) == 0;
}

MF_DEVICE bool IsGreater(const U128& a, const U128& b) {
  if (a.w3 != b.w3) return a.w3 > b.w3;
  if (a.w2 != b.w2) return a.w2 > b.w2;
  if (a.w1 != b.w1) return a.w1 > b.w1;
  return a.w0 > b.w0;
}

// Returns the number of bits of the value, 0 for zero.
MF_DEVICE int BitLength(const U128& a) {
  if (a.w3 != 0) return 128 - __clz(static_cast<int>(a.w3));
  if (a.w2 != 0) return 96 - __clz(static_cast<int>(a.w2));
  if (a.w1 != 0) return 64 - __clz(static_cast<int>(a.w1));
  if (a.w0 != 0) return 32 - __clz(static_cast<int>(a.w0));
  return 0;
}

// Returns a >> s for s >= 0 (0 for s >= 128): the words move by 64 and by 32
// (selects), then by s mod 32 (funnel shifts).
MF_DEVICE U128 ShiftRight(U128 a, int s) {
  if (s >= 128) return U128{0, 0, 0, 0};
  if ((s & 64) != 0) a = U128{a.w2, a.w3, 0, 0};
  if ((s & 32) != 0) a = U128{a.w1, a.w2, a.w3, 0};
  const uint32_t b = static_cast<uint32_t>(s & 31);
  return U128{__funnelshift_r(a.w0, a.w1, b), __funnelshift_r(a.w1, a.w2, b),
              __funnelshift_r(a.w2, a.w3, b), a.w3 >> b};
}

// Returns a << s for s >= 0 (0 for s >= 128), by the same steps.
MF_DEVICE U128 ShiftLeft(U128 a, int s) {
  if (s >= 128) return U128{0, 0, 0, 0};
  if ((s & 64) != 0) a = U128{0, 0, a.w0, a.w1};
  if ((s & 32) != 0) a = U128{0, a.w0, a.w1, a.w2};
  const uint32_t b = static_cast<uint32_t>(s & 31);
  return U128{a.w0 << b, __funnelshift_l(a.w0, a.w1, b),
              __funnelshift_l(a.w1, a.w2, b), __funnelshift_l(a.w2, a.w3, b)};
}

// Returns whether `a` has a set bit below position s >= 0.
MF_DEVICE bool HasBitsBelow(const U128& a, int s) {
  return !IsEqual(ShiftLeft(ShiftRight(a, s), s), a);
}

// Returns a m for a 32-bit `m` (the product fits 128 bits): the schoolbook
// chain of mad.lo and mad.hi with the carries in the condition code.
MF_DEVICE U128 Multiply32(const U128& a, uint32_t m) {
  uint32_t r0, r1, r2, r3;
  // The results are written after the last read of the operands.
  asm("{\n\t.reg .u32 t0, t1, t2, t3;\n\t"
      "mul.lo.u32 t0, %4, %8;\n\t"
      "mul.hi.u32 t1, %4, %8;\n\t"
      "mad.lo.cc.u32 t1, %5, %8, t1;\n\t"
      "madc.hi.u32 t2, %5, %8, 0;\n\t"
      "mad.lo.cc.u32 t2, %6, %8, t2;\n\t"
      "madc.hi.u32 t3, %6, %8, 0;\n\t"
      "mad.lo.u32 t3, %7, %8, t3;\n\t"
      "mov.u32 %0, t0; mov.u32 %1, t1; mov.u32 %2, t2; mov.u32 %3, t3;\n\t}"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(a.w0), "r"(a.w1), "r"(a.w2), "r"(a.w3), "r"(m));
  return U128{r0, r1, r2, r3};
}

// Returns the magnitude and the sign of a signed sum (|acc| < 2^95).
MF_DEVICE SignedProduct AbsOf(const Acc96& acc) {
  const bool negative = static_cast<int32_t>(acc.w2) < 0;
  uint32_t r0 = acc.w0, r1 = acc.w1, r2 = acc.w2;
  if (negative) {
    asm("sub.cc.u32 %0, 0, %0; subc.cc.u32 %1, 0, %1; subc.u32 %2, 0, %2;"
        : "+r"(r0), "+r"(r1), "+r"(r2));
  }
  return SignedProduct{U128{r0, r1, r2, 0}, negative};
}

// Returns acc q for the row scale q >= 0 (the lattice of the row scales).
MF_DEVICE SignedProduct ScaleByRow(const Acc96& acc, uint32_t q) {
  SignedProduct p = AbsOf(acc);
  p.magnitude = Multiply32(p.magnitude, q);
  return p;
}

// Returns acc q mt for the significand mt = (mt_negative ? -1 : 1) mt_abs of
// the tensor scale.
MF_DEVICE SignedProduct ScaleByRowAndTensor(const Acc96& acc, uint32_t q,
                                            uint32_t mt_abs, bool mt_negative) {
  SignedProduct p = ScaleByRow(acc, q);
  p.magnitude = Multiply32(p.magnitude, mt_abs);
  p.negative = p.negative != mt_negative;
  return p;
}

// Returns the two's complement value of a signed magnitude.
MF_DEVICE ExactValue ToExactValue(const SignedProduct& p) {
  uint32_t r0 = p.magnitude.w0, r1 = p.magnitude.w1, r2 = p.magnitude.w2,
           r3 = p.magnitude.w3;
  if (p.negative) {
    asm("sub.cc.u32 %0, 0, %0; subc.cc.u32 %1, 0, %1; "
        "subc.cc.u32 %2, 0, %2; subc.u32 %3, 0, %3;"
        : "+r"(r0), "+r"(r1), "+r"(r2), "+r"(r3));
  }
  return ExactValue{
      static_cast<int64_t>((static_cast<uint64_t>(r3) << 32) | r2),
      (static_cast<uint64_t>(r1) << 32) | r0};
}

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_COMMON_LIMBS_CUH_
