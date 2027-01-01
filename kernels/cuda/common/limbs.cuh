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
  // Negated in place by the asm.
  // NOLINTNEXTLINE(misc-const-correctness)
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

// The scale of an output row: q |mt| (below 2^45) in two words, and the sign of
// mt. q is constant on a row of weights and mt for a launch, so the product is
// formed once per row and not once per output.
struct RowTensor {
  uint32_t lo, hi;
  bool negative;
};

// Returns q mt for the row scale q and the significand mt = (mt_negative ? -1
// : 1) mt_abs of the tensor scale.
MF_DEVICE RowTensor MakeRowTensor(uint32_t q, uint32_t mt_abs,
                                  bool mt_negative) {
  return RowTensor{q * mt_abs, __umulhi(q, mt_abs), mt_negative};
}

// Returns the product of the three words `a` and the two words (`p0`, `p1`),
// below 2^128: two rows of the schoolbook product, a p0 and a p1 one word
// higher, each a chain of mad.lo / madc.hi with the carry in the condition
// code. The words of the second row that lie above bit 127 are zero.
MF_DEVICE U128 Multiply3x2(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t p0,
                           uint32_t p1) {
  uint32_t r0, r1, r2, r3;
  asm("{\n\t.reg .u32 c1, c2, c3, d0, d1, d2;\n\t"
      "mul.lo.u32 %0, %4, %7;\n\t"
      "mul.hi.u32 c1, %4, %7;\n\t"
      "mad.lo.cc.u32 c1, %5, %7, c1;\n\t"
      "madc.hi.u32 c2, %5, %7, 0;\n\t"
      "mad.lo.cc.u32 c2, %6, %7, c2;\n\t"
      "madc.hi.u32 c3, %6, %7, 0;\n\t"
      "mul.lo.u32 d0, %4, %8;\n\t"
      "mul.hi.u32 d1, %4, %8;\n\t"
      "mad.lo.cc.u32 d1, %5, %8, d1;\n\t"
      "madc.hi.u32 d2, %5, %8, 0;\n\t"
      "mad.lo.cc.u32 d2, %6, %8, d2;\n\t"
      "add.cc.u32 %1, c1, d0;\n\t"
      "addc.cc.u32 %2, c2, d1;\n\t"
      "addc.u32 %3, c3, d2;\n\t}"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(p0), "r"(p1));
  return U128{r0, r1, r2, r3};
}

// Returns acc q mt for the scale `scale` of the row: the product of the
// magnitude of the sum with the two words of q |mt|.
MF_DEVICE SignedProduct ScaleByRowTensor(const Acc96& acc,
                                         const RowTensor& scale) {
  const SignedProduct a = AbsOf(acc);
  return SignedProduct{Multiply3x2(a.magnitude.w0, a.magnitude.w1,
                                   a.magnitude.w2, scale.lo, scale.hi),
                       a.negative != scale.negative};
}

// Returns acc q mt for the significand mt = (mt_negative ? -1 : 1) mt_abs of
// the tensor scale.
MF_DEVICE SignedProduct ScaleByRowAndTensor(const Acc96& acc, uint32_t q,
                                            uint32_t mt_abs, bool mt_negative) {
  return ScaleByRowTensor(acc, MakeRowTensor(q, mt_abs, mt_negative));
}

// Returns the two's complement value of a signed magnitude.
MF_DEVICE ExactValue ToExactValue(const SignedProduct& p) {
  // Negated in place by the asm.
  // NOLINTNEXTLINE(misc-const-correctness)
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
