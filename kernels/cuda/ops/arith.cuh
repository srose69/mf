// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The arithmetic on MF-A tensors on the device: the sum and the product of two
// tensors of the same shape (MF8-A or MF16-A, any pair), exact on the integers
// of the elements and rounded once into MF16-A by the rule of the output of a
// product. The results are those of kernels/reference/ops.hpp, bit for bit.
//
// An element is (+/-) V 2^e with V = K mu and e = x + kx - h (h = 5 for MF8-A,
// 16 for MF16-A; ops.hpp). A warp takes a block of 32 elements of the result (a
// lane an element): the exact values are integers of 106 bits at the exponent
// `base` of the operation, as U128, the scale byte of the block is the maximum
// of the bytes they need (a shuffle), the codes the nearest nodes
// (formats/mf16a.cuh).
#ifndef MF_KERNELS_CUDA_OPS_ARITH_CUH_
#define MF_KERNELS_CUDA_OPS_ARITH_CUH_

#include <cstddef>
#include <cstdint>

#include "kernels/cuda/codec/acts.cuh"
#include "kernels/cuda/codec/convert.cuh"
#include "kernels/cuda/common/limbs.cuh"
#include "kernels/cuda/common/portability.cuh"
#include "kernels/cuda/formats/mf16a.cuh"

namespace mf::cuda::kernels {

// Returns a + b (the sum fits 128 bits).
MF_DEVICE U128 AddMagnitudes(const U128& a, const U128& b) {
  uint32_t r0, r1, r2, r3;
  asm("add.cc.u32 %0, %4, %8; addc.cc.u32 %1, %5, %9; "
      "addc.cc.u32 %2, %6, %10; addc.u32 %3, %7, %11;"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(a.w0), "r"(a.w1), "r"(a.w2), "r"(a.w3), "r"(b.w0), "r"(b.w1),
        "r"(b.w2), "r"(b.w3));
  return U128{r0, r1, r2, r3};
}

// Returns a - b for a >= b.
MF_DEVICE U128 SubtractMagnitudes(const U128& a, const U128& b) {
  uint32_t r0, r1, r2, r3;
  asm("sub.cc.u32 %0, %4, %8; subc.cc.u32 %1, %5, %9; "
      "subc.cc.u32 %2, %6, %10; subc.u32 %3, %7, %11;"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(a.w0), "r"(a.w1), "r"(a.w2), "r"(a.w3), "r"(b.w0), "r"(b.w1),
        "r"(b.w2), "r"(b.w3));
  return U128{r0, r1, r2, r3};
}

// An element as its magnitude V, its sign and the exponent x of its block.
struct ElementTerm {
  unsigned long long magnitude;
  bool negative;
  int x;
};

// Returns element `col` of row `row` of a tensor of `kBits`-bit codes.
template <int kBits>
MF_DEVICE ElementTerm TermOf(const uint8_t* codes, const uint8_t* scales,
                             ActStrides strides, size_t row, size_t col) {
  const int k = SignedLattice<kBits>(codes + row * strides.code_bytes, col);
  const uint32_t byte = scales[row * strides.scale_bytes + col / 32];
  const unsigned long long magnitude =
      static_cast<unsigned long long>(k < 0 ? -k : k) * (8 + (byte & 7));
  return ElementTerm{magnitude, k < 0, static_cast<int>((byte >> 3) & 15)};
}

// Returns the magnitude `a` 2^shift as U128 (shift < 128, the result below
// 2^128).
MF_DEVICE U128 Shifted(unsigned long long a, int shift) {
  return ShiftLeft(
      U128{static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32), 0, 0},
      shift);
}

// The two operands of a binary operation: their codes, scale bytes, strides and
// the exponent kx - h of their values.
struct Operand {
  const uint8_t* codes;
  const uint8_t* scales;
  ActStrides strides;
  int exponent;
};

enum class Operation : uint8_t { kAdd = 0, kMultiply = 1 };

// Returns the exact result of the operation on the elements as a signed
// integer at the exponent `base`.
template <int kBitsA, int kBitsB, Operation kOperation>
MF_DEVICE SignedProduct ExactResult(const Operand& a, const Operand& b,
                                    size_t row, size_t col, int base) {
  const ElementTerm x = TermOf<kBitsA>(a.codes, a.scales, a.strides, row, col);
  const ElementTerm y = TermOf<kBitsB>(b.codes, b.scales, b.strides, row, col);
  if constexpr (kOperation == Operation::kMultiply) {
    const U128 magnitude = Shifted(x.magnitude * y.magnitude, x.x + y.x);
    return SignedProduct{magnitude,
                         (x.negative != y.negative) && !IsZero(magnitude)};
  } else {
    const U128 p = Shifted(x.magnitude, x.x + a.exponent - base);
    const U128 q = Shifted(y.magnitude, y.x + b.exponent - base);
    if (x.negative == y.negative) {
      return SignedProduct{AddMagnitudes(p, q), x.negative};
    }
    if (IsGreater(p, q))
      return SignedProduct{SubtractMagnitudes(p, q), x.negative};
    if (IsGreater(q, p))
      return SignedProduct{SubtractMagnitudes(q, p), y.negative};
    return SignedProduct{U128{0, 0, 0, 0}, false};
  }
}

// Computes the MF16-A result of the operation on the tensors a and b (rows x
// cols, cols % 32 == 0) with the output scale 2^ko: the exact values at the
// exponent `base`, rounded with E = base + 13 - ko.
template <int kBitsA, int kBitsB, Operation kOperation>
__global__ void BinaryActs(Operand a, Operand b, size_t rows, size_t cols,
                           int base, int ko, uint8_t* codes, uint8_t* scales,
                           ActStrides strides) {
  const BlockPos pos = BlockOfWarp(rows, cols);
  if (!pos.valid) return;
  const size_t col = pos.block * 32 + pos.lane;
  const SignedProduct value =
      ExactResult<kBitsA, kBitsB, kOperation>(a, b, pos.row, col, base);
  const int exponent = base + 13 - ko;
  const uint32_t byte = WarpMax(ScaleByteNeeded(value.magnitude, exponent + 3));
  uint16_t* out =
      reinterpret_cast<uint16_t*>(codes + pos.row * strides.code_bytes);
  out[col] = RoundMf16A(value, exponent, byte);
  if (pos.lane == 0) {
    scales[pos.row * strides.scale_bytes + pos.block] =
        static_cast<uint8_t>(byte);
  }
}

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_OPS_ARITH_CUH_
