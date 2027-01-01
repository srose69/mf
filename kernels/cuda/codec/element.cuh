// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The element types of the caller's buffers (float32, float16, bfloat16) for
// the kernels that encode activations and cast them back: a load as the exact
// parts of the value (sign, mantissa, exponent), a store from float (one
// rounding to nearest even for the 16-bit types).
#ifndef MF_KERNELS_CUDA_CODEC_ELEMENT_CUH_
#define MF_KERNELS_CUDA_CODEC_ELEMENT_CUH_

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>

#include "kernels/cuda/common/portability.cuh"

namespace mf::cuda::kernels {

enum class Element : uint8_t { kF32 = 0, kF16 = 1, kBf16 = 2 };

// A finite value as (-1)^negative mantissa 2^exponent, read from the bits of
// the element: exact, no conversion between floating-point types.
struct Parts {
  uint32_t mantissa;
  int exponent;
  bool negative;
  bool finite;
};

// Returns the parts of a value with `fraction_bits` bits of fraction, an
// exponent field of `exponent_bits` bits and the bias `bias`, from its bits
// (the sign on top).
MF_DEVICE Parts PartsOf(uint32_t bits, int fraction_bits, int exponent_bits,
                        int bias) {
  const uint32_t field = (bits >> fraction_bits) & ((1u << exponent_bits) - 1);
  const uint32_t fraction = bits & ((1u << fraction_bits) - 1);
  const bool negative = ((bits >> (fraction_bits + exponent_bits)) & 1u) != 0;
  if (field == (1u << exponent_bits) - 1) return Parts{0, 0, negative, false};
  if (field == 0)
    return Parts{fraction, 1 - bias - fraction_bits, negative, true};
  return Parts{fraction | (1u << fraction_bits),
               static_cast<int>(field) - bias - fraction_bits, negative, true};
}

// Returns the parts of element `i` of the buffer `p` of type `kType`.
template <Element kType>
MF_DEVICE Parts LoadParts(const void* p, size_t i) {
  if constexpr (kType == Element::kF32) {
    return PartsOf(static_cast<const uint32_t*>(p)[i], 23, 8, 127);
  } else if constexpr (kType == Element::kF16) {
    return PartsOf(static_cast<const uint16_t*>(p)[i], 10, 5, 15);
  } else {
    return PartsOf(static_cast<const uint16_t*>(p)[i], 7, 8, 127);
  }
}

// Stores `value` as element `i` of the buffer `p` of type `kType`.
template <Element kType>
MF_DEVICE void StoreElement(void* p, size_t i, float value) {
  if constexpr (kType == Element::kF32) {
    static_cast<float*>(p)[i] = value;
  } else if constexpr (kType == Element::kF16) {
    static_cast<__half*>(p)[i] = __float2half_rn(value);
  } else {
    static_cast<__nv_bfloat16*>(p)[i] = __float2bfloat16_rn(value);
  }
}

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_CODEC_ELEMENT_CUH_
