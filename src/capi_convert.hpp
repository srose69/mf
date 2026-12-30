// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The element types of the caller of the C interface: float32, float16 and
// bfloat16, and the conversions between them and float.
#ifndef MF_SRC_CAPI_CONVERT_HPP_
#define MF_SRC_CAPI_CONVERT_HPP_

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "mf/mf.h"

namespace mf::detail {

inline float Bf16ToFloat(uint16_t b) {
  const uint32_t u = uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// To nearest, ties to even; finite values.
inline uint16_t FloatToBf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return uint16_t(u >> 16);
}

inline float HalfToFloat(uint16_t h) {
  const uint32_t sign = uint32_t(h & 0x8000u) << 16;
  const int exponent = (h >> 10) & 31;
  uint32_t fraction = h & 0x3FFu, bits = 0;
  if (exponent == 0) {
    if (fraction != 0) {
      int e = -1;
      do {
        ++e;
        fraction <<= 1;
      } while ((fraction & 0x400u) == 0);
      fraction &= 0x3FFu;
      bits = sign | (uint32_t(112 - e) << 23) | (fraction << 13);
    } else {
      bits = sign;
    }
  } else if (exponent == 31) {
    bits = sign | 0x7F800000u | (fraction << 13);
  } else {
    bits = sign | (uint32_t(exponent + 112) << 23) | (fraction << 13);
  }
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

inline uint16_t FloatToHalf(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u, fraction = x & 0x7FFFFFu;
  const uint32_t field = (x >> 23) & 0xFFu;
  if (field == 255)
    return uint16_t(sign | 0x7C00u | (fraction != 0 ? 0x200u : 0u));
  const int e = int(field) - 112;
  if (e >= 31) return uint16_t(sign | 0x7C00u);
  if (e <= 0) {  // Subnormal or zero in half.
    if (e < -10) return uint16_t(sign);
    const uint32_t m = fraction | 0x800000u, shift = uint32_t(14 - e),
                   rest = m & ((1u << shift) - 1), halfway = 1u << (shift - 1);
    uint32_t h = m >> shift;
    if (rest > halfway || (rest == halfway && (h & 1u))) ++h;
    return uint16_t(sign | h);
  }
  uint32_t h = (uint32_t(e) << 10) | (fraction >> 13);
  const uint32_t rest = fraction & 0x1FFFu;
  if (rest > 0x1000u || (rest == 0x1000u && (h & 1u)))
    ++h;  // A carry into the exponent is the right result.
  return uint16_t(sign | h);
}

// Stores the floats x[0 .. n - 1] into a buffer of `type`.
inline void StoreValues(const float* x, size_t n, mf_dtype type, void* out) {
  for (size_t i = 0; i < n; ++i) {
    if (type == MF_F32)
      static_cast<float*>(out)[i] = x[i];
    else
      static_cast<uint16_t*>(out)[i] =
          type == MF_F16 ? FloatToHalf(x[i]) : FloatToBf16(x[i]);
  }
}

}  // namespace mf::detail

#endif  // MF_SRC_CAPI_CONVERT_HPP_
