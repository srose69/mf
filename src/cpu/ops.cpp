// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The CPU entry of the functions of a layer on MF-A tensors (mf/ops.hpp): the
// kernel of the architecture the build targets where it applies, the scalar
// reference otherwise, as entry.hpp does for the product.
//
//   Intel with AVX2 (kernels/cpu/intel/math/swiglu.hpp): SiLU and SwiGLU of
//     every pair of widths, on a CPU with AVX2 and FMA.
//   Reference (kernels/reference): every other function, and those two on a
//     CPU without the instructions.
//
// Compiled for the instruction set of the CPU kernels (CMakeLists.txt).
#include "mf/ops.hpp"

#include <cstdint>

#include "kernels/reference/activations.hpp"
#include "kernels/reference/functions.hpp"
#include "kernels/reference/roots.hpp"
#include "kernels/reference/sigmoid.hpp"

#if defined(__AVX2__)
#include "kernels/cpu/intel/math/swiglu.hpp"
#endif

namespace mf {

unsigned Apply(Function f, const ActView& x, const ActView& x2, int ko,
               const Out& out, int* scale) {
#if defined(__AVX2__)
  if ((f == Function::kSilu || f == Function::kSwiGlu) &&
      __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
    return f == Function::kSilu ? intel::Silu(x, ko, out, scale)
                                : intel::SwiGlu(x, x2, ko, out, scale);
  }
#endif
  switch (f) {
    case Function::kSigmoid:
      return reference::Sigmoid(x, ko, out, scale);
    case Function::kTanh:
      return reference::Tanh(x, ko, out, scale);
    case Function::kGelu:
      return reference::Gelu(x, ko, out, scale);
    case Function::kExp2:
      return reference::Exp2(x, ko, out, scale);
    case Function::kExp:
      return reference::Exp(x, ko, out, scale);
    case Function::kLog2:
      return reference::Log2(x, ko, out, scale);
    case Function::kSqrt:
      return reference::Sqrt(x, ko, out, scale);
    case Function::kRsqrt:
      return reference::Rsqrt(x, ko, out, scale);
    case Function::kSilu:
      return reference::Silu(x, ko, out, scale);
    case Function::kSoftmax:
      return reference::Softmax(x, ko, out, scale);
    case Function::kPow:
      return reference::Pow(x, x2, ko, out, scale);
    case Function::kDivide:
      return reference::Divide(x, x2, ko, out, scale);
    case Function::kSwiGlu:
      return reference::SwiGlu(x, x2, ko, out, scale);
  }
  return 0;
}

unsigned RmsNorm(const ActView& x, const ActView& gain, uint32_t eps_mantissa,
                 int eps_exponent, int ko, const Out& out, int* scale) {
  return reference::RmsNorm(
      x, gain, reference::Epsilon{eps_mantissa, eps_exponent}, ko, out, scale);
}

}  // namespace mf
