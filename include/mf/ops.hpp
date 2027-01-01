// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// MF | the functions of a layer on MF-A tensors (MF8-A, MF16-A): activations,
// exp and log, roots, division, softmax and RMSNorm, computed on the integers
// of the elements and rounded once into MF16-A. The same bits on every CPU and
// on a CUDA device (mf/cuda/codec.hpp).
//
//   mf::Apply(mf::Function::kSilu, x, ko, out);             y = silu(x)
//   mf::Apply(mf::Function::kSwiGlu, gate, up, ko, out);    y = silu(gate) up
//   mf::RmsNorm(x, gain, eps_mantissa, eps_exponent, ko, out);
#ifndef MF_OPS_HPP_
#define MF_OPS_HPP_

#include <cstdint>
#include <stdexcept>

#include "mf/formats/mf8a.hpp"
#include "mf/out.hpp"

namespace mf {

// The functions of one tensor x, or of two tensors x, x2 of one shape.
enum class Function : uint8_t {
  kSigmoid = 0,
  kTanh = 1,
  kGelu = 2,  // x sigmoid(2 sqrt(2 / pi) (x + 0.044715 x^3))
  kExp2 = 3,
  kExp = 4,
  kLog2 = 5,
  kSqrt = 6,
  kRsqrt = 7,
  kSilu = 8,
  kSoftmax = 9,  // along the rows of x
  kPow = 10,     // x ^ x2
  kDivide = 11,  // x / x2
  kSwiGlu = 12,  // silu(x) x2
};

constexpr bool TakesSecond(Function f) {
  return f == Function::kPow || f == Function::kDivide ||
         f == Function::kSwiGlu;
}

// The output scale that a function chooses from its results: the smallest
// under which none of them saturates.
constexpr int kAutoOutputScale = -2147483647 - 1;

// The flags of a function: an element outside its domain, a result set to the
// largest value of the output scale.
constexpr unsigned kFlagInvalid = 1, kFlagOverflow = 2;

// Elementwise sum or product of two equally shaped MF-A tensors. Writes
// MF16-A into out at the explicit output scale 2^ko. Add requires the value
// exponents (kx - h) of the operands to differ by at most 64.
void Add(const ActView& a, const ActView& b, int ko, const Out& out);
void Mul(const ActView& a, const ActView& b, int ko, const Out& out);

// Computes out = f(x), or f(x, x2), on the CPU: out is MF16-A of the shape of
// x with the output scale 2^ko. Returns the flags; `scale` (may be null)
// receives the output scale. x2 is read only by the functions of two tensors.
unsigned Apply(Function f, const ActView& x, const ActView& x2, int ko,
               const Out& out, int* scale = nullptr);

inline unsigned Apply(Function f, const ActView& x, int ko, const Out& out,
                      int* scale = nullptr) {
  if (TakesSecond(f))
    throw std::invalid_argument(
        "mf::Apply: the function requires two operands");
  return Apply(f, x, x, ko, out, scale);
}

// Computes out = x gain / sqrt(mean of x^2 along the row + eps) on the CPU:
// gain is one row of the columns of x, eps = eps_mantissa 2^eps_exponent is
// positive. As Apply.
unsigned RmsNorm(const ActView& x, const ActView& gain, uint32_t eps_mantissa,
                 int eps_exponent, int ko, const Out& out,
                 int* scale = nullptr);

}  // namespace mf

#endif  // MF_OPS_HPP_
