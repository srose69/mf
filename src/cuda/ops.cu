// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// MF | the host side of the arithmetic on MF-A tensors on the device
// (kernels/cuda/ops/arith.cuh, mf/cuda/codec.hpp).
#include <cstdlib>
#include <stdexcept>

#include "kernels/cuda/ops/arith.cuh"
#include "mf/cuda/codec.hpp"
#include "src/cuda/codec_support.cuh"

namespace mf::cuda {
namespace {

namespace kn = mf::cuda::kernels;

// The exponent kx - h of the values of a tensor of `width` bits.
int ValueExponent(const ActRef& t) { return t.kx - (t.width == 16 ? 16 : 5); }

kn::Operand OperandOf(const ActRef& t) {
  return kn::Operand{static_cast<const uint8_t*>(t.codes), t.scales,
                     detail::StridesOf(t), ValueExponent(t)};
}

// Launches the kernel of the operation for the widths of the operands.
template <kn::Operation kOperation>
void Launch(const ActRef& a, const ActRef& b, ActRef& y, int base, int ko,
            cudaStream_t stream) {
  const unsigned blocks = detail::BlocksFor(a.rows * a.cols);
  const kn::ActStrides strides = detail::StridesOf(y);
  uint8_t* codes = static_cast<uint8_t*>(y.codes);
  const kn::Operand x = OperandOf(a), z = OperandOf(b);
#define MF_LAUNCH_(BITS_A, BITS_B)                                     \
  if (a.width == BITS_A && b.width == BITS_B) {                        \
    kn::BinaryActs<BITS_A, BITS_B, kOperation>                         \
        <<<blocks, kn::kCodecThreads, 0, stream>>>(                    \
            x, z, a.rows, a.cols, base, ko, codes, y.scales, strides); \
  }
  MF_LAUNCH_(8, 8)
  MF_LAUNCH_(8, 16)
  MF_LAUNCH_(16, 8)
  MF_LAUNCH_(16, 16)
#undef MF_LAUNCH_
  MF_CUDA_CHECK(cudaGetLastError());
  y.kx = ko;
}

void CheckOperands(const ActRef& a, const ActRef& b, const ActRef& y,
                   const char* who) {
  detail::CheckTensor(a, who);
  detail::CheckTensor(b, who);
  if (a.rows != b.rows || a.cols != b.cols || y.rows != a.rows ||
      y.cols != a.cols || y.width != 16 || y.codes == nullptr ||
      y.scales == nullptr) {
    throw std::invalid_argument(
        std::string(who) +
        ": the operands and the MF16-A result have the same rows x cols");
  }
}

}  // namespace

void Add(const ActRef& a, const ActRef& b, ActRef& y, int ko,
         cudaStream_t stream) {
  CheckOperands(a, b, y, "mf::cuda::Add");
  const int ea = ValueExponent(a), eb = ValueExponent(b);
  if (std::abs(ea - eb) > kMaxAddExponentGap) {
    throw std::invalid_argument(
        "mf::cuda::Add: the exponents of the operands differ by more than 64");
  }
  Launch<kn::Operation::kAdd>(a, b, y, ea < eb ? ea : eb, ko, stream);
}

void Multiply(const ActRef& a, const ActRef& b, ActRef& y, int ko,
              cudaStream_t stream) {
  CheckOperands(a, b, y, "mf::cuda::Multiply");
  Launch<kn::Operation::kMultiply>(a, b, y, ValueExponent(a) + ValueExponent(b),
                                   ko, stream);
}

}  // namespace mf::cuda
