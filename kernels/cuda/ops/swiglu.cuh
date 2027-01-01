// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// SwiGLU and SiLU of MF-A tensors on the device: out = silu(gate) up, or
// silu(gate), as one chain per element with one rounding into MF16-A at its
// end (the chain is math/swiglu.cuh, the kernel that of ops/elementwise.cuh).
// The results are those of kernels/reference/sigmoid.hpp (SwiGlu, Silu), bit
// for bit, for a given output scale 2^ko.
#ifndef MF_KERNELS_CUDA_OPS_SWIGLU_CUH_
#define MF_KERNELS_CUDA_OPS_SWIGLU_CUH_

#include <cstddef>
#include <cstdint>

#include "kernels/cuda/ops/elementwise.cuh"

namespace mf::cuda::kernels {

// The sign of x up is that of the codes; SiLU is up = 1. The chain of an
// exponent that IsNearExponent has no branch on the data.
struct SwiGluChain : ExpTables {
  static constexpr bool kSignOfOperands = true;
  MF_DEVICE static bool IsNear(int exponent) {
    return IsNearExponent(exponent);
  }
  template <bool kNear>
  MF_DEVICE static Num Element(const Arg& x, const Arg& y,
                               const Row& /*unused*/, const Tables& t,
                               unsigned& /*unused*/) {
    if constexpr (kNear) {
      return SwiGluNear(x.v, y.v, x.negative, x.exponent, y.exponent, t);
    } else {
      return SwiGluFar(x.v, y.v, x.negative, x.exponent, y.exponent, t);
    }
  }
};

// Computes out = silu(gate) up (kUpBits = 8 or 16) or out = silu(gate)
// (kUpBits = 0), as ElementwiseBody.
template <int kGateBits, int kUpBits, int kProbe = kElementwiseNone,
          bool kPeak = false>
__global__ void
    __launch_bounds__(kElementwiseThreads, SwiGluChain::kBlocksPerSm)
    SwiGlu(Operand gate, Operand up, size_t rows, size_t cols, int ko,
           uint8_t* out_codes, uint8_t* out_scales, ActStrides out_strides,
           CodecStats* stats) {
  ElementwiseBody<SwiGluChain, kGateBits, kUpBits, kPeak, kProbe>(
      gate, up, rows, cols, ko, {}, out_codes, out_scales, out_strides, nullptr,
      stats);
}

template <int kGateBits, int kUpBits>
void RunSwiGlu(const FunctionCall& c) {
  const dim3 grid = ElementwiseGrid(c.rows, c.cols);
  if (c.stats != nullptr) {
    SwiGlu<kGateBits, kUpBits, kElementwiseNone, true>
        <<<grid, kElementwiseThreads, 0, c.stream>>>(c.a, c.b, c.rows, c.cols,
                                                     c.ko, c.codes, c.scales,
                                                     c.strides, c.stats);
  } else {
    SwiGlu<kGateBits, kUpBits><<<grid, kElementwiseThreads, 0, c.stream>>>(
        c.a, c.b, c.rows, c.cols, c.ko, c.codes, c.scales, c.strides, c.stats);
  }
}

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_OPS_SWIGLU_CUH_
