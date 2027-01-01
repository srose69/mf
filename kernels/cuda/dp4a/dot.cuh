// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The dp4a dot products of a block of weights with the planes of the
// activations, shared by the GEMM tile and the GEMV pipeline. A plane of the
// activations (formats/act.cuh) holds the digits of V = K mu, so a dp4a chain
// over one plane gives the dot product d_p of a block, weighted by mu already;
// Weigh() adds T d_p 2^(7 (p - first)) to the sum s of the group of planes that
// starts at `first`, and the sum is folded (ActFormat::Fold) when the group is
// complete.
#ifndef MF_KERNELS_CUDA_DP4A_DOT_CUH_
#define MF_KERNELS_CUDA_DP4A_DOT_CUH_

#include <cstdint>

#include "kernels/cuda/common/args.hpp"
#include "kernels/cuda/common/portability.cuh"
#include "kernels/cuda/common/ptx.cuh"
#include "kernels/cuda/formats/act.cuh"
#include "kernels/cuda/formats/bsmf.cuh"

namespace mf::cuda::kernels {

// Returns `d` plus the dp4a dot product of `kWords` words of the weights and
// of one plane.
template <int kWords>
MF_DEVICE int DotWords(int d, const uint32_t* w, const uint32_t* x) {
  MF_UNROLL
  for (int t = 0; t < kWords; ++t) d = Dp4a(w[t], x[t], d);
  return d;
}

// Returns the dot product of the planes of the weights `w` (kPlanes planes of
// kWords words) with one plane `x` of the activations, the plane p counted
// 2^(kShift p) times (K = w0 + 2^kShift w1). Combining the planes before the
// weighting by T costs one shifted add per plane instead of one
// multiplication.
template <int kShift, int kPlanes, int kWords>
MF_DEVICE int PlanesDot(const uint32_t (&w)[kPlanes][kWords],
                        const uint32_t* x) {
  int d = DotWords<kWords>(0, w[0], x);
  MF_UNROLL
  for (int p = 1; p < kPlanes; ++p) {
    d += DotWords<kWords>(0, w[p], x) << (kShift * p);
  }
  return d;
}

// Returns `sum` plus T d 2^shift: the dot product d of a block with a plane of
// the activations weighted by the relative scale T of the block. With kNarrow
// (BSMF4: |d| <= 32 8 127, T < 2^16) the product is one 16-bit multiply, where
// a 32-bit one takes three.
template <bool kNarrow>
MF_DEVICE int Weigh(int sum, int d, int ta, int shift) {
  int product;
  if constexpr (kNarrow) {
#ifdef MF_MUTATE_D16
    // A test build: the dot product is doubled before the 16-bit product,
    // which violates the bound, so the tests must fail.
    product = (static_cast<int>(static_cast<int16_t>(d << 1)) *
               static_cast<int>(static_cast<uint16_t>(ta))) >>
              1;
#else
    product = static_cast<int>(static_cast<int16_t>(d)) *
              static_cast<int>(static_cast<uint16_t>(ta));
#endif
  } else {
    product = ta * d;
  }
  return sum + (product << shift);
}

// The words of the 16 elements of a half chunk, in every plane of the
// activations (the GEMV pipeline).
template <int kPlanes>
struct HalfOperand {
  uint32_t planes[kPlanes][4];
};

// Returns the plane `plane` of the activations in device memory.
MF_DEVICE const int8_t* PlanePointer(const Args& args, int plane) {
  return plane == 0 ? args.plane0
                    : args.plane1 + size_t{static_cast<unsigned>(plane - 1)} *
                                        args.plane_stride;
}

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_DP4A_DOT_CUH_
