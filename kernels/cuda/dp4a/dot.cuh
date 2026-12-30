// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The dp4a dot products of a block of weights with the planes of the
// activations, shared by the GEMM tile and the GEMV pipeline. The planes of
// an activation code are int8 (ActFormat<kBits>::kPlanes of them); a dp4a
// chain over one plane gives the dot product d_p of a block, and the weighted
// sums s = T d are formed per group of planes that the format weights apart
// (ActFormat::kPasses). Two shapes:
//   Pass<kBits>   the GEMM tile takes the groups one after the other: the
//                 operand of a pass holds the planes of one group.
//   Block<kBits>  the GEMV pipeline holds all the planes of a half chunk at
//                 once and forms all the sums.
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

template <int kBits>
struct Pass;

// MF8-A: one pass with both planes combined by the weighting of the format.
template <>
struct Pass<8> {
  static constexpr int kPlanes = 2;  // The planes of a pass.

  // Returns the first plane of pass `pass`.
  MF_HOST_DEVICE static constexpr int First(int) { return 0; }

  template <int kWords>
  struct Operand {
    uint32_t planes[kPlanes][kWords];
  };

  // Returns `sum` + ta (d0 + 2 d1) for the weights `w` (kWeightPlanes planes
  // of kWords words, plane shift kShift) of a block, d0 and d1 the dot
  // products of all the weight planes with the first and the second plane of
  // `x`, weighted by the format `Format`.
  template <class Format, int kShift, int kWeightPlanes, int kWords>
  MF_DEVICE static int Dot(int sum, const uint32_t (&w)[kWeightPlanes][kWords],
                           const Operand<kWords>& x, int ta) {
    return Format::Weight(sum, PlanesDot<kShift>(w, x.planes[0]),
                          PlanesDot<kShift>(w, x.planes[1]), ta);
  }
};

// MF16-A: one pass per plane, each plane weighted apart.
template <>
struct Pass<16> {
  static constexpr int kPlanes = 1;

  MF_HOST_DEVICE static constexpr int First(int pass) { return pass; }

  template <int kWords>
  struct Operand {
    uint32_t planes[kPlanes][kWords];
  };

  // Returns `sum` + ta d0 for the weights `w` of a block and the plane of `x`.
  template <class Format, int kShift, int kWeightPlanes, int kWords>
  MF_DEVICE static int Dot(int sum, const uint32_t (&w)[kWeightPlanes][kWords],
                           const Operand<kWords>& x, int ta) {
    const int d = PlanesDot<kShift>(w, x.planes[0]);
    if constexpr (kWeightPlanes == 1) {
      return sum + ta * d;
    } else {
      return Format::Weight(sum, d, 0, ta);
    }
  }
};

template <int kBits>
struct Block;

// The words of the 16 elements of a half chunk, in every plane of the
// activations.
template <int kPlanes>
struct HalfOperand {
  uint32_t planes[kPlanes][4];
};

// MF8-A: the dot products d0 and d1 with the two planes are weighted into one
// sum by the weight format.
template <>
struct Block<8> {
  static constexpr int kPlanes = 2;
  static constexpr int kSums = 1;
  using Operand = HalfOperand<kPlanes>;

  // Adds the dot products of kWords words at `offset` to `d`.
  template <int kWords>
  MF_DEVICE static void Dots(int (&d)[kPlanes], const uint32_t* w,
                             const Operand& x, int offset) {
    d[0] = DotWords<kWords>(d[0], w, x.planes[0] + offset);
    d[1] = DotWords<kWords>(d[1], w, x.planes[1] + offset);
  }

  // Adds the weighted dot products `d` of a complete block to `s`.
  template <int kWidth>
  MF_DEVICE static void Weight(int (&s)[kSums], const int (&d)[kPlanes],
                               int ta) {
    s[0] = WeightFormat<kWidth>::Weight(s[0], d[0], d[1], ta);
  }

  // Adds the weighted dot products of a block of kWords words to `s`.
  template <int kWidth, int kWords>
  MF_DEVICE static void Accumulate(int (&s)[kSums], const uint32_t* w,
                                   const Operand& x, int offset, int ta) {
    int d[kPlanes] = {};
    Dots<kWords>(d, w, x, offset);
    Weight<kWidth>(s, d, ta);
  }
};

// MF16-A: every plane has a sum of its own.
template <>
struct Block<16> {
  static constexpr int kPlanes = 3;
  static constexpr int kSums = 3;
  using Operand = HalfOperand<kPlanes>;

  template <int kWords>
  MF_DEVICE static void Dots(int (&d)[kPlanes], const uint32_t* w,
                             const Operand& x, int offset) {
    MF_UNROLL
    for (int p = 0; p < kPlanes; ++p) {
      d[p] = DotWords<kWords>(d[p], w, x.planes[p] + offset);
    }
  }

  template <int kWidth>
  MF_DEVICE static void Weight(int (&s)[kSums], const int (&d)[kPlanes],
                               int ta) {
    MF_UNROLL
    for (int p = 0; p < kPlanes; ++p) s[p] += ta * d[p];
  }

  template <int kWidth, int kWords>
  MF_DEVICE static void Accumulate(int (&s)[kSums], const uint32_t* w,
                                   const Operand& x, int offset, int ta) {
    int d[kPlanes] = {};
    Dots<kWords>(d, w, x, offset);
    Weight<kWidth>(s, d, ta);
  }
};

// Returns the plane `plane` of the activations in device memory.
MF_DEVICE const int8_t* PlanePointer(const Args& args, int plane) {
  return plane == 0 ? args.plane0
                    : args.plane1 + size_t{static_cast<unsigned>(plane - 1)} *
                                        args.plane_stride;
}

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_DP4A_DOT_CUH_
