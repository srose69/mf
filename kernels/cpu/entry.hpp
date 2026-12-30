// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The CPU entry of one weight format and one activation format (kActWidth = 8:
// MF8-A, 16: MF16-A): the kernel of the architecture the build targets where it
// applies, the scalar reference otherwise. GemmCpu takes BSMF weights of a
// width and a block (kWidth, kBlock), GemmMfwCpu MF weights without blocks of a
// width (formats/mfw.hpp).
//
//   Intel with AVX2 (kernels/cpu/intel): weights in layout kDword, of profile
//     U or Q, rows of a multiple of 32 elements, nonempty operands. The
//     instructions are AVX2, and AVX-VNNI when the build has it. The kernels
//     of another vendor go to a directory of their own beside it
//     (kernels/cpu/amd), with the same layers.
//   Reference (kernels/reference): everything else, any layout and profile.
//
// An instance file of the build (kernels/cpu/instances.cmake) includes the
// format header of the kernel before this file; it does not include the
// choice among the formats (mf/gemm.hpp), which would instantiate the kernels
// of every format here.
#ifndef MF_KERNELS_CPU_ENTRY_HPP_
#define MF_KERNELS_CPU_ENTRY_HPP_

#include "kernels/reference/gemm.hpp"
#include "kernels/reference/mfw.hpp"
#include "mf/formats/bsmf.hpp"
#include "mf/formats/mf8a.hpp"
#include "mf/formats/mfw.hpp"
#include "mf/out.hpp"

#if defined(__AVX2__)
#include "kernels/cpu/intel/gemm/bsmf.hpp"
#include "kernels/cpu/intel/gemm/gemm.hpp"
#include "kernels/cpu/intel/gemm/mfw.hpp"
#endif  // __AVX2__

namespace mf::detail {

#if defined(__AVX2__)
// Returns whether the CPU that runs the program has the instructions the Intel
// kernels were compiled for (a wheel is built for AVX2 and runs on any CPU).
inline bool HostRunsIntelKernels() {
  static const bool kRuns =
      __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  return kRuns;
}
#endif  // __AVX2__

// Computes out = A X^T, exact, for the weights `weights` (BSMF of width
// `kWidth` and block `kBlock`) and the activations `acts` (MF8-A or MF16-A,
// by `kActWidth`). The Intel kernel takes the weights in layout kDword, of
// either profile, with cols % 32 == 0 and nonempty operands, on a CPU with
// AVX2; every other product, of weights in layout kLane included, is the
// scalar reference.
template <int kWidth, int kBlock, int kActWidth>
void GemmCpu(const BsmfView& weights, const ActView& acts, const Out& out) {
#if defined(__AVX2__)
  if (weights.layout == Layout::kDword && weights.cols % 32 == 0 &&
      weights.rows != 0 && acts.rows != 0 && HostRunsIntelKernels()) {
    if (weights.profile == Profile::kQ) {
      intel::Gemm<intel::BsmfWeights<kWidth, kBlock, true>, kActWidth>(
          weights, acts, out);
    } else {
      intel::Gemm<intel::BsmfWeights<kWidth, kBlock, false>, kActWidth>(
          weights, acts, out);
    }
    return;
  }
#endif  // __AVX2__
  reference::Gemm(weights, acts, out);
}

// Computes out = A X^T, exact, for the MF weights without blocks `weights` of
// width `kWidth` and the activations `acts` (MF8-A or MF16-A, by `kActWidth`).
// The Intel kernel takes them under the same conditions as GemmCpu; every other
// product is the scalar reference.
template <int kWidth, int kActWidth>
void GemmMfwCpu(const MfwView& weights, const ActView& acts, const Out& out) {
#if defined(__AVX2__)
  if (weights.layout == Layout::kDword && weights.cols % 32 == 0 &&
      weights.rows != 0 && acts.rows != 0 && HostRunsIntelKernels()) {
    if (weights.profile == Profile::kQ) {
      intel::Gemm<intel::MfwWeights<kWidth, true>, kActWidth>(weights, acts,
                                                              out);
    } else {
      intel::Gemm<intel::MfwWeights<kWidth, false>, kActWidth>(weights, acts,
                                                               out);
    }
    return;
  }
#endif  // __AVX2__
  reference::GemmMfw(weights, acts, out);
}

}  // namespace mf::detail

#endif  // MF_KERNELS_CPU_ENTRY_HPP_
