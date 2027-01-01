// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// The launches of the kernels of the functions of MF-A tensors, as the host
// side calls them (src/cuda/ops.cu): declarations only, the instances are
// built by ops/instances.cmake.
#ifndef MF_KERNELS_CUDA_OPS_LAUNCH_HPP_
#define MF_KERNELS_CUDA_OPS_LAUNCH_HPP_

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "kernels/cuda/ops/arith.cuh"
#include "mf/ops.hpp"

namespace mf::cuda::kernels {

// The arguments of a function: the operands (b only for two), the MF16-A
// result, the output scale 2^ko, the word that receives the flags (may be
// null). With `stats` set, the kernel writes no result: it takes in
// stats->peak_length the exponent of the top bit of the largest number of the
// results, for the output scale the call chooses.
struct FunctionCall {
  Operand a, b;
  size_t rows, cols;
  int ko;
  uint8_t* codes;
  uint8_t* scales;
  ActStrides strides;
  unsigned* flags;
  CodecStats* stats;
  cudaStream_t stream;
};

// The words of the row scratch of a reduction (softmax, RMSNorm), zeroed
// before the call.
constexpr int kReductionWords = 3;

template <Function kFunction, int kBits>
void RunElementwise(const FunctionCall& call);
template <Function kFunction, int kBitsA, int kBitsB>
void RunPairwise(const FunctionCall& call);
// SiLU is kUpBits = 0.
template <int kGateBits, int kUpBits>
void RunSwiGlu(const FunctionCall& call);

// The passes that reduce the rows of call.a into `scratch` (rows x
// kReductionWords), and the pass that writes the result from it; with
// call.stats set only the last one is the peak pass.
template <int kBits>
void RunSoftmaxRows(const FunctionCall& call, unsigned long long* scratch);
template <int kBits>
void RunSoftmax(const FunctionCall& call, const unsigned long long* scratch);
// call.b is the gain, one row.
template <int kBits>
void RunRmsRows(const FunctionCall& call, unsigned long long* scratch);
template <int kBits, int kGainBits>
void RunRmsNorm(const FunctionCall& call, const unsigned long long* scratch,
                uint32_t eps_mantissa, int eps_exponent);

}  // namespace mf::cuda::kernels

#endif  // MF_KERNELS_CUDA_OPS_LAUNCH_HPP_
