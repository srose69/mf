// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// MF | the host side of the functions of MF-A tensors on the device
// (kernels/cuda/ops; mf/cuda/codec.hpp).
#include <climits>
#include <stdexcept>
#include <type_traits>

#include "kernels/cuda/ops/launch.hpp"
#include "mf/cuda/codec.hpp"
#include "src/cuda/codec_support.cuh"

namespace mf::cuda {

namespace {

namespace kn = mf::cuda::kernels;

using detail::CheckOperands;
using detail::OperandOf;

// The bytes of the word of the flags at the head of the scratch of a call.
constexpr size_t kFlagBytes = 16;

// Calls f with the width of a tensor as a compile-time constant.
template <class F>
void WithWidth(int width, const F& f) {
  if (width == 16) {
    f(std::integral_constant<int, 16>{});
  } else {
    f(std::integral_constant<int, 8>{});
  }
}

// Launches the kernel of `function` for the widths of the operands; `rows` is
// the scratch of softmax.
void LaunchFunction(Function function, int bits, int bits2,
                    const kn::FunctionCall& call,
                    const unsigned long long* rows) {
  WithWidth(bits, [&](auto a) {
    constexpr int kA = decltype(a)::value;
#define MF_ONE_(FN)                             \
  case Function::FN:                            \
    kn::RunElementwise<Function::FN, kA>(call); \
    return;
#define MF_TWO_(FN)                                                \
  case Function::FN:                                               \
    WithWidth(bits2, [&](auto b) {                                 \
      kn::RunPairwise<Function::FN, kA, decltype(b)::value>(call); \
    });                                                            \
    return;
    switch (function) {
      MF_ONE_(kSigmoid)
      MF_ONE_(kTanh)
      MF_ONE_(kGelu)
      MF_ONE_(kExp2)
      MF_ONE_(kExp)
      MF_ONE_(kLog2)
      MF_ONE_(kSqrt)
      MF_ONE_(kRsqrt)
      MF_TWO_(kPow)
      MF_TWO_(kDivide)
      case Function::kSilu:
        kn::RunSwiGlu<kA, 0>(call);
        return;
      case Function::kSwiGlu:
        WithWidth(bits2,
                  [&](auto b) { kn::RunSwiGlu<kA, decltype(b)::value>(call); });
        return;
      case Function::kSoftmax:
        kn::RunSoftmax<kA>(call, rows);
        return;
    }
#undef MF_ONE_
#undef MF_TWO_
  });
}

// Returns the output scale under which no result of `launch` saturates, as the
// reference chooses it: 18 below the exponent of the top bit of the largest
// result, 0 for results that are all zero. Runs the peak pass and reads it
// back, so it waits for the stream of `call`.
template <class Launch>
int ChosenScale(kn::FunctionCall& call, const detail::Workspace& workspace,
                const Launch& launch) {
  const kn::CodecStats start{~0ULL, 0, 0, INT32_MIN, 0, 0};
  MF_CUDA_CHECK(cudaMemcpyAsync(workspace.stats, &start, sizeof(start),
                                cudaMemcpyHostToDevice, call.stream));
  call.stats = workspace.stats;
  launch();
  call.stats = nullptr;
  kn::CodecStats result{};
  MF_CUDA_CHECK(cudaMemcpyAsync(&result, workspace.stats, sizeof(result),
                                cudaMemcpyDeviceToHost, call.stream));
  MF_CUDA_CHECK(cudaStreamSynchronize(call.stream));
  return result.peak_length == INT32_MIN ? 0 : result.peak_length - 18;
}

// The scratch of a call in the workspace of its stream: the word of the flags,
// then the words of the rows of a reduction. Zeroed in the order of the
// stream.
struct Scratch {
  unsigned* flags;
  unsigned long long* rows;
};

Scratch ZeroedScratch(detail::Workspace& workspace, size_t rows,
                      cudaStream_t stream) {
  const size_t bytes =
      kFlagBytes + rows * kn::kReductionWords * sizeof(unsigned long long);
  uint8_t* buffer = workspace.Reserve(bytes);
  MF_CUDA_CHECK(cudaMemsetAsync(buffer, 0, bytes, stream));
  return {reinterpret_cast<unsigned*>(buffer),
          reinterpret_cast<unsigned long long*>(buffer + kFlagBytes)};
}

kn::FunctionCall CallOf(const kn::Operand& a, const kn::Operand& b,
                        const ActRef& x, const ActRef& y, cudaStream_t stream) {
  return {a,        b,
          x.rows,   x.cols,
          0,        static_cast<uint8_t*>(y.codes),
          y.scales, detail::StridesOf(y),
          nullptr,  nullptr,
          stream};
}

}  // namespace

void Apply(Function function, const ActRef& x, const ActRef& x2, ActRef& y,
           int ko, unsigned* flags, cudaStream_t stream) {
  const ActRef& second = TakesSecond(function) ? x2 : x;
  CheckOperands(x, second, y, "mf::cuda::Apply");
  const bool softmax = function == Function::kSoftmax;
  const auto lease = detail::WorkspaceOf(stream);
  detail::Workspace& workspace = *lease.workspace;
  const std::lock_guard<std::mutex> lock(workspace.mutex);
  const Scratch scratch =
      ZeroedScratch(workspace, softmax ? x.rows : 0, stream);
  kn::FunctionCall call = CallOf(OperandOf(x), OperandOf(second), x, y, stream);
  if (softmax) {
    WithWidth(x.width, [&](auto a) {
      kn::RunSoftmaxRows<decltype(a)::value>(call, scratch.rows);
    });
  }
  const auto launch = [&] {
    LaunchFunction(function, x.width, second.width, call, scratch.rows);
  };
  if (ko == kAutoOutputScale) ko = ChosenScale(call, workspace, launch);
  call.ko = ko;
  if (flags != nullptr) call.flags = scratch.flags;
  launch();
  MF_CUDA_CHECK(cudaGetLastError());
  y.kx = ko;
  if (flags != nullptr) {
    // The flags of the chains are kFlagInvalid and kFlagOverflow.
    MF_CUDA_CHECK(cudaMemcpyAsync(flags, scratch.flags, sizeof(*flags),
                                  cudaMemcpyDeviceToHost, stream));
    MF_CUDA_CHECK(cudaStreamSynchronize(stream));
  }
}

void RmsNorm(const ActRef& x, const ActRef& gain, uint32_t eps_mantissa,
             int eps_exponent, ActRef& y, int ko, cudaStream_t stream) {
  CheckOperands(x, x, y, "mf::cuda::RmsNorm");
  detail::CheckTensor(gain, "mf::cuda::RmsNorm");
  if (gain.rows != 1 || gain.cols != x.cols || eps_mantissa == 0) {
    throw std::invalid_argument(
        "mf::cuda::RmsNorm: the gain is one row of the columns of x, eps is"
        " positive");
  }
  const auto lease = detail::WorkspaceOf(stream);
  detail::Workspace& workspace = *lease.workspace;
  const std::lock_guard<std::mutex> lock(workspace.mutex);
  const Scratch scratch = ZeroedScratch(workspace, x.rows, stream);
  kn::FunctionCall call = CallOf(OperandOf(x), OperandOf(gain), x, y, stream);
  WithWidth(x.width, [&](auto a) {
    kn::RunRmsRows<decltype(a)::value>(call, scratch.rows);
  });
  const auto launch = [&] {
    WithWidth(x.width, [&](auto a) {
      WithWidth(gain.width, [&](auto g) {
        kn::RunRmsNorm<decltype(a)::value, decltype(g)::value>(
            call, scratch.rows, eps_mantissa, eps_exponent);
      });
    });
  };
  if (ko == kAutoOutputScale) ko = ChosenScale(call, workspace, launch);
  call.ko = ko;
  launch();
  MF_CUDA_CHECK(cudaGetLastError());
  y.kx = ko;
}

}  // namespace mf::cuda
