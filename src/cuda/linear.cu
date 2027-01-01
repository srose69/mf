// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// MF | the product on MF-A tensors in device memory (mf/cuda/codec.hpp): the
// planes the kernels read are made from the codes of the operand, and the
// output is written as MF16-A in the buffers of the caller. This file chooses
// the kernels of every format (mf/cuda.hpp), so a program that links it holds
// the kernels of all the built formats.
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <type_traits>

#include "kernels/cuda/codec/convert.cuh"
#include "kernels/cuda/dp4a/tuning.cuh"
#include "mf/cuda.hpp"
#include "mf/cuda/codec.hpp"
#include "src/cuda/codec_support.cuh"

namespace mf::cuda {

namespace {

size_t PlaneBytes(const ActRef& x) {
  size_t elements = 0, bytes = 0;
  const size_t planes = x.width == 16 ? 3 : 2;
  if (__builtin_mul_overflow(x.rows, x.cols, &elements) ||
      __builtin_mul_overflow(elements, planes, &bytes)) {
    throw std::invalid_argument(
        "mf::cuda::Linear: activation planes are too large");
  }
  return bytes;
}

// Runs the product of `w` with `x` into `y`. The GEMV kernels of BSMF weights
// (kernels::MayUseGemv) and the tile of MF weights read the int8 planes
// of `x`, made in the workspace of the stream; the BSMF tile reads the packed
// codes, which the operand borrows as they are. Throws std::invalid_argument
// for operands or an output that are not a product of `w` and `x`.
template <class Weights>
void EnqueueLinear(const Weights& w, const ActRef& x, ActRef& y, int ko,
                   int8_t* planes, cudaStream_t stream) {
  constexpr bool kBsmf = std::is_same_v<Weights, DeviceWeights>;
  const detail::kn::ActStrides strides = detail::StridesOf(x);
  // The operand checks the codes before any kernel is launched on them.
  const DeviceActs operand =
      kBsmf ? DeviceActs::BorrowCodes(x.codes, x.scales, x.rows, x.cols,
                                      strides.code_bytes, strides.scale_bytes,
                                      x.kx, x.width, planes)
            : DeviceActs::Borrow(planes, x.scales, x.rows, x.cols,
                                 strides.scale_bytes, x.kx, x.width);
  if (planes != nullptr) {
    const uint8_t* codes = static_cast<const uint8_t*>(x.codes);
    const unsigned blocks = detail::BlocksFor(x.rows * x.cols);
    if (x.width == 8) {
      detail::kn::SplitPlanes<8>
          <<<blocks, detail::kn::kCodecThreads, 0, stream>>>(
              codes, x.scales, x.rows, x.cols, strides, planes);
    } else {
      detail::kn::SplitPlanes<16>
          <<<blocks, detail::kn::kCodecThreads, 0, stream>>>(
              codes, x.scales, x.rows, x.cols, strides, planes);
    }
    MF_CUDA_CHECK(cudaGetLastError());
  }
  DeviceResult result =
      DeviceResult::Borrow(w.Rows(), x.rows, Output::kMf16a,
                           static_cast<uint16_t*>(y.codes), y.scales);
  Options opt;
  opt.stream = stream;
  Gemm(w, operand, ko, result, opt);
  y.kx = ko;
}

template <class Weights>
void LinearOn(const Weights& w, const ActRef& x, ActRef& y, int ko,
              const LinearWorkspace* provided, cudaStream_t stream,
              const char* who) {
  detail::CheckTensor(x, who);
  if (w.Cols() != x.cols || y.width != 16 || y.rows != x.rows ||
      y.cols != w.Rows() || y.codes == nullptr || y.scales == nullptr) {
    throw std::invalid_argument(
        std::string(who) +
        ": y is MF16-A of x.rows x w.rows() values and the operands have the "
        "same cols");
  }
  const size_t bytes = LinearWorkspaceBytes(w, x);
  if (bytes == 0) {
    EnqueueLinear(w, x, y, ko, nullptr, stream);
    return;
  }
  if (provided != nullptr) {
    if (provided->data == nullptr || provided->bytes < bytes ||
        reinterpret_cast<uintptr_t>(provided->data) % 16 != 0) {
      throw std::invalid_argument(
          std::string(who) + ": insufficient or unaligned caller workspace");
    }
    EnqueueLinear(w, x, y, ko, static_cast<int8_t*>(provided->data), stream);
    return;
  }
  const auto lease = detail::WorkspaceOf(stream);
  detail::Workspace& workspace = *lease.workspace;
  const std::lock_guard<std::mutex> lock(workspace.mutex);
  EnqueueLinear(w, x, y, ko,
                reinterpret_cast<int8_t*>(workspace.Reserve(bytes)), stream);
}

}  // namespace

size_t LinearWorkspaceBytes(const DeviceWeights& w, const ActRef& x) {
  detail::CheckTensor(x, "mf::cuda::LinearWorkspaceBytes");
  return w.profile() == Profile::kU &&
                 kernels::MayUseGemv(static_cast<unsigned>(x.rows))
             ? PlaneBytes(x)
             : 0;
}

size_t LinearWorkspaceBytes([[maybe_unused]] const DeviceMfw& w,
                            const ActRef& x) {
  detail::CheckTensor(x, "mf::cuda::LinearWorkspaceBytes");
  return PlaneBytes(x);
}

void Linear(const DeviceWeights& w, const ActRef& x, ActRef& y, int ko,
            cudaStream_t stream) {
  LinearOn(w, x, y, ko, nullptr, stream, "mf::cuda::Linear");
}

void Linear(const DeviceWeights& w, const ActRef& x, ActRef& y, int ko,
            LinearWorkspace workspace, cudaStream_t stream) {
  LinearOn(w, x, y, ko, &workspace, stream, "mf::cuda::Linear");
}

void LinearMfw(const DeviceMfw& w, const ActRef& x, ActRef& y, int ko,
               cudaStream_t stream) {
  LinearOn(w, x, y, ko, nullptr, stream, "mf::cuda::LinearMfw");
}

void LinearMfw(const DeviceMfw& w, const ActRef& x, ActRef& y, int ko,
               LinearWorkspace workspace, cudaStream_t stream) {
  LinearOn(w, x, y, ko, &workspace, stream, "mf::cuda::LinearMfw");
}

}  // namespace mf::cuda
