// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// MF | the product on MF-A tensors in device memory (mf/cuda/codec.hpp): the
// planes the kernels read are made from the codes of the operand, and the
// output is written as MF16-A in the buffers of the caller. This file chooses
// the kernels of every format (mf/cuda.hpp), so a program that links it holds
// the kernels of all the built formats.
#include <mutex>
#include <stdexcept>

#include "kernels/cuda/codec/convert.cuh"
#include "mf/cuda.hpp"
#include "mf/cuda/codec.hpp"
#include "src/cuda/codec_support.cuh"

namespace mf::cuda {

namespace {

// Makes the planes of `x` in the workspace of the stream and runs the product
// of `w` with them into `y`. Throws std::invalid_argument for operands or an
// output that are not a product of `w` and `x`.
template <class Weights>
void LinearOn(const Weights& w, const ActRef& x, ActRef& y, int ko,
              cudaStream_t stream, const char* who) {
  detail::CheckTensor(x, who);
  if (w.Cols() != x.cols || y.width != 16 || y.rows != x.rows ||
      y.cols != w.Rows() || y.codes == nullptr || y.scales == nullptr) {
    throw std::invalid_argument(
        std::string(who) +
        ": y is MF16-A of x.rows x w.rows() values and the operands have the "
        "same cols");
  }
  const size_t planes_count = x.width == 16 ? 3 : 2;
  detail::Workspace& workspace = detail::WorkspaceOf(stream);
  const std::lock_guard<std::mutex> lock(workspace.mutex);
  int8_t* planes = reinterpret_cast<int8_t*>(
      workspace.Reserve(planes_count * x.rows * x.cols));
  const detail::kn::ActStrides strides = detail::StridesOf(x);
  const uint8_t* codes = static_cast<const uint8_t*>(x.codes);
  const unsigned blocks = detail::BlocksFor(x.rows * x.cols);
  if (x.width == 8) {
    detail::kn::SplitPlanes<8>
        <<<blocks, detail::kn::kCodecThreads, 0, stream>>>(
            codes, x.rows, x.cols, strides, planes);
  } else {
    detail::kn::SplitPlanes<16>
        <<<blocks, detail::kn::kCodecThreads, 0, stream>>>(
            codes, x.rows, x.cols, strides, planes);
  }
  MF_CUDA_CHECK(cudaGetLastError());
  const DeviceActs operand = DeviceActs::Borrow(
      planes, x.scales, x.rows, x.cols, strides.scale_bytes, x.kx, x.width);
  DeviceResult result =
      DeviceResult::Borrow(w.Rows(), x.rows, Output::kMf16a,
                           static_cast<uint16_t*>(y.codes), y.scales);
  Options opt;
  opt.stream = stream;
  Gemm(w, operand, ko, result, opt);
  y.kx = ko;
}

}  // namespace

void Linear(const DeviceWeights& w, const ActRef& x, ActRef& y, int ko,
            cudaStream_t stream) {
  LinearOn(w, x, y, ko, stream, "mf::cuda::Linear");
}

void LinearMfw(const DeviceMfw& w, const ActRef& x, ActRef& y, int ko,
               cudaStream_t stream) {
  LinearOn(w, x, y, ko, stream, "mf::cuda::LinearMfw");
}

}  // namespace mf::cuda
