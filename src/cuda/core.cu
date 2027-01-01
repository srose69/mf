// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// MF | the product of two tensors of the core library on a CUDA device
// (mf/cuda/core.hpp), over the kernels of mf/core/gemm.cuh.
#include <algorithm>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <utility>

#include "kernels/cuda/ops/sums.cuh"
#include "mf/core/gemm.cuh"
#include "mf/cuda/core.hpp"
#include "src/cuda/codec_support.cuh"

namespace mf::cuda {

namespace kn = mf::cuda::kernels;

void detail::TrimCoreScratch() { core::cuda::TrimScratch(); }

struct DeviceCoreTensor::Impl {
  explicit Impl(const core::Tensor& tensor) : device(tensor) {}
  core::cuda::DeviceTensor device;
};

DeviceCoreTensor::DeviceCoreTensor(const core::Tensor& tensor)
    : impl_(std::make_unique<Impl>(tensor)) {}
DeviceCoreTensor::~DeviceCoreTensor() = default;
DeviceCoreTensor::DeviceCoreTensor(DeviceCoreTensor&& other) noexcept = default;
DeviceCoreTensor& DeviceCoreTensor::operator=(
    DeviceCoreTensor&& other) noexcept = default;

size_t DeviceCoreTensor::Rows() const { return impl_->device.rows; }
size_t DeviceCoreTensor::Cols() const { return impl_->device.cols; }
core::Format DeviceCoreTensor::format() const { return impl_->device.format; }
int DeviceCoreTensor::Block() const { return impl_->device.block; }

namespace {

// Throws std::invalid_argument unless the operands can be multiplied.
void CheckOperands(const DeviceCoreTensor& a, const DeviceCoreTensor& b) {
  if (a.Cols() != b.Cols()) {
    throw std::invalid_argument(
        "mf::cuda::GemmCore: the operands differ in cols");
  }
  if (a.Block() != b.Block()) {
    throw std::invalid_argument(
        "mf::cuda::GemmCore: the operands differ in block size");
  }
}

// Returns the exponent q of the exact sums of a product: a sum is the integer
// times 2^q.
int SumExponent(const core::cuda::DeviceTensor& a,
                const core::cuda::DeviceTensor& b) {
  const auto exponent = [](const core::cuda::DeviceTensor& t) {
    return t.scale - core::LatticeH(t.format) -
           (t.block != 0 ? core::kScaleH : 0);
  };
  return exponent(a) + exponent(b);
}

// Returns the smallest output exponent under which no sum saturates MF16-A:
// from the largest magnitude of the `count` sums at `sums`, found on the
// device (two passes over the sums, 24 bytes read back).
int AutoOutputExponent(const uint4* sums, size_t count, int q,
                       detail::Workspace& workspace, cudaStream_t stream) {
  kn::CodecStats start{};
  MF_CUDA_CHECK(cudaMemcpyAsync(workspace.stats, &start, sizeof(start),
                                cudaMemcpyHostToDevice, stream));
  const unsigned blocks = std::min<unsigned>(detail::BlocksFor(count), 4096u);
  kn::PeakHigh<<<blocks, kn::kCodecThreads, 0, stream>>>(sums, count,
                                                         workspace.stats);
  kn::PeakLow<<<blocks, kn::kCodecThreads, 0, stream>>>(sums, count,
                                                        workspace.stats);
  MF_CUDA_CHECK(cudaGetLastError());
  kn::CodecStats result{};
  MF_CUDA_CHECK(cudaMemcpyAsync(&result, workspace.stats, sizeof(result),
                                cudaMemcpyDeviceToHost, stream));
  MF_CUDA_CHECK(cudaStreamSynchronize(stream));
  const u128 peak = (u128(result.peak_high) << 64) | result.peak_low;
  return KoOfBound(std::ldexp(static_cast<double>(peak), q) * (1 + 0x1p-20),
                   Output::kMf16a);
}

}  // namespace

core::Tensor GemmCore(const DeviceCoreTensor& a, const DeviceCoreTensor& b,
                      core::Format out, int scale, cudaStream_t stream) {
  CheckOperands(a, b);
  return core::cuda::Gemm(a.impl_->device, b.impl_->device, out, scale, stream);
}

int GemmCoreMf16a(const DeviceCoreTensor& a, const DeviceCoreTensor& b,
                  ActRef& y, std::optional<int> ko, cudaStream_t stream) {
  CheckOperands(a, b);
  if (y.width != 16 || y.rows != a.Rows() || y.cols != b.Rows() ||
      y.codes == nullptr || y.scales == nullptr) {
    throw std::invalid_argument(
        "mf::cuda::GemmCoreMf16a: y is MF16-A of a.Rows() x b.Rows() values "
        "with its codes and scale bytes");
  }
  const core::cuda::DeviceTensor& da = a.impl_->device;
  const core::cuda::DeviceTensor& db = b.impl_->device;
  const size_t count = a.Rows() * b.Rows();
  const kn::ActStrides strides = detail::StridesOf(y);
  const int q = SumExponent(da, db);

  // The exact sums, four 32-bit limbs each, in the workspace of the stream:
  // the lock is held while the kernels are enqueued, which then run in the
  // order of the stream.
  const auto lease = detail::WorkspaceOf(stream);
  detail::Workspace& workspace = *lease.workspace;
  const std::lock_guard<std::mutex> lock(workspace.mutex);
  const uint4* sums =
      reinterpret_cast<const uint4*>(workspace.Reserve(count * 16));
  core::cuda::GemmSums(da, db, reinterpret_cast<i128*>(workspace.buffer),
                       stream);
  const int output_exponent =
      ko.has_value() ? *ko
                     : AutoOutputExponent(sums, count, q, workspace, stream);

  // The padding of the rows is zero, as in the encoder of the host.
  MF_CUDA_CHECK(
      cudaMemsetAsync(y.codes, 0, y.rows * strides.code_bytes, stream));
  MF_CUDA_CHECK(
      cudaMemsetAsync(y.scales, 0, y.rows * strides.scale_bytes, stream));
  const size_t warps = y.rows * ((y.cols + 31) / 32);
  if (warps != 0) {
    kn::EncodeSums<<<detail::BlocksFor(warps * 32), kn::kCodecThreads, 0,
                     stream>>>(sums, y.rows, y.cols, q - output_exponent + 13,
                               static_cast<uint8_t*>(y.codes), y.scales,
                               strides);
    MF_CUDA_CHECK(cudaGetLastError());
  }
  y.kx = output_exponent;
  return output_exponent;
}

}  // namespace mf::cuda
