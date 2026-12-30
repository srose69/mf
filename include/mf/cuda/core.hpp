// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// MF | the product of two tensors of the core library (mf/core/mf.hpp: MF4,
// MF6, MF8 or MF16 in either profile, with or without blocks) on a CUDA
// device. The tensors and the results are in host memory; the product copies
// the operands to the device, computes there and copies the result back. The
// sum is exact and rounded once, bit for bit as mf::core::Gemm with alpha = 1
// and no C.
//
//   mf::cuda::DeviceCoreTensor a(host_a), b(host_b);
//   mf::core::Tensor d = mf::cuda::GemmCore(a, b, mf::core::Format::kSame, 0);
//
// Errors throw std::runtime_error (CUDA) or std::invalid_argument (shapes,
// formats, a block size that is not a multiple of 32).
#ifndef MF_CUDA_CORE_HPP_
#define MF_CUDA_CORE_HPP_

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "mf/core/mf.hpp"
#include "mf/cuda/codec.hpp"

namespace mf::cuda {

// A tensor of the core library in device memory of the current device, in the
// layout of the core kernels (tiles of 32 rows). It owns the memory; it can be
// moved and not copied. The device that was current when it was made must be
// current when it is used.
class DeviceCoreTensor {
 public:
  explicit DeviceCoreTensor(const core::Tensor& tensor);
  ~DeviceCoreTensor();
  DeviceCoreTensor(DeviceCoreTensor&& other) noexcept;
  DeviceCoreTensor& operator=(DeviceCoreTensor&& other) noexcept;
  DeviceCoreTensor(const DeviceCoreTensor&) = delete;
  DeviceCoreTensor& operator=(const DeviceCoreTensor&) = delete;

  [[nodiscard]] size_t Rows() const;
  [[nodiscard]] size_t Cols() const;
  [[nodiscard]] core::Format format() const;
  [[nodiscard]] int Block() const;

 private:
  friend core::Tensor GemmCore(const DeviceCoreTensor& a,
                               const DeviceCoreTensor& b, core::Format out,
                               int scale, cudaStream_t stream);
  friend int GemmCoreMf16a(const DeviceCoreTensor& a, const DeviceCoreTensor& b,
                           ActRef& y, std::optional<int> ko,
                           cudaStream_t stream);
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Returns D = A B^T (a.Rows() x b.Rows()) as a tensor of the format `out`
// (core::Format::kSame: that of `a`) at the tensor exponent `scale`: the exact
// sum, block multipliers included, rounded once to the nearest node, ties
// toward the smaller magnitude, saturating. The flags of the roundings are in
// the tensor. Waits for `stream`. Throws std::invalid_argument if the operands
// differ in cols or in block size.
core::Tensor GemmCore(const DeviceCoreTensor& a, const DeviceCoreTensor& b,
                      core::Format out, int scale, cudaStream_t stream);

// Computes A B^T as MF16-A into the device buffers of `y` (width 16, rows =
// a.Rows() tokens, cols = b.Rows() features, the codes and the scale bytes in
// the rows of ActCodeStride and ActScaleStride): the exact sums, rounded once
// to the nearest node of the output scale 2^ko, ties toward the smaller
// magnitude, saturating, with a scale byte per block of 32 features. Without a
// `ko` it is the smallest one under which no output saturates, found from the
// sums (this reads them back and waits for `stream`; with a given `ko` the call
// is asynchronous). Sets y.kx to the exponent and returns it. Throws
// std::invalid_argument for a `y` of another shape.
int GemmCoreMf16a(const DeviceCoreTensor& a, const DeviceCoreTensor& b,
                  ActRef& y, std::optional<int> ko, cudaStream_t stream);

}  // namespace mf::cuda

#endif  // MF_CUDA_CORE_HPP_
