// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
//
// MF | the host side of the codec kernels (kernels/cuda/codec): the casts of
// MF-A tensors in device memory to and from floating-point types, and what the
// product needs of its operands (mf/cuda/codec.hpp). The product itself is in
// linear.cu.
#include <cstring>
#include <type_traits>

#include "kernels/cuda/codec/acts.cuh"
#include "kernels/cuda/codec/convert.cuh"
#include "kernels/cuda/codec/weights.cuh"
#include "mf/cuda/codec.hpp"
#include "mf/encode.hpp"
#include "src/cuda/codec_support.cuh"

namespace mf::cuda {
namespace {

using detail::BlocksFor;
using detail::CheckTensor;
using detail::StridesOf;
using detail::WorkspaceOf;
namespace kn = mf::cuda::kernels;

// Calls f(std::integral_constant<kn::Element, T>) for the element type.
template <class F>
void WithElement(Dtype type, const F& f) {
  switch (type) {
    case Dtype::kF32:
      f(std::integral_constant<kn::Element, kn::Element::kF32>{});
      return;
    case Dtype::kF16:
      f(std::integral_constant<kn::Element, kn::Element::kF16>{});
      return;
    case Dtype::kBf16:
      f(std::integral_constant<kn::Element, kn::Element::kBf16>{});
      return;
  }
  throw std::invalid_argument("mf::cuda: an unknown element type");
}

// Zeroes the padding of the rows of scale bytes, as the host encoders do.
void ClearScalePadding(const ActRef& x, cudaStream_t stream) {
  const size_t used = (x.cols + 31) / 32, stride = ActScaleStride(x.cols);
  if (stride > used) {
    MF_CUDA_CHECK(cudaMemset2DAsync(x.scales + used, stride, 0, stride - used,
                                    x.rows, stream));
  }
}

}  // namespace

void TrimWorkspace() {
  int device = 0;
  MF_CUDA_CHECK(cudaGetDevice(&device));
  detail::WorkspaceCache& cache = detail::Cache(device);
  const std::unique_lock<std::shared_mutex> lock(cache.gate);
  if (!cache.entries.empty()) {
    MF_CUDA_CHECK(cudaDeviceSynchronize());
    for (auto entry = cache.entries.begin(); entry != cache.entries.end();) {
      if (entry->second) entry->second->Release();
      entry = cache.entries.erase(entry);
    }
  }
  detail::TrimCoreScratch();
}

void CastToActs(const void* values, Dtype type, const ActRef& y,
                cudaStream_t stream) {
  CheckTensor(y, "mf::cuda::CastToActs");
  if (values == nullptr) {
    throw std::invalid_argument("mf::cuda::CastToActs: the values are null");
  }
  const kn::ActStrides strides = StridesOf(y);
  uint8_t* codes = static_cast<uint8_t*>(y.codes);
  const unsigned blocks = BlocksFor(y.rows * y.cols);
  WithElement(type, [&](auto tag) {
    constexpr kn::Element kType = decltype(tag)::value;
    if (y.width == 8) {
      kn::EncodeMf8a<kType><<<blocks, kn::kCodecThreads, 0, stream>>>(
          values, y.rows, y.cols, y.kx, codes, y.scales, strides);
    } else {
      kn::EncodeMf16a<kType><<<blocks, kn::kCodecThreads, 0, stream>>>(
          values, y.rows, y.cols, y.kx, codes, y.scales, strides);
    }
  });
  MF_CUDA_CHECK(cudaGetLastError());
  ClearScalePadding(y, stream);
}

int FindExponent(const void* values, Dtype type, size_t rows, size_t cols,
                 int width, cudaStream_t stream) {
  if (values == nullptr || rows == 0 || cols == 0 || cols % 32 != 0 ||
      (width != 8 && width != 16)) {
    throw std::invalid_argument(
        "mf::cuda::FindExponent:rows x cols values, cols % 32 == 0");
  }
  const auto lease = WorkspaceOf(stream);
  detail::Workspace& workspace = *lease.workspace;
  const std::lock_guard<std::mutex> lock(workspace.mutex);
  const kn::CodecStats start{~0ULL, 0, 0, 0, 0, 0};
  MF_CUDA_CHECK(cudaMemcpyAsync(workspace.stats, &start, sizeof(start),
                                cudaMemcpyHostToDevice, stream));
  const unsigned blocks = BlocksFor(rows * cols);
  WithElement(type, [&](auto tag) {
    constexpr kn::Element kType = decltype(tag)::value;
    if (width == 8) {
      kn::FindSmallestBlock<kType, 8><<<blocks, kn::kCodecThreads, 0, stream>>>(
          values, rows, cols, workspace.stats);
    } else {
      kn::FindSmallestBlock<kType, 16>
          <<<blocks, kn::kCodecThreads, 0, stream>>>(values, rows, cols,
                                                     workspace.stats);
    }
  });
  MF_CUDA_CHECK(cudaGetLastError());
  kn::CodecStats result{};
  MF_CUDA_CHECK(cudaMemcpyAsync(&result, workspace.stats, sizeof(result),
                                cudaMemcpyDeviceToHost, stream));
  MF_CUDA_CHECK(cudaStreamSynchronize(stream));
  if (result.non_finite != 0) {
    throw std::invalid_argument(
        "mf::cuda::FindExponent:a NaN or an infinity in the values");
  }
  double smallest = 0;
  if (result.smallest_scale_bits != ~0ULL) {
    std::memcpy(&smallest, &result.smallest_scale_bits, sizeof(smallest));
  }
  return AutoKx(smallest);
}

void CastActs(const ActRef& x, Dtype type, void* out, cudaStream_t stream) {
  CheckTensor(x, "mf::cuda::CastActs", false);
  if (out == nullptr) {
    throw std::invalid_argument("mf::cuda::CastActs: the output is null");
  }
  const kn::ActStrides strides = StridesOf(x);
  const uint8_t* codes = static_cast<const uint8_t*>(x.codes);
  const unsigned blocks = BlocksFor(x.rows * x.cols);
  WithElement(type, [&](auto tag) {
    constexpr kn::Element kType = decltype(tag)::value;
    if (x.width == 8) {
      kn::CastActs<kType, 8><<<blocks, kn::kCodecThreads, 0, stream>>>(
          codes, x.scales, x.rows, x.cols, strides, x.kx, out);
    } else {
      kn::CastActs<kType, 16><<<blocks, kn::kCodecThreads, 0, stream>>>(
          codes, x.scales, x.rows, x.cols, strides, x.kx, out);
    }
  });
  MF_CUDA_CHECK(cudaGetLastError());
}

void CastWeights(const DeviceWeights& w, Dtype type, void* out,
                 cudaStream_t stream) {
  if (out == nullptr) {
    throw std::invalid_argument("mf::cuda::CastWeights: the output is null");
  }
  const kn::WeightData data{w.Elem(),   w.Relcode(), w.Rowcode(), w.TableT(),
                            w.TableQ(), w.Lattice(), w.Scale()};
  const kn::WeightShape shape{w.Width(),
                              w.Block(),
                              static_cast<unsigned>(w.Rows()),
                              static_cast<unsigned>(w.Cols()),
                              static_cast<unsigned>(w.ElementStride()),
                              static_cast<unsigned>(w.RelativeStride())};
  const unsigned blocks = BlocksFor(w.Rows() * w.Cols());
  WithElement(type, [&](auto tag) {
    constexpr kn::Element kType = decltype(tag)::value;
    kn::CastWeights<kType>
        <<<blocks, kn::kCodecThreads, 0, stream>>>(data, shape, out);
  });
  MF_CUDA_CHECK(cudaGetLastError());
}

double ActivationL1(const ActRef& x, cudaStream_t stream) {
  CheckTensor(x, "mf::cuda::ActivationL1");
  const auto lease = WorkspaceOf(stream);
  detail::Workspace& workspace = *lease.workspace;
  const std::lock_guard<std::mutex> lock(workspace.mutex);
  unsigned long long* sums =
      reinterpret_cast<unsigned long long*>(workspace.Reserve(x.rows * 8));
  MF_CUDA_CHECK(cudaMemsetAsync(sums, 0, x.rows * 8, stream));
  const kn::CodecStats start{~0ULL, 0, 0, 0, 0, 0};
  MF_CUDA_CHECK(cudaMemcpyAsync(workspace.stats, &start, sizeof(start),
                                cudaMemcpyHostToDevice, stream));
  const kn::ActStrides strides = StridesOf(x);
  const uint8_t* codes = static_cast<const uint8_t*>(x.codes);
  const unsigned blocks = BlocksFor(x.rows * x.cols);
  if (x.width == 8) {
    kn::RowSums<8><<<blocks, kn::kCodecThreads, 0, stream>>>(
        codes, x.scales, x.rows, x.cols, strides, sums);
  } else {
    kn::RowSums<16><<<blocks, kn::kCodecThreads, 0, stream>>>(
        codes, x.scales, x.rows, x.cols, strides, sums);
  }
  kn::MaxRowSums<kn::kCodecThreads>
      <<<1, kn::kCodecThreads, 0, stream>>>(sums, x.rows, workspace.stats);
  MF_CUDA_CHECK(cudaGetLastError());
  kn::CodecStats result{};
  MF_CUDA_CHECK(cudaMemcpyAsync(&result, workspace.stats, sizeof(result),
                                cudaMemcpyDeviceToHost, stream));
  MF_CUDA_CHECK(cudaStreamSynchronize(stream));
  return static_cast<double>(result.largest_row_sum);
}

int PeakExponent(const ActRef& x, cudaStream_t stream) {
  CheckTensor(x, "mf::cuda::PeakExponent");
  const auto lease = WorkspaceOf(stream);
  detail::Workspace& workspace = *lease.workspace;
  const std::lock_guard<std::mutex> lock(workspace.mutex);
  const kn::CodecStats start{~0ULL, 0, 0, INT32_MIN, 0, 0};
  MF_CUDA_CHECK(cudaMemcpyAsync(workspace.stats, &start, sizeof(start),
                                cudaMemcpyHostToDevice, stream));
  const kn::ActStrides strides = StridesOf(x);
  const uint8_t* codes = static_cast<const uint8_t*>(x.codes);
  const unsigned blocks = BlocksFor(x.rows * x.cols);
  if (x.width == 8) {
    kn::PeakLength<8><<<blocks, kn::kCodecThreads, 0, stream>>>(
        codes, x.scales, x.rows, x.cols, strides, workspace.stats);
  } else {
    kn::PeakLength<16><<<blocks, kn::kCodecThreads, 0, stream>>>(
        codes, x.scales, x.rows, x.cols, strides, workspace.stats);
  }
  MF_CUDA_CHECK(cudaGetLastError());
  kn::CodecStats result{};
  MF_CUDA_CHECK(cudaMemcpyAsync(&result, workspace.stats, sizeof(result),
                                cudaMemcpyDeviceToHost, stream));
  MF_CUDA_CHECK(cudaStreamSynchronize(stream));
  if (result.peak_length == INT32_MIN) return INT32_MIN;
  return result.peak_length + x.kx - (x.width == 16 ? 16 : 5);
}

const int8_t* DeviceActs::Planes() const { return Planes(nullptr); }

const int8_t* DeviceActs::Planes(cudaStream_t stream) const {
  if (!planes_mutex_) return x0_;
  const std::lock_guard<std::mutex> lock(*planes_mutex_);
  if (x0_ != nullptr || codes_ == nullptr) return x0_;
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  MF_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
  if (capture != cudaStreamCaptureStatusNone) {
    throw std::runtime_error(
        "CUDA DeviceActs::Planes: prepare the planes before graph capture");
  }
  int8_t* planes = nullptr;
  MF_CUDA_CHECK(cudaMalloc(&planes, (w_ == 16 ? 3 : 2) * N_ * K_));
  try {
    const kn::ActStrides strides{code_stride_, xs_stride_};
    const unsigned blocks = BlocksFor(N_ * K_);
    if (w_ == 16) {
      kn::SplitPlanes<16><<<blocks, kn::kCodecThreads, 0, stream>>>(
          codes_, xs_, N_, K_, strides, planes);
    } else {
      kn::SplitPlanes<8><<<blocks, kn::kCodecThreads, 0, stream>>>(
          codes_, xs_, N_, K_, strides, planes);
    }
    MF_CUDA_CHECK(cudaGetLastError());
    MF_CUDA_CHECK(cudaStreamSynchronize(stream));
    x0_ = planes;
  } catch (...) {
    cudaFree(planes);
    throw;
  }
  return x0_;
}

}  // namespace mf::cuda
