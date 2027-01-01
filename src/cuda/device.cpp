// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// MF | the tensors and results in device memory (mf/cuda.hpp): uploads, the
// device layout of the weights, the int8 planes of the activations, downloads.
#include <algorithm>
#include <cstring>
#include <utility>

#include "mf/cuda/tensors.hpp"
namespace mf {
namespace cuda {
namespace {
template <class T>
void Release(T*& p) {
  if (p) cudaFree(p);
  p = nullptr;
}
// A copy of host memory in device memory, complete when the call returns: a
// copy from pageable memory returns before its DMA has finished, and a kernel
// on a stream that does not wait for the default stream (cudaStreamNonBlocking)
// could otherwise read the old contents.
template <class T>
T* Upload(const T* host, size_t count) {
  T* d = nullptr;
  MF_CUDA_CHECK(cudaMalloc(&d, std::max<size_t>(count * sizeof(T), 1)));
  try {
    if (count) {
      MF_CUDA_CHECK(cudaMemcpyAsync(d, host, count * sizeof(T),
                                    cudaMemcpyHostToDevice, 0));
      MF_CUDA_CHECK(cudaStreamSynchronize(0));
    }
  } catch (...) {
    cudaFree(d);
    throw;
  }
  return d;
}
void CheckDevice() {
  int dev = 0, major = 0, minor = 0;
  MF_CUDA_CHECK(cudaGetDevice(&dev));
  MF_CUDA_CHECK(
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
  MF_CUDA_CHECK(
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
  if (major * 10 + minor < 61)
    throw std::runtime_error(
        "mf::cuda: the kernels need compute capability 6.1 or newer, device " +
        std::to_string(dev) + " has " + std::to_string(major) + "." +
        std::to_string(minor));
}
}  // namespace

DeviceWeights::DeviceWeights(const BsmfView& A) {
  if (A.cols % 32 || A.rows + kGroupRows >= (size_t(1) << 31))
    throw std::invalid_argument(
        "mf::cuda::DeviceWeights:the kernels take rows of a multiple of 32 "
        "elements and fewer than 2^31 rows");
  CheckDevice();
  M_ = A.rows;
  K_ = A.cols;
  w_ = A.w;
  b_ = A.b;
  t_ = A.t;
  profile_ = A.profile;
  const BsmfGeometry& g = A.geometry;
  element_stride_ = g.chunks * size_t(g.w) * 4;
  relative_stride_ = g.rel_units * g.rel_unit_bytes;
  // the region of the row codes, the relative codes and the elements, in layout
  // kLane
  std::vector<uint8_t> lane;
  const uint8_t* payload = A.rowcode;
  if (A.layout != Layout::kLane) {
    lane = Relayout(A.rowcode - g.rowcode_offset, g.size, Layout::kLane);
    payload = lane.data() + g.rowcode_offset;
  }
  try {
    data_ = Upload(payload, g.PayloadBytes());
    rowcode_ = data_;
    relcode_ = data_ + (g.relcode_offset - g.rowcode_offset);
    elem_ = data_ + (g.elem_offset - g.rowcode_offset);
    T_ = Upload(A.T, 16);
    int64_t q[256];
    for (int i = 0; i < 256; ++i) q[i] = kQ.q[i];
    Q_ = Upload(q, 256);
    if (profile_ == Profile::kQ) {
      int16_t k[128] = {};
      for (size_t m = 0; m < A.lattice.Count(); ++m)
        k[m] = int16_t(A.lattice.k[m]);
      lattice_ = Upload(k, 128);
    }
  } catch (...) {
    Release(data_);
    Release(T_);
    Release(Q_);
    Release(lattice_);
    throw;
  }
}
DeviceWeights::~DeviceWeights() {
  Release(data_);
  Release(T_);
  Release(Q_);
  Release(lattice_);
}
DeviceWeights& DeviceWeights::operator=(DeviceWeights&& o) noexcept {
  if (this != &o) {
    Release(data_);
    Release(T_);
    Release(Q_);
    Release(lattice_);
    data_ = std::exchange(o.data_, nullptr);
    T_ = std::exchange(o.T_, nullptr);
    Q_ = std::exchange(o.Q_, nullptr);
    lattice_ = std::exchange(o.lattice_, nullptr);
    profile_ = o.profile_;
    rowcode_ = o.rowcode_;
    relcode_ = o.relcode_;
    elem_ = o.elem_;
    M_ = o.M_;
    K_ = o.K_;
    element_stride_ = o.element_stride_;
    relative_stride_ = o.relative_stride_;
    w_ = o.w_;
    b_ = o.b_;
    t_ = o.t_;
  }
  return *this;
}

DeviceMfw::DeviceMfw(const MfwView& view) {
  if (view.cols % 32 || view.rows + kGroupRows >= (size_t(1) << 31))
    throw std::invalid_argument(
        "mf::cuda::DeviceMfw:the kernels take rows of a multiple of 32 "
        "elements and fewer than 2^31 rows");
  CheckDevice();
  M_ = view.rows;
  K_ = view.cols;
  w_ = view.w;
  exponent_ = view.exponent;
  profile_ = view.profile;
  const MfwGeometry& g = view.geometry;
  element_stride_ = g.chunks * size_t(g.w) * 4;
  // the region of the elements, in layout kLane
  std::vector<uint8_t> lane;
  const uint8_t* payload = view.elem;
  if (view.layout != Layout::kLane) {
    lane = RelayoutMfw(view.elem - g.elem_offset, g.size, Layout::kLane);
    payload = lane.data() + g.elem_offset;
  }
  try {
    elem_ = Upload(payload, g.PayloadBytes());
    if (profile_ == Profile::kQ && w_ == 16) {
      int32_t ranges[64];
      for (int range = 0; range < 32; ++range) {
        ranges[range] = view.lattice.start[range];
        ranges[32 + range] = view.lattice.step[range];
      }
      ranges_ = Upload(ranges, 64);
    } else if (profile_ == Profile::kQ) {
      int16_t k[128] = {};
      for (uint32_t m = 0; m < (uint32_t{1} << (w_ - 1)); ++m)
        k[m] = int16_t(view.lattice.K(m));
      lattice_ = Upload(k, 128);
    }
  } catch (...) {
    Release(elem_);
    Release(lattice_);
    Release(ranges_);
    throw;
  }
}
DeviceMfw::~DeviceMfw() {
  Release(elem_);
  Release(lattice_);
  Release(ranges_);
}
DeviceMfw& DeviceMfw::operator=(DeviceMfw&& o) noexcept {
  if (this != &o) {
    Release(elem_);
    Release(lattice_);
    Release(ranges_);
    elem_ = std::exchange(o.elem_, nullptr);
    lattice_ = std::exchange(o.lattice_, nullptr);
    ranges_ = std::exchange(o.ranges_, nullptr);
    profile_ = o.profile_;
    M_ = o.M_;
    K_ = o.K_;
    element_stride_ = o.element_stride_;
    w_ = o.w_;
    exponent_ = o.exponent_;
  }
  return *this;
}

DeviceActs::DeviceActs(const ActView& X)
    : planes_mutex_(std::make_unique<std::mutex>()) {
  if (X.rows < 1 || X.cols % 32)
    throw std::invalid_argument(
        "mf::cuda::DeviceActs:the kernels take rows of a multiple of 32 "
        "elements");
  CheckDevice();
  N_ = X.rows;
  K_ = X.cols;
  kx_ = X.kx;
  w_ = X.w;
  xs_stride_ = Align16(X.cols / 32);
  std::vector<uint8_t> xs(xs_stride_ * X.rows, 0);
  for (size_t n = 0; n < X.rows; ++n)
    std::memcpy(xs.data() + n * xs_stride_, X.scale + n * X.sstride,
                X.cols / 32);
  try {
    xs_ = Upload(xs.data(), xs.size());
    code_stride_ = X.cols * X.w / 8;
    std::vector<uint8_t> codes(X.rows * code_stride_);
    for (size_t n = 0; n < X.rows; ++n) {
      for (size_t k = 0; k < X.cols; ++k) {
        const uint32_t c = X.Code(n, k);
        codes[n * code_stride_ + k * (X.w / 8)] = static_cast<uint8_t>(c);
        if (X.w == 16) {
          codes[n * code_stride_ + 2 * k + 1] = static_cast<uint8_t>(c >> 8);
        }
      }
    }
    codes_ = Upload(codes.data(), codes.size());
  } catch (...) {
    Release(xs_);
    Release(codes_);
    throw;
  }
}
DeviceActs DeviceActs::Borrow(int8_t* planes, uint8_t* scales, size_t rows,
                              size_t cols, size_t scale_stride, int kx,
                              int width) {
  if (rows < 1 || cols % 32 || (width != 8 && width != 16) ||
      scale_stride < cols / 32)
    throw std::invalid_argument(
        "mf::cuda::DeviceActs::Borrow:rows of a multiple of 32 elements, "
        "MF8-A or MF16-A");
  DeviceActs x;
  x.x0_ = planes;
  x.xs_ = scales;
  x.N_ = rows;
  x.K_ = cols;
  x.xs_stride_ = scale_stride;
  x.kx_ = kx;
  x.w_ = width;
  x.owned_ = false;
  return x;
}
DeviceActs DeviceActs::BorrowCodes(const void* codes, uint8_t* scales,
                                   size_t rows, size_t cols, size_t code_stride,
                                   size_t scale_stride, int kx, int width,
                                   int8_t* planes) {
  DeviceActs x = Borrow(planes, scales, rows, cols, scale_stride, kx, width);
  if (codes == nullptr || code_stride < cols * (width / 8) ||
      reinterpret_cast<uintptr_t>(codes) % 16 != 0 || code_stride % 16 != 0) {
    throw std::invalid_argument(
        "mf::cuda::DeviceActs::BorrowCodes:packed code rows of a stride that "
        "is a multiple of 16 bytes, from an address that is one, are needed");
  }
  x.codes_ = const_cast<uint8_t*>(static_cast<const uint8_t*>(codes));
  x.code_stride_ = code_stride;
  return x;
}
DeviceActs::~DeviceActs() {
  if (owned_) {
    Release(x0_);
    Release(xs_);
    Release(codes_);
  }
}
DeviceActs& DeviceActs::operator=(DeviceActs&& o) noexcept {
  if (this != &o) {
    if (owned_) {
      Release(x0_);
      Release(xs_);
      Release(codes_);
    }
    x0_ = std::exchange(o.x0_, nullptr);
    planes_mutex_ = std::move(o.planes_mutex_);
    xs_ = std::exchange(o.xs_, nullptr);
    codes_ = std::exchange(o.codes_, nullptr);
    code_stride_ = o.code_stride_;
    N_ = o.N_;
    K_ = o.K_;
    xs_stride_ = o.xs_stride_;
    kx_ = o.kx_;
    w_ = o.w_;
    owned_ = o.owned_;
  }
  return *this;
}

DeviceResult::DeviceResult(size_t M, size_t N, Output kind, bool exact)
    : M_(M), N_(N), kind_(kind) {
  try {
    MF_CUDA_CHECK(cudaMalloc(&code_, std::max<size_t>(CodeCount(), 1) * 2));
    if (kind == Output::kMf16a)
      MF_CUDA_CHECK(cudaMalloc(&scale_, std::max<size_t>(N * Sstride(), 1)));
    if (exact) {
      MF_CUDA_CHECK(cudaMalloc(&hi_, std::max<size_t>(M * N, 1) * 8));
      MF_CUDA_CHECK(cudaMalloc(&lo_, std::max<size_t>(M * N, 1) * 8));
    }
  } catch (...) {
    Release(code_);
    Release(scale_);
    Release(hi_);
    Release(lo_);
    throw;
  }
}
DeviceResult DeviceResult::Borrow(size_t M, size_t N, Output kind,
                                  uint16_t* codes, uint8_t* scales) {
  if (M < 1 || N < 1 || codes == nullptr ||
      (kind == Output::kMf16a && scales == nullptr))
    throw std::invalid_argument(
        "mf::cuda::DeviceResult::Borrow:the buffers of the result are "
        "needed");
  DeviceResult y;
  y.code_ = codes;
  y.scale_ = kind == Output::kMf16a ? scales : nullptr;
  y.M_ = M;
  y.N_ = N;
  y.kind_ = kind;
  y.owned_ = false;
  return y;
}
DeviceResult::~DeviceResult() {
  if (owned_) {
    Release(code_);
    Release(scale_);
    Release(hi_);
    Release(lo_);
  }
}
DeviceResult& DeviceResult::operator=(DeviceResult&& o) noexcept {
  if (this != &o) {
    if (owned_) {
      Release(code_);
      Release(scale_);
      Release(hi_);
      Release(lo_);
    }
    code_ = std::exchange(o.code_, nullptr);
    scale_ = std::exchange(o.scale_, nullptr);
    hi_ = std::exchange(o.hi_, nullptr);
    lo_ = std::exchange(o.lo_, nullptr);
    M_ = o.M_;
    N_ = o.N_;
    kind_ = o.kind_;
    ko = o.ko;
    owned_ = o.owned_;
  }
  return *this;
}

#ifdef MF_PROBE_COUNT
unsigned long long* ProbeCounters() {
  static unsigned long long* counters = [] {
    unsigned long long* p = nullptr;
    MF_CUDA_CHECK(cudaMalloc(&p, 2 * sizeof(unsigned long long)));
    MF_CUDA_CHECK(cudaMemset(p, 0, 2 * sizeof(unsigned long long)));
    return p;
  }();
  return counters;
}
#endif
Mf16aResult DownloadMf16a(const DeviceResult& y) {
  if (y.Kind() != Output::kMf16a)
    throw std::invalid_argument(
        "mf::cuda::DownloadMf16a:the result is static MF16");
  Mf16aResult r(y.Rows(), y.Cols(), y.ko);
  MF_CUDA_CHECK(cudaMemcpy(r.codes.data(), y.Codes(), r.codes.size() * 2,
                           cudaMemcpyDeviceToHost));
  MF_CUDA_CHECK(cudaMemcpy(r.scales.data(), y.Scales(), r.scales.size(),
                           cudaMemcpyDeviceToHost));
  return r;
}
Mf16Result DownloadMf16(const DeviceResult& y) {
  if (y.Kind() != Output::kMf16)
    throw std::invalid_argument("mf::cuda::DownloadMf16:the result is MF16-A");
  Mf16Result r(y.Rows(), y.Cols(), y.ko);
  MF_CUDA_CHECK(cudaMemcpy(r.codes.data(), y.Codes(), r.codes.size() * 2,
                           cudaMemcpyDeviceToHost));
  return r;
}
std::vector<i128> DownloadExact(const DeviceResult& y) {
  if (!y.ExactHi())
    throw std::invalid_argument(
        "mf::cuda::DownloadExact:the result has no exact values");
  const size_t n = y.Rows() * y.Cols();
  std::vector<int64_t> hi(n);
  std::vector<uint64_t> lo(n);
  std::vector<i128> out(n);
  MF_CUDA_CHECK(
      cudaMemcpy(hi.data(), y.ExactHi(), n * 8, cudaMemcpyDeviceToHost));
  MF_CUDA_CHECK(
      cudaMemcpy(lo.data(), y.ExactLo(), n * 8, cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < n; ++i) out[i] = Join128(hi[i], lo[i]);
  return out;
}
}  // namespace cuda
}  // namespace mf
