// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-MF-Commercial
// Copyright 2026 Ivan K. (Simple Rose)
// MF | the tensors and results in device memory and the options of a product on
// a CUDA device (the product itself: mf/cuda.hpp).
#ifndef MF_CUDA_TENSORS_HPP_
#define MF_CUDA_TENSORS_HPP_
#include <cuda_runtime.h>

#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "mf/gemm.hpp"
#ifndef MF_CUDA_CHECK
#define MF_CUDA_CHECK(x)                                                    \
  do {                                                                      \
    const cudaError_t e_ = (x);                                             \
    if (e_ != cudaSuccess)                                                  \
      throw std::runtime_error(std::string("CUDA: ") +                      \
                               cudaGetErrorString(e_) + " at " + __FILE__ + \
                               ":" + std::to_string(__LINE__));             \
  } while (0)
#endif
namespace mf::cuda {
// BSMF weights in device memory: the row codes, the relative codes and the
// elements of the tensor in layout kLane (formats/bsmf.hpp), in groups of 32
// rows with the last group padded with zero rows, then the table T of the
// relative code and the lattice Q of the row scale. A tensor in layout kDword
// is permuted on upload.
class DeviceWeights {
 public:
  explicit DeviceWeights(const BsmfView& w);
  ~DeviceWeights();
  DeviceWeights(DeviceWeights&& o) noexcept { *this = std::move(o); }
  DeviceWeights& operator=(DeviceWeights&& o) noexcept;
  DeviceWeights(const DeviceWeights&) = delete;
  DeviceWeights& operator=(const DeviceWeights&) = delete;
  [[nodiscard]] int Width() const { return w_; }
  [[nodiscard]] int Block() const { return b_; }
  [[nodiscard]] size_t Rows() const { return M_; }
  [[nodiscard]] size_t Cols() const { return K_; }
  [[nodiscard]] float Scale() const { return t_; }  // the tensor scale t
  [[nodiscard]] const uint8_t* Elem() const { return elem_; }
  [[nodiscard]] const uint8_t* Relcode() const { return relcode_; }
  [[nodiscard]] const uint8_t* Rowcode() const { return rowcode_; }
  [[nodiscard]] size_t ElementStride() const {
    return element_stride_;
  }  // the bytes of the elements of one row (all its chunks)
  [[nodiscard]] size_t RelativeStride() const {
    return relative_stride_;
  }  // the bytes of the relative codes of one row
  [[nodiscard]] const int32_t* TableT() const { return T_; }
  [[nodiscard]] const int64_t* TableQ() const { return Q_; }
  [[nodiscard]] Profile profile() const { return profile_; }
  [[nodiscard]] const int16_t* Lattice() const {
    return lattice_;
  }  // profile Q: the lattice integer K of every magnitude index (128 values),
     // else null
 private:
  uint8_t* data_ = nullptr;
  const uint8_t* rowcode_ = nullptr;
  const uint8_t* relcode_ = nullptr;
  const uint8_t* elem_ = nullptr;
  int32_t* T_ = nullptr;
  int64_t* Q_ = nullptr;
  int16_t* lattice_ = nullptr;
  Profile profile_ = Profile::kU;
  size_t M_ = 0, K_ = 0, element_stride_ = 0, relative_stride_ = 0;
  int w_ = 0, b_ = 0;
  float t_ = 1;
};
// MF weights without blocks (formats/mfw.hpp) in device memory: the elements
// of the tensor in layout kLane, in groups of 32 rows with the last group
// padded with zero rows; for profile Q also the table of the lattice that the
// kernels stage (K of every magnitude index for the widths 4, 6 and 8, the
// starts and the steps of the 32 ranges for width 16). A tensor in layout
// kDword is permuted on upload.
class DeviceMfw {
 public:
  explicit DeviceMfw(const MfwView& view);
  ~DeviceMfw();
  DeviceMfw(DeviceMfw&& o) noexcept { *this = std::move(o); }
  DeviceMfw& operator=(DeviceMfw&& o) noexcept;
  DeviceMfw(const DeviceMfw&) = delete;
  DeviceMfw& operator=(const DeviceMfw&) = delete;
  [[nodiscard]] int Width() const { return w_; }
  [[nodiscard]] size_t Rows() const { return M_; }
  [[nodiscard]] size_t Cols() const { return K_; }
  [[nodiscard]] int Exponent() const { return exponent_; }  // e: K 2^e.
  [[nodiscard]] Profile profile() const { return profile_; }
  [[nodiscard]] const uint8_t* Elem() const { return elem_; }
  [[nodiscard]] size_t ElementStride() const {
    return element_stride_;
  }  // the bytes of the elements of one row (all its chunks)
  [[nodiscard]] const int16_t* Lattice() const {
    return lattice_;
  }  // profile Q, width 4, 6 or 8: K of every magnitude index (128), else null
  [[nodiscard]] const int32_t* Ranges() const {
    return ranges_;
  }  // profile Q, width 16: A[G] and D[G] (64 values), else null

 private:
  uint8_t* elem_ = nullptr;
  int16_t* lattice_ = nullptr;
  int32_t* ranges_ = nullptr;
  Profile profile_ = Profile::kU;
  size_t M_ = 0, K_ = 0, element_stride_ = 0;
  int w_ = 0, exponent_ = 0;
};
// Activations in device memory: the packed codes, which the GEMM tile reads,
// and the int8 planes, which the GEMV kernels and the tile of MF weights read.
// An owned object makes the planes on the first call of Planes(). The planes
// hold the weighted lattice integers V = K mu (the lattice integer of a code
// times the multiplier mu = 8 .. 15 of the scale byte of its block; N x K each,
// plane p at Planes() + p Plane()) and the scale byte of every block of 32 (N
// rows of ScaleStride() bytes). MF8-A: two planes, V = x0 + 2^7 x1 (V <= 2730);
// MF16-A: three, V = x0 + 2^7 x1 + 2^14 x2 (V <= 721890), the sign on every
// plane (|x0|, |x1| <= 127, |x2| <= 44).
class DeviceActs {
 public:
  explicit DeviceActs(const ActView& x);
  // Activations that already are in device memory (the output of the encoder
  // kernels, mf/cuda/codec.hpp): the planes and the scale bytes (rows of
  // ScaleStride bytes) belong to the caller, who keeps them alive for as long
  // as the object is used.
  static DeviceActs Borrow(int8_t* planes, uint8_t* scales, size_t rows,
                           size_t cols, size_t scale_stride, int kx, int width);
  // Packed codes without a materialized int8-plane buffer (GEMM).
  // The GEMM tile reads the packed codes (code_stride bytes a row), the GEMV
  // kernels the planes, which may be null: such an object has the tile for
  // every token.
  static DeviceActs BorrowCodes(const void* codes, uint8_t* scales, size_t rows,
                                size_t cols, size_t code_stride,
                                size_t scale_stride, int kx, int width,
                                int8_t* planes = nullptr);
  ~DeviceActs();
  DeviceActs(DeviceActs&& o) noexcept { *this = std::move(o); }
  DeviceActs& operator=(DeviceActs&& o) noexcept;
  DeviceActs(const DeviceActs&) = delete;
  DeviceActs& operator=(const DeviceActs&) = delete;
  [[nodiscard]] size_t Rows() const { return N_; }
  [[nodiscard]] size_t Cols() const { return K_; }
  [[nodiscard]] int Kx() const { return kx_; }
  [[nodiscard]] int Width() const {
    return w_;
  }  // bits of an activation code: 8 (MF8-A) or 16 (MF16-A)
  [[nodiscard]] int Exponent() const {
    return w_ == 16 ? kx_ - 11 : kx_;
  }  // what Mf16Scales takes (ActView::Exponent)
  [[nodiscard]] const int8_t* Planes() const;
  // On first use of owned codes, builds the planes on stream and waits before
  // publishing them. During graph capture the planes must already exist.
  [[nodiscard]] const int8_t* Planes(cudaStream_t stream) const;
  [[nodiscard]] bool HasPlanes() const {
    if (!planes_mutex_) return x0_ != nullptr;
    const std::lock_guard<std::mutex> lock(*planes_mutex_);
    return x0_ != nullptr;
  }
  [[nodiscard]] size_t Plane() const { return N_ * K_; }
  [[nodiscard]] const uint8_t* Scales() const { return xs_; }
  [[nodiscard]] size_t ScaleStride() const { return xs_stride_; }
  [[nodiscard]] const uint8_t* Codes() const { return codes_; }
  [[nodiscard]] size_t CodeStride() const { return code_stride_; }

 private:
  DeviceActs() = default;
  mutable int8_t* x0_ = nullptr;
  std::unique_ptr<std::mutex> planes_mutex_;
  uint8_t* xs_ = nullptr;
  uint8_t* codes_ = nullptr;
  size_t code_stride_ = 0;
  size_t N_ = 0, K_ = 0, xs_stride_ = 0;
  int kx_ = 0, w_ = 8;
  bool owned_ = true;
};

// The outputs of a product of M weight rows and N activation rows in device
// memory: MF16 codes M x N (index m N + n), or MF16-A codes Y[n][m] (N rows of
// ystride()) and scale bytes (N rows of sstride()); with `exact` also the exact
// results acc Q as two's complement halves, M x N each.
class DeviceResult {
 public:
  DeviceResult(size_t M, size_t N, Output kind, bool exact = false);
  DeviceResult(const DeviceWeights& w, const DeviceActs& x, Output kind,
               bool exact = false)
      : DeviceResult(w.Rows(), x.Rows(), kind, exact) {}
  DeviceResult(const DeviceMfw& w, const DeviceActs& x, Output kind,
               bool exact = false)
      : DeviceResult(w.Rows(), x.Rows(), kind, exact) {}
  // A result in buffers of the caller (device memory, kept alive while the
  // object is used): MF16 codes M x N, or MF16-A codes N x ystride() and scale
  // bytes N x sstride(); no exact values.
  static DeviceResult Borrow(size_t M, size_t N, Output kind, uint16_t* codes,
                             uint8_t* scales);
  ~DeviceResult();
  DeviceResult(DeviceResult&& o) noexcept { *this = std::move(o); }
  DeviceResult& operator=(DeviceResult&& o) noexcept;
  DeviceResult(const DeviceResult&) = delete;
  DeviceResult& operator=(const DeviceResult&) = delete;
  [[nodiscard]] size_t Rows() const { return M_; }
  [[nodiscard]] size_t Cols() const { return N_; }
  [[nodiscard]] Output Kind() const { return kind_; }
  [[nodiscard]] size_t Ystride() const { return Mf16aYstride(M_); }
  [[nodiscard]] size_t Sstride() const { return Mf16aSstride(M_); }
  [[nodiscard]] uint16_t* Codes() const { return code_; }
  [[nodiscard]] uint8_t* Scales() const { return scale_; }
  [[nodiscard]] int64_t* ExactHi() const { return hi_; }
  [[nodiscard]] uint64_t* ExactLo() const { return lo_; }
  [[nodiscard]] size_t CodeCount() const {
    return kind_ == Output::kMf16a ? N_ * Ystride() : M_ * N_;
  }
  // set by gemm: the output scale
  int ko = 0;

 private:
  DeviceResult() = default;
  uint16_t* code_ = nullptr;
  uint8_t* scale_ = nullptr;
  int64_t* hi_ = nullptr;
  uint64_t* lo_ = nullptr;
  size_t M_ = 0, N_ = 0;
  Output kind_ = Output::kMf16;
  bool owned_ = true;
};
// Options of a product: rows per warp of the GEMV kernels (0: the tuned value;
// 1, 2 or 4), the GEMM tile for all activation rows, the number of CTAs of the
// MF16-A GEMV kernel (0: as many as the SMs hold), the stream, and the size of
// the pieces: the kernels index a buffer with 32 bits, so a product whose
// weights, activations or outputs reach index_limit bytes (elements) is cut
// into pieces of weight rows and activation rows that stay below it (0: 2^32;
// the tests lower it to cut small products).
struct Options {
  int rows_per_warp = 0;
  bool tile_only = false;
  unsigned ctas = 0;
  cudaStream_t stream = nullptr;
  uint64_t index_limit = 0;
};

#ifdef MF_PROBE_COUNT
// The counters of the probe build that counts loads
// (kernels/cuda/common/probe.cuh): the bytes and the calls, in device memory,
// summed by the kernels of a product.
unsigned long long* ProbeCounters();
#endif
namespace detail {
// The product for weight format (W, B): one instance per built format, in the
// library; it chooses the kernels of the device's architecture.
template <int kW, int kB, int kXw, bool kQ>
void GemmCuda(const DeviceWeights& w, const DeviceActs& x, int ko,
              DeviceResult& y, const Options& opt);
[[noreturn]] inline void NotBuilt(const DeviceWeights& w, const DeviceActs& x) {
  throw NotBuiltError("mf::cuda::Gemm:BSMF" + std::to_string(w.Width()) +
                      " with blocks of " + std::to_string(w.Block()) +
                      (x.Width() == 16 ? " and MF16-A" : " and MF8-A") +
                      " activations is not in this build or not allowed by "
                      "MF_WEIGHTS / MF_ACTS");
}
inline void Check(const DeviceWeights& w, const DeviceActs& x,
                  const DeviceResult& y) {
  if (w.Cols() != x.Cols())
    throw std::invalid_argument("mf::cuda::Gemm:the operands differ in cols");
  if (y.Rows() != w.Rows() || y.Cols() != x.Rows())
    throw std::invalid_argument("mf::cuda::Gemm:the result is not M x N");
}
// The product for MF weights of width kW and activations of kXw bits: one
// instance per width, activation format and profile, in the library.
template <int kW, int kXw, bool kQ>
void GemmCudaMfw(const DeviceMfw& w, const DeviceActs& x, int ko,
                 DeviceResult& y, const Options& opt);
[[noreturn]] inline void NotBuilt(const DeviceMfw& w, const DeviceActs& x) {
  throw NotBuiltError("mf::cuda::Gemm:MF" + std::to_string(w.Width()) +
                      " weights with " +
                      (x.Width() == 16 ? "MF16-A" : "MF8-A") +
                      " activations are not in this build or not allowed by "
                      "MF_ACTS");
}
inline void Check(const DeviceMfw& w, const DeviceActs& x,
                  const DeviceResult& y) {
  if (w.Cols() != x.Cols())
    throw std::invalid_argument("mf::cuda::Gemm:the operands differ in cols");
  if (y.Rows() != w.Rows() || y.Cols() != x.Rows())
    throw std::invalid_argument("mf::cuda::Gemm:the result is not M x N");
}
}  // namespace detail
// Host copies of a result (synchronous): the MF16-A or MF16 result, the exact
// results acc Q (M x N; needs exact).
Mf16aResult DownloadMf16a(const DeviceResult& y);
Mf16Result DownloadMf16(const DeviceResult& y);
std::vector<i128> DownloadExact(const DeviceResult& y);
}  // namespace mf::cuda
#endif  // MF_CUDA_TENSORS_HPP_
